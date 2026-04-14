import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

try:
    import torch
except ModuleNotFoundError as e:
    raise RuntimeError(
        "torch is not available. Please run this script in your LLM environment "
        "where torch is installed."
    ) from e

from infer_and_tts import torch_load_compat
from tiny_char_lm import TinyCharLM, Vocab, apply_lora_to_linear_layers, LoRALinear

import torch.nn as nn
import torch.nn.functional as F


class _LegacyRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        var = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(var + self.eps)
        return self.weight * x


class _LegacySelfAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, dropout: float):
        super().__init__()
        self.num_heads = int(num_heads)
        self.head_dim = int(hidden_size) // int(num_heads)
        if self.num_heads * self.head_dim != int(hidden_size):
            raise ValueError("hidden_size must be divisible by num_heads")
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x):
        bsz, seq_len, hidden = x.shape
        q = (
            self.q_proj(x)
            .view(bsz, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(x)
            .view(bsz, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(x)
            .view(bsz, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1
        )
        scores = scores.masked_fill(causal_mask, float("-inf"))
        probs = F.softmax(scores.float(), dim=-1).type_as(scores)
        probs = self.attn_dropout(probs)
        out = probs @ v
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, hidden)
        return self.resid_dropout(self.o_proj(out))


class _LegacyFeedForward(nn.Module):
    def __init__(self, hidden_size: int, dropout: float):
        super().__init__()
        inter = int(hidden_size * 8 / 3)
        inter = max(64, 64 * ((inter + 63) // 64))
        self.gate_proj = nn.Linear(hidden_size, inter, bias=False)
        self.up_proj = nn.Linear(hidden_size, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden_size, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class _LegacyBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, dropout: float):
        super().__init__()
        self.input_layernorm = _LegacyRMSNorm(hidden_size)
        self.self_attn = _LegacySelfAttention(hidden_size, num_heads, dropout)
        self.post_attention_layernorm = _LegacyRMSNorm(hidden_size)
        self.mlp = _LegacyFeedForward(hidden_size, dropout)

    def forward(self, x):
        x = x + self.self_attn(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class _LegacyBackbone(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        num_layers: int,
        num_heads: int,
        max_position_embeddings: int,
        dropout: float,
    ):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.pos_embed = nn.Embedding(max_position_embeddings, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList(
            [_LegacyBlock(hidden_size, num_heads, dropout) for _ in range(num_layers)]
        )
        self.norm = _LegacyRMSNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids=None, use_cache=False, **kwargs):
        del use_cache, kwargs
        if input_ids is None:
            raise ValueError("input_ids is required")
        bsz, seq_len = input_ids.shape
        pos = (
            torch.arange(seq_len, device=input_ids.device)
            .unsqueeze(0)
            .expand(bsz, seq_len)
        )
        x = self.embed_tokens(input_ids) + self.pos_embed(pos)
        x = self.dropout(x)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        logits = self.lm_head(x)
        return SimpleNamespace(logits=logits)


class _LegacyTinyCharLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        num_layers: int,
        num_heads: int,
        max_position_embeddings: int,
        dropout: float,
    ):
        super().__init__()
        self.backbone = _LegacyBackbone(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_heads=num_heads,
            max_position_embeddings=max_position_embeddings,
            dropout=dropout,
        )

    def forward(self, x, h0=None):
        del h0
        out = self.backbone(input_ids=x, use_cache=False)
        return out.logits, None


def _build_model_from_checkpoint_args(vocab_size: int, ckpt_args: dict):
    hidden_size = int(ckpt_args.get("hidden_size", ckpt_args.get("hidden_dim", 896)))
    num_layers = int(ckpt_args.get("num_layers", 12))
    num_heads = int(ckpt_args.get("num_heads", 14))
    num_kv_heads = int(ckpt_args.get("num_kv_heads", 2))
    max_position_embeddings = int(ckpt_args.get("max_position_embeddings", 2048))

    model = TinyCharLM(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        max_position_embeddings=max_position_embeddings,
        dropout=0.1,
    )
    return model


def _build_legacy_model_from_checkpoint_args(vocab_size: int, ckpt_args: dict):
    hidden_size = int(ckpt_args.get("hidden_size", ckpt_args.get("hidden_dim", 896)))
    num_layers = int(ckpt_args.get("num_layers", 12))
    num_heads = int(ckpt_args.get("num_heads", 14))
    max_position_embeddings = int(ckpt_args.get("max_position_embeddings", 2048))

    return _LegacyTinyCharLM(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_heads=num_heads,
        max_position_embeddings=max_position_embeddings,
        dropout=0.1,
    )


def _load_lora_state_strict(model, lora_state: dict):
    for name, payload in lora_state.items():
        module = model.get_submodule(name)
        if not isinstance(module, LoRALinear):
            raise RuntimeError(f"LoRA target is not LoRALinear: {name}")
        module.lora_A.data.copy_(payload["lora_A"].to(module.lora_A.device))
        module.lora_B.data.copy_(payload["lora_B"].to(module.lora_B.device))


def _extract_assistant_text(generated: str, prompt: str):
    text = generated or ""
    # Prefer exact prompt-prefix trimming first.
    if text.startswith(prompt):
        text = text[len(prompt) :]
    else:
        # Some checkpoints collapse newlines and output a single-line pattern like:
        # "用户: ...助手: ...". Keep only the tail after the last assistant marker.
        if "助手:" in text or "助手：" in text:
            parts = text.replace("助手：", "助手:").split("助手:")
            text = parts[-1] if parts else text

    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if text.startswith("助手:") or text.startswith("助手："):
        text = text[3:].strip()
    for marker in ["\n用户:", "\n用户：", "<|endoftext|>", "</s>"]:
        idx = text.find(marker)
        if idx >= 0:
            text = text[:idx]
    return text.strip()


def _generate_text_strict(
    model,
    vocab,
    prompt: str,
    device,
    max_new_tokens: int,
    temperature: float,
    do_sample: bool,
):
    model.eval()
    bos_id = vocab.stoi["<bos>"]
    eos_id = vocab.stoi["<eos>"]

    ids = [bos_id]
    for ch in prompt:
        if ch in vocab.stoi:
            ids.append(vocab.stoi[ch])

    with torch.no_grad():
        for _ in range(int(max_new_tokens)):
            x = torch.tensor([ids], dtype=torch.long, device=device)
            logits, _ = model(x)
            next_logits = logits[:, -1, :]
            if do_sample:
                next_logits = next_logits / max(float(temperature), 1e-6)
                probs = torch.softmax(next_logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)
            else:
                next_id = torch.argmax(next_logits, dim=-1, keepdim=True)

            token = int(next_id.item())
            ids.append(token)
            if token == eos_id:
                break

    return vocab.decode(ids, stop_at_eos=True)


def build_runner(checkpoint: Path, lora_adapter: Path | None, verbose: bool):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch_load_compat(checkpoint, map_location=device)

    vocab = Vocab.from_dict(payload["vocab"])
    ckpt_args = payload.get("args", {})

    state_dict = payload["model_state"]
    has_legacy_keys = any(k.startswith("backbone.layers.") for k in state_dict.keys())

    if has_legacy_keys:
        if verbose:
            print("[strict] detected legacy checkpoint layout: backbone.layers.*")
        model = _build_legacy_model_from_checkpoint_args(len(vocab.stoi), ckpt_args).to(
            device
        )
    else:
        model = _build_model_from_checkpoint_args(len(vocab.stoi), ckpt_args).to(device)

    # Strict loading: do not remap keys, do not retry alternate KV layouts.
    model.load_state_dict(state_dict, strict=True)

    if lora_adapter is not None and lora_adapter.exists():
        adapter = torch_load_compat(lora_adapter, map_location=device)
        if adapter.get("format") != "lora-adapter-v1":
            raise RuntimeError("invalid LoRA adapter format")
        cfg = adapter.get("lora_config", {})
        replaced = apply_lora_to_linear_layers(
            model,
            rank=int(cfg.get("rank", 8)),
            alpha=float(cfg.get("alpha", 16.0)),
            dropout=float(cfg.get("dropout", 0.0)),
            target_modules=cfg.get("target_modules", ["lm_head"]),
        )
        if verbose:
            print(f"[strict] lora target layers replaced: {replaced}")
        _load_lora_state_strict(model, adapter["lora_state"])

    if verbose:
        print("[strict] checkpoint and model loaded in strict-aligned mode")

    def run_once(
        user_text: str, max_new_tokens: int, temperature: float, do_sample: bool
    ):
        prompt = f"用户: {user_text}\n助手:"
        generated = _generate_text_strict(
            model=model,
            vocab=vocab,
            prompt=prompt,
            device=device,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=do_sample,
        )
        text = _extract_assistant_text(generated, prompt)
        return {
            "action": "text",
            "text": text or "(empty)",
            "_raw": generated,
        }

    return run_once


def main():
    parser = argparse.ArgumentParser(
        description="Strict-aligned checkpoint inference: architecture and state loading must match training checkpoint exactly."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--lora-adapter", type=Path, default=None)
    parser.add_argument("--text", type=str, default="")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--show-json", action="store_true")
    parser.add_argument("--show-raw", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--do-sample", action="store_true")
    args = parser.parse_args()

    runner = build_runner(args.checkpoint, args.lora_adapter, verbose=args.verbose)

    if args.interactive:
        print("[strict] 输入 exit 或 quit 结束会话")
        while True:
            try:
                user_text = input("你: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n[strict] bye")
                break
            if not user_text:
                continue
            if user_text.lower() in {"exit", "quit"}:
                print("[strict] bye")
                break
            result = runner(
                user_text,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                do_sample=args.do_sample,
            )
            if args.show_json:
                print(json.dumps(result, ensure_ascii=False))
            if args.show_raw:
                print(f"[strict] raw={result.get('_raw', '')}")
            print(f"助手: {result.get('text', '')}")
        return

    if not args.text.strip():
        raise RuntimeError("--text is required when --interactive is not set")

    result = runner(
        args.text,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        do_sample=args.do_sample,
    )
    if args.show_json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        print(result.get("text", ""))
    if args.show_raw:
        print(f"[strict] raw={result.get('_raw', '')}")


if __name__ == "__main__":
    main()
