import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
from pathlib import Path
from types import SimpleNamespace
import math


MINIMIND_ROOT = Path(__file__).resolve().parents[2] / "minimind"
if str(MINIMIND_ROOT) not in sys.path:
    sys.path.insert(0, str(MINIMIND_ROOT))

HAS_EXTERNAL_MINIMIND = True
try:
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
except Exception:
    HAS_EXTERNAL_MINIMIND = False


if not HAS_EXTERNAL_MINIMIND:

    class MiniMindConfig:
        def __init__(
            self,
            vocab_size,
            hidden_size=896,
            num_hidden_layers=12,
            num_attention_heads=14,
            num_key_value_heads=2,
            max_position_embeddings=2048,
            dropout=0.1,
            use_moe=False,
            flash_attn=False,
        ):
            self.vocab_size = int(vocab_size)
            self.hidden_size = int(hidden_size)
            self.num_hidden_layers = int(num_hidden_layers)
            self.num_attention_heads = int(num_attention_heads)
            self.num_key_value_heads = int(num_key_value_heads)
            self.max_position_embeddings = int(max_position_embeddings)
            self.dropout = float(dropout)
            self.use_moe = bool(use_moe)
            self.flash_attn = bool(flash_attn)

    class RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-5):
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x):
            var = x.pow(2).mean(-1, keepdim=True)
            x = x * torch.rsqrt(var + self.eps)
            return self.weight * x

    class SelfAttention(nn.Module):
        def __init__(self, cfg: MiniMindConfig):
            super().__init__()
            self.num_heads = cfg.num_attention_heads
            self.head_dim = cfg.hidden_size // cfg.num_attention_heads
            if self.num_heads * self.head_dim != cfg.hidden_size:
                raise ValueError("hidden_size must be divisible by num_attention_heads")
            self.q_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
            self.k_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
            self.v_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
            self.o_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
            self.attn_dropout = nn.Dropout(cfg.dropout)
            self.resid_dropout = nn.Dropout(cfg.dropout)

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
                torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool),
                diagonal=1,
            )
            scores = scores.masked_fill(causal_mask, float("-inf"))
            probs = F.softmax(scores.float(), dim=-1).type_as(scores)
            probs = self.attn_dropout(probs)
            out = probs @ v
            out = out.transpose(1, 2).contiguous().view(bsz, seq_len, hidden)
            return self.resid_dropout(self.o_proj(out))

    class FeedForward(nn.Module):
        def __init__(self, cfg: MiniMindConfig):
            super().__init__()
            inter = int(cfg.hidden_size * 8 / 3)
            inter = max(64, 64 * ((inter + 63) // 64))
            self.gate_proj = nn.Linear(cfg.hidden_size, inter, bias=False)
            self.up_proj = nn.Linear(cfg.hidden_size, inter, bias=False)
            self.down_proj = nn.Linear(inter, cfg.hidden_size, bias=False)
            self.dropout = nn.Dropout(cfg.dropout)

        def forward(self, x):
            return self.dropout(
                self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
            )

    class MiniMindBlock(nn.Module):
        def __init__(self, cfg: MiniMindConfig):
            super().__init__()
            self.input_layernorm = RMSNorm(cfg.hidden_size)
            self.self_attn = SelfAttention(cfg)
            self.post_attention_layernorm = RMSNorm(cfg.hidden_size)
            self.mlp = FeedForward(cfg)

        def forward(self, x):
            x = x + self.self_attn(self.input_layernorm(x))
            x = x + self.mlp(self.post_attention_layernorm(x))
            return x

    class MiniMindForCausalLM(nn.Module):
        def __init__(self, config: MiniMindConfig):
            super().__init__()
            self.config = config
            self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
            self.pos_embed = nn.Embedding(
                config.max_position_embeddings, config.hidden_size
            )
            self.dropout = nn.Dropout(config.dropout)
            self.layers = nn.ModuleList(
                [MiniMindBlock(config) for _ in range(config.num_hidden_layers)]
            )
            self.norm = RMSNorm(config.hidden_size)
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        def forward(self, input_ids=None, use_cache=False, **kwargs):
            del use_cache
            if input_ids is None:
                raise ValueError("input_ids is required")
            bsz, seq_len = input_ids.shape
            if seq_len > self.config.max_position_embeddings:
                raise ValueError(
                    f"seq_len {seq_len} exceeds max_position_embeddings {self.config.max_position_embeddings}"
                )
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


PAD = "<pad>"
BOS = "<bos>"
EOS = "<eos>"


class Vocab:
    def __init__(self, stoi):
        self.stoi = stoi
        self.itos = {v: k for k, v in stoi.items()}

    @classmethod
    def build(cls, texts, min_freq=1):
        freq = {}
        for text in texts:
            for ch in text:
                freq[ch] = freq.get(ch, 0) + 1
        chars = [ch for ch, c in freq.items() if c >= min_freq]
        chars.sort()
        tokens = [PAD, BOS, EOS] + chars
        stoi = {t: i for i, t in enumerate(tokens)}
        return cls(stoi)

    def encode(self, text):
        bos_id = self.stoi[BOS]
        eos_id = self.stoi[EOS]
        ids = [bos_id]
        for ch in text:
            if ch in self.stoi:
                ids.append(self.stoi[ch])
        ids.append(eos_id)
        return ids

    def decode(self, ids, stop_at_eos=True):
        out = []
        eos_id = self.stoi[EOS]
        bos_id = self.stoi[BOS]
        pad_id = self.stoi[PAD]
        for idx in ids:
            if idx in (bos_id, pad_id):
                continue
            if stop_at_eos and idx == eos_id:
                break
            out.append(self.itos.get(int(idx), ""))
        return "".join(out)

    def to_dict(self):
        return {"stoi": self.stoi}

    @classmethod
    def from_dict(cls, d):
        return cls(d["stoi"])


class TinyCharLM(nn.Module):
    def __init__(
        self,
        vocab_size,
        hidden_size=896,
        num_layers=12,
        num_heads=14,
        num_kv_heads=2,
        max_position_embeddings=2048,
        dropout=0.1,
    ):
        super().__init__()
        config = MiniMindConfig(
            vocab_size=vocab_size,
            hidden_size=int(hidden_size),
            num_hidden_layers=int(num_layers),
            num_attention_heads=int(num_heads),
            num_key_value_heads=int(num_kv_heads),
            max_position_embeddings=int(max_position_embeddings),
            dropout=float(dropout),
            use_moe=False,
            flash_attn=False,
        )
        self.backbone = MiniMindForCausalLM(config)

    def forward(self, x, h0=None):
        outputs = self.backbone(input_ids=x, use_cache=False)
        return outputs.logits, None


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        if rank <= 0:
            raise ValueError("rank must be > 0 for LoRA")
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        self.dropout = nn.Dropout(float(dropout)) if dropout > 0 else nn.Identity()
        param_device = base.weight.device
        param_dtype = base.weight.dtype

        # A/B are the trainable low-rank adapters; base weights stay frozen.
        self.lora_A = nn.Parameter(
            torch.zeros(
                self.rank,
                base.in_features,
                device=param_device,
                dtype=param_dtype,
            )
        )
        self.lora_B = nn.Parameter(
            torch.zeros(
                base.out_features,
                self.rank,
                device=param_device,
                dtype=param_dtype,
            )
        )
        nn.init.normal_(self.lora_A, mean=0.0, std=0.02)
        nn.init.zeros_(self.lora_B)

        self.base.weight.requires_grad = False
        if self.base.bias is not None:
            self.base.bias.requires_grad = False

    def forward(self, x):
        base_out = self.base(x)
        lora_x = self.dropout(x)
        lora_update = (lora_x @ self.lora_A.t() @ self.lora_B.t()) * self.scaling
        return base_out + lora_update


def _module_matches(name: str, target_modules):
    if target_modules is None:
        return True
    if isinstance(target_modules, str):
        target_modules = [target_modules]
    for token in target_modules:
        if token and token in name:
            return True
    return False


def apply_lora_to_linear_layers(
    model: nn.Module,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.05,
    target_modules=None,
):
    replaced = 0
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if not _module_matches(name, target_modules):
            continue
        if "." in name:
            parent_name, child_name = name.rsplit(".", 1)
            parent = model.get_submodule(parent_name)
        else:
            parent = model
            child_name = name
        setattr(
            parent,
            child_name,
            LoRALinear(module, rank=rank, alpha=alpha, dropout=dropout),
        )
        replaced += 1
    return replaced


def extract_lora_state_dict(model: nn.Module):
    state = {}
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            state[name] = {
                "lora_A": module.lora_A.detach().cpu(),
                "lora_B": module.lora_B.detach().cpu(),
                "rank": module.rank,
                "alpha": module.alpha,
            }
    return state


def _candidate_lora_module_names(name: str):
    candidates = [name]

    # Legacy checkpoints used backbone.layers.*, newer MiniMind wrappers may
    # expose decoder blocks as backbone.model.layers.*.
    if name.startswith("backbone.layers."):
        candidates.append("backbone.model." + name[len("backbone.") :])
    elif name.startswith("backbone.model.layers."):
        candidates.append("backbone." + name[len("backbone.model.") :])

    if name.startswith("backbone.embed_tokens."):
        candidates.append("backbone.model." + name[len("backbone.") :])
    elif name.startswith("backbone.model.embed_tokens."):
        candidates.append("backbone." + name[len("backbone.model.") :])

    if name.startswith("backbone.norm."):
        candidates.append("backbone.model." + name[len("backbone.") :])
    elif name.startswith("backbone.model.norm."):
        candidates.append("backbone." + name[len("backbone.model.") :])

    # Preserve order while deduplicating.
    seen = set()
    out = []
    for item in candidates:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _get_submodule_compat(model: nn.Module, name: str):
    last_error = None
    for candidate in _candidate_lora_module_names(name):
        try:
            return candidate, model.get_submodule(candidate)
        except AttributeError as e:
            last_error = e
    if last_error is not None:
        raise last_error
    raise AttributeError(f"Unable to resolve module path: {name}")


def load_lora_state_dict(model: nn.Module, lora_state: dict):
    for name, payload in lora_state.items():
        resolved_name, module = _get_submodule_compat(model, name)
        if not isinstance(module, LoRALinear):
            raise ValueError(
                f"Target module {resolved_name} (from {name}) is not LoRALinear"
            )
        module.lora_A.data.copy_(payload["lora_A"].to(module.lora_A.device))
        module.lora_B.data.copy_(payload["lora_B"].to(module.lora_B.device))


def _apply_top_k_top_p(logits, top_k: int = 0, top_p: float = 1.0):
    filtered = logits
    k = int(max(top_k, 0))
    p = float(top_p)

    if k > 0 and k < filtered.size(-1):
        topk_values, _ = torch.topk(filtered, k)
        threshold = topk_values[..., -1, None]
        filtered = torch.where(
            filtered < threshold,
            torch.full_like(filtered, float("-inf")),
            filtered,
        )

    if 0.0 < p < 1.0:
        sorted_logits, sorted_indices = torch.sort(filtered, descending=True, dim=-1)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        remove_mask = cumulative_probs > p
        remove_mask[..., 1:] = remove_mask[..., :-1].clone()
        remove_mask[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
        restored = torch.full_like(filtered, float("-inf"))
        restored.scatter_(dim=-1, index=sorted_indices, src=sorted_logits)
        filtered = restored

    return filtered


def _build_token_class_ids(vocab):
    alpha_ids = []
    digit_ids = []
    symbol_ids = []
    special_tokens = {PAD, BOS, EOS}
    ascii_symbol_set = set("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")

    for ch, tid in vocab.stoi.items():
        if ch in special_tokens:
            continue
        if len(ch) != 1:
            continue
        if ch.isascii():
            if ch.isalpha():
                alpha_ids.append(int(tid))
            elif ch.isdigit():
                digit_ids.append(int(tid))
            elif ch in ascii_symbol_set:
                symbol_ids.append(int(tid))

    return alpha_ids, digit_ids, symbol_ids


def generate_text(
    model,
    vocab,
    prompt,
    device,
    max_new_tokens=128,
    temperature=0.8,
    do_sample=True,
    min_new_tokens=0,
    repetition_penalty=1.0,
    top_k=0,
    top_p=1.0,
    max_repeat_run=0,
    no_repeat_ngram_size=0,
    frequency_penalty=0.0,
    presence_penalty=0.0,
    low_diversity_window=0,
    low_diversity_threshold=0.0,
    ascii_alpha_penalty=0.0,
    digit_penalty=0.0,
    symbol_penalty=0.0,
):
    model.eval()
    # For generation, do not append EOS to the prompt; otherwise decode() stops
    # at the prompt EOS and hides all newly generated tokens.
    bos_id = vocab.stoi[BOS]
    ids = [bos_id]
    for ch in prompt:
        if ch in vocab.stoi:
            ids.append(vocab.stoi[ch])
    prompt_token_len = len(ids)
    eos_id = vocab.stoi[EOS]
    alpha_ids, digit_ids, symbol_ids = _build_token_class_ids(vocab)
    for _ in range(max_new_tokens):
        x = torch.tensor([ids], dtype=torch.long, device=device)
        logits, _ = model(x)
        next_logits = logits[:, -1, :]

        # Avoid ending too early when users ask for a normal answer.
        generated_len = max(0, len(ids) - prompt_token_len)
        if generated_len < int(max(min_new_tokens, 0)):
            next_logits[:, eos_id] = float("-inf")

        # Penalize previously generated tokens to reduce endless loops.
        rp = float(repetition_penalty)
        if rp > 1.0 and len(ids) > 1:
            unique_ids = set(ids[1:])
            for token_id in unique_ids:
                score = next_logits[0, token_id]
                if score < 0:
                    next_logits[0, token_id] = score * rp
                else:
                    next_logits[0, token_id] = score / rp

        # Hard-break long runs of the same token (e.g., 的的的的...).
        run_limit = int(max(max_repeat_run, 0))
        if run_limit > 0 and len(ids) >= run_limit:
            last_token = ids[-1]
            if all(t == last_token for t in ids[-run_limit:]):
                next_logits[0, last_token] = float("-inf")

        # Ban tokens that would create repeated n-grams.
        n = int(max(no_repeat_ngram_size, 0))
        if n >= 2 and len(ids) >= n - 1:
            prefix = tuple(ids[-(n - 1) :])
            banned = set()
            for i in range(0, len(ids) - n + 1):
                if tuple(ids[i : i + n - 1]) == prefix:
                    banned.add(ids[i + n - 1])
            if banned:
                for token_id in banned:
                    next_logits[0, token_id] = float("-inf")

        # Apply frequency / presence penalties to reduce token collapse.
        fp = float(frequency_penalty)
        pp = float(presence_penalty)
        if (fp > 0.0 or pp > 0.0) and len(ids) > 1:
            counts = {}
            for tid in ids[1:]:
                counts[tid] = counts.get(tid, 0) + 1
            for tid, cnt in counts.items():
                next_logits[0, tid] = next_logits[0, tid] - fp * float(cnt) - pp

        # Penalize token classes that often dominate low-quality garbage text.
        if float(ascii_alpha_penalty) > 0 and alpha_ids:
            next_logits[:, alpha_ids] = next_logits[:, alpha_ids] - float(
                ascii_alpha_penalty
            )
        if float(digit_penalty) > 0 and digit_ids:
            next_logits[:, digit_ids] = next_logits[:, digit_ids] - float(digit_penalty)
        if float(symbol_penalty) > 0 and symbol_ids:
            next_logits[:, symbol_ids] = next_logits[:, symbol_ids] - float(
                symbol_penalty
            )

        if do_sample:
            next_logits = next_logits / max(temperature, 1e-6)
            next_logits = _apply_top_k_top_p(next_logits, top_k=top_k, top_p=top_p)
            if torch.isinf(next_logits).all():
                next_logits = logits[:, -1, :]
            probs = torch.softmax(next_logits, dim=-1)
            if torch.isnan(probs).any():
                next_id = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
                ids.append(int(next_id.item()))
                if int(next_id.item()) == eos_id:
                    break
                continue
            next_id = torch.multinomial(probs, num_samples=1)
        else:
            next_id = torch.argmax(next_logits, dim=-1, keepdim=True)
        ids.append(int(next_id.item()))
        if int(next_id.item()) == eos_id:
            break

        # Early-stop on severe low-diversity collapse in recent window.
        window = int(max(low_diversity_window, 0))
        threshold = float(low_diversity_threshold)
        if window > 0 and threshold > 0 and len(ids) > window:
            recent = ids[-window:]
            uniq_ratio = len(set(recent)) / max(len(recent), 1)
            if uniq_ratio < threshold and len(ids) - prompt_token_len >= int(
                max(min_new_tokens, 0)
            ):
                break
    return vocab.decode(ids)
