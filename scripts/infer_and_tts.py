import argparse
import json
import os
import re
import pathlib
from pathlib import Path

TORCH_AVAILABLE = True
try:
    import torch
except ModuleNotFoundError:
    TORCH_AVAILABLE = False

HF_AVAILABLE = False
if TORCH_AVAILABLE:
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        HF_AVAILABLE = True
    except ModuleNotFoundError:
        HF_AVAILABLE = False

if TORCH_AVAILABLE:
    from tiny_char_lm import (
        TinyCharLM,
        Vocab,
        generate_text,
        apply_lora_to_linear_layers,
        load_lora_state_dict,
    )


_HF_CACHE = {}
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _resolve_project_path(path_value: Path | None):
    if path_value is None:
        return None
    p = Path(path_value)
    if p.is_absolute():
        return p
    return PROJECT_ROOT / p


def torch_load_compat(path, map_location=None):
    if not TORCH_AVAILABLE:
        raise RuntimeError("torch is not available")
    # Some checkpoints were saved on Linux and contain pathlib.PosixPath objects
    # in metadata (e.g., args). On Windows, unpickling PosixPath raises
    # NotImplementedError. Temporarily map PosixPath to WindowsPath while loading.
    patched = False
    original_posix = None
    if os.name == "nt":
        original_posix = pathlib.PosixPath
        pathlib.PosixPath = pathlib.WindowsPath
        patched = True
    try:
        try:
            return torch.load(path, map_location=map_location, weights_only=False)
        except TypeError:
            return torch.load(path, map_location=map_location)
    finally:
        if patched and original_posix is not None:
            pathlib.PosixPath = original_posix


def char_overlap_score(a: str, b: str) -> float:
    sa = set(a)
    sb = set(b)
    if not sa or not sb:
        return 0.0
    inter = len(sa & sb)
    union = len(sa | sb)
    return inter / max(union, 1)


def retrieve_answer(index_path: Path, user_text: str):
    try:
        payload = json.loads(index_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    entries = payload.get("entries", [])
    best = None
    best_score = 0.0
    for item in entries:
        inp = str(item.get("input", ""))
        out = str(item.get("output", ""))
        if not inp or not out:
            continue
        score = char_overlap_score(user_text, inp)
        if score > best_score:
            best_score = score
            best = out
    if best is None:
        return None
    return {"action": "text", "text": best, "score": round(best_score, 4)}


def rule_based_tts(user_text: str):
    text = user_text.strip()
    if not text:
        return {"action": "none"}

    # Only treat explicit speaking commands as TTS intent.
    # Avoid false positives like "语音效果" in normal chat.
    explicit_cmd = re.search(
        r"^(请|麻烦你|帮我)?\s*(用(男声|女声|童声|女生|男生|男性|女性))?\s*"
        r"(朗读|朗诵|播报|播一下|读一下|读出来|念一下|念|说)\b",
        text,
    )
    if not explicit_cmd:
        return {"action": "none"}

    tts_keywords = [
        "朗读",
        "朗诵",
        "播报",
        "播一下",
        "读一下",
        "读出来",
        "念一下",
        "念",
        "说",
    ]

    extract = text
    trigger_pos = len(text)
    trigger = ""
    for k in tts_keywords:
        p = text.find(k)
        if p >= 0 and p < trigger_pos:
            trigger_pos = p
            trigger = k
    if trigger:
        extract = text[trigger_pos + len(trigger) :]

    extract = re.sub(r"^(请|帮我|麻烦你|用|给我|来|把)", "", extract).strip()
    for w in [
        "女声",
        "女生",
        "男声",
        "男性",
        "童声",
        "小孩",
        "快速",
        "慢速",
        "大声",
        "小声",
    ]:
        if extract.startswith(w):
            extract = extract[len(w) :].strip()

    extract = extract.replace("请", "").replace("帮我", "")
    extract = extract.replace("一下", "").strip(" ：:，,")
    if not extract:
        extract = text

    return {
        "action": "tts",
        "text": extract,
    }


def maybe_speak(result, verbose: bool = False):
    if result.get("action") != "tts":
        return
    try:
        import pyttsx3

        engine = pyttsx3.init()

        if verbose:
            print("[tts] speaking with engine default voice/rate/volume")

        engine.say(result.get("text", ""))
        engine.runAndWait()
    except Exception as e:
        print(f"TTS skipped: {e}")


def build_chat_prompt(user_text: str, history=None, max_history_turns: int = 6):
    turns = history or []
    max_turns = int(max_history_turns)
    if max_turns <= 0:
        turns = []
    else:
        turns = turns[-max_turns:]
    lines = []
    for u, a in turns:
        lines.append(f"用户: {u}")
        lines.append(f"助手: {a}")
    lines.append(f"用户: {user_text}")
    lines.append("助手:")
    return "\n".join(lines)


def _clean_generated_text(generated: str, prompt: str):
    text = generated or ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Prefer exact prompt suffix when available.
    if text.startswith(prompt):
        text = text[len(prompt) :]
    else:
        # Some tiny models echo the whole dialogue in a single line:
        # "用户: ... 助手:" (no newline). Keep only the tail after the last assistant tag.
        if "助手:" in text or "助手：" in text:
            parts = re.split(r"助手\s*[:：]", text)
            text = parts[-1] if parts else text

        # Fallback: keep only the tail after the last user cue.
        if "\n用户:" in text:
            text = text.split("\n用户:")[-1]

    # Remove only one leading assistant tag instead of splitting by all tags.
    text = re.sub(r"^\s*助手\s*[:：]\s*", "", text)

    # Stop at the next turn marker.
    stop_markers = ["\n用户:", "\n用户：", "<|endoftext|>", "</s>"]
    for marker in stop_markers:
        p = text.find(marker)
        if p >= 0:
            text = text[:p]

    return text.strip()


def _is_prompt_echo(text: str):
    t = (text or "").strip()
    if not t:
        return True
    if t.startswith("用户:") and ("助手:" in t or "助手：" in t):
        # No useful answer after assistant marker.
        tail = re.split(r"助手\s*[:：]", t)[-1].strip()
        return tail == ""
    return False


def _text_quality_score(text: str):
    t = (text or "").strip()
    if not t:
        return -1e9

    length = len(t)
    unique_ratio = len(set(t)) / max(length, 1)
    cn_count = sum(1 for ch in t if "\u4e00" <= ch <= "\u9fff")
    cn_ratio = cn_count / max(length, 1)

    repeat_penalty = 0.0
    run = 1
    for i in range(1, length):
        if t[i] == t[i - 1]:
            run += 1
        else:
            if run >= 3:
                repeat_penalty += (run - 2) * 0.6
            run = 1
    if run >= 3:
        repeat_penalty += (run - 2) * 0.6

    punct_count = sum(1 for ch in t if ch in "，。！？；：、,.!?;:()[]{}<>/\\|\"'`~")
    punct_ratio = punct_count / max(length, 1)
    ascii_count = sum(1 for ch in t if ch.isascii())
    ascii_ratio = ascii_count / max(length, 1)
    top_char_freq = max((t.count(ch) for ch in set(t)), default=0) / max(length, 1)

    score = 0.0
    score += min(length, 180) * 0.02
    score += unique_ratio * 2.0
    score += cn_ratio * 1.2
    score -= repeat_penalty
    if punct_ratio > 0.35:
        score -= (punct_ratio - 0.35) * 4.0
    if ascii_ratio > 0.12:
        score -= (ascii_ratio - 0.12) * 8.0
    if top_char_freq > 0.22:
        score -= (top_char_freq - 0.22) * 14.0
    if _is_prompt_echo(t):
        score -= 6.0
    return score


def _normalize_result(candidate, fallback_text: str):
    if not isinstance(candidate, dict):
        return {"action": "text", "text": fallback_text}

    action = str(candidate.get("action", "")).strip().lower()
    if action == "tts":
        text = str(candidate.get("text", "")).strip() or fallback_text
        return {"action": "tts", "text": text}

    # Treat action=none as regular chat fallback so the assistant can continue dialog.
    if action in {"none", "text", "chat", ""}:
        text = str(candidate.get("text", "")).strip() or fallback_text
        return {"action": "text", "text": text}

    text = str(candidate.get("text", "")).strip() or fallback_text
    return {"action": "text", "text": text}


def _result_from_generation(
    generated: str,
    prompt: str,
    user_text: str,
    allow_rule_tts_fallback: bool = True,
):
    cleaned_text = _clean_generated_text(generated, prompt)
    if "{" in generated and "}" in generated:
        start = generated.find("{")
        end = generated.rfind("}")
        candidate = generated[start : end + 1]
        try:
            parsed = json.loads(candidate)
            return _normalize_result(parsed, fallback_text=cleaned_text)
        except json.JSONDecodeError:
            pass

    if allow_rule_tts_fallback:
        intent = rule_based_tts(user_text)
        if intent.get("action") == "tts":
            # Keep user-intended TTS content stable instead of replacing it with
            # potentially noisy free-form generation.
            return intent

    if not cleaned_text:
        cleaned_text = "我还在学习中，可以换个问法再试一次。"
    return {"action": "text", "text": cleaned_text}


def _remap_legacy_model_state_keys(state_dict: dict):
    if not isinstance(state_dict, dict):
        return state_dict

    has_legacy = any(k.startswith("backbone.layers.") for k in state_dict.keys())
    has_new = any(k.startswith("backbone.model.layers.") for k in state_dict.keys())
    if not has_legacy or has_new:
        return state_dict

    remapped = {}
    for k, v in state_dict.items():
        new_key = k
        if k.startswith("backbone.layers."):
            new_key = "backbone.model." + k[len("backbone.") :]
        elif k.startswith("backbone.embed_tokens."):
            new_key = (
                "backbone.model.embed_tokens." + k[len("backbone.embed_tokens.") :]
            )
        elif k.startswith("backbone.norm."):
            new_key = "backbone.model.norm." + k[len("backbone.norm.") :]
        # Drop absolute-position embeddings from older local fallback checkpoints
        # when loading into RoPE-based external MiniMind backbone.
        elif k.startswith("backbone.pos_embed."):
            continue
        remapped[new_key] = v
    return remapped


def _load_model_state_compat(model, state_dict: dict, verbose: bool = False):
    try:
        model.load_state_dict(state_dict)
        return
    except RuntimeError as first_error:
        remapped = _remap_legacy_model_state_keys(state_dict)
        if remapped is not state_dict:
            missing, unexpected = model.load_state_dict(remapped, strict=False)
            if verbose:
                print(
                    "[infer] checkpoint compatibility remap enabled "
                    f"(missing={len(missing)} unexpected={len(unexpected)})"
                )
            return
        raise first_error


def _load_hf_chat_model(model_dir: Path, verbose: bool = False):
    if not TORCH_AVAILABLE or not HF_AVAILABLE:
        raise RuntimeError(
            "HuggingFace backend requires torch + transformers. "
            "Please install: pip install transformers"
        )

    model_dir = Path(model_dir)
    if not model_dir.exists():
        raise RuntimeError(f"HF model dir not found: {model_dir}")

    cache_key = str(model_dir.resolve())
    cached = _HF_CACHE.get(cache_key)
    if cached is not None:
        return cached["model"], cached["tokenizer"]

    if verbose:
        print(f"[hf] load model from {model_dir}")

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), use_fast=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    try:
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            dtype=dtype,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            torch_dtype=dtype,
        )

    model.to(device)
    model.eval()

    _HF_CACHE[cache_key] = {"model": model, "tokenizer": tokenizer}
    return model, tokenizer


def _generate_hf_chat_text(
    model,
    tokenizer,
    user_text: str,
    history=None,
    max_history_turns: int = 0,
    max_new_tokens: int = 180,
    temperature: float = 0.7,
    top_p: float = 0.9,
    system_prompt: str = "你是一个简洁、准确的中文助手。",
):
    turns = history or []
    max_turns = int(max_history_turns)
    if max_turns > 0:
        turns = turns[-max_turns:]
    else:
        turns = []

    messages = []
    if str(system_prompt).strip():
        messages.append({"role": "system", "content": str(system_prompt).strip()})
    for u, a in turns:
        messages.append({"role": "user", "content": u})
        messages.append({"role": "assistant", "content": a})
    messages.append({"role": "user", "content": user_text})

    chat_inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
    )
    if hasattr(chat_inputs, "to"):
        chat_inputs = chat_inputs.to(model.device)

    if torch.is_tensor(chat_inputs):
        input_ids = chat_inputs
        model_inputs = {"input_ids": input_ids}
    else:
        input_ids = chat_inputs["input_ids"]
        model_inputs = {"input_ids": input_ids}
        if "attention_mask" in chat_inputs:
            model_inputs["attention_mask"] = chat_inputs["attention_mask"]

    with torch.no_grad():
        output_ids = model.generate(
            **model_inputs,
            max_new_tokens=int(max_new_tokens),
            do_sample=float(temperature) > 0,
            temperature=max(float(temperature), 1e-5),
            top_p=float(top_p),
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated_ids = output_ids[0, input_ids.shape[-1] :]
    text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    return text


def infer_with_checkpoint(
    checkpoint: Path,
    user_text: str,
    verbose: bool = False,
    lora_adapter: Path = None,
    history=None,
    max_history_turns: int = 6,
    allow_rule_tts_fallback: bool = True,
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    do_sample: bool = True,
    min_new_tokens: int = 24,
    repetition_penalty: float = 1.15,
    top_k: int = 40,
    top_p: float = 0.9,
    max_repeat_run: int = 6,
    no_repeat_ngram_size: int = 3,
    frequency_penalty: float = 0.4,
    presence_penalty: float = 0.2,
    low_diversity_window: int = 48,
    low_diversity_threshold: float = 0.18,
    sample_candidates: int = 1,
    ascii_alpha_penalty: float = 0.0,
    digit_penalty: float = 0.0,
    symbol_penalty: float = 0.0,
):
    if not TORCH_AVAILABLE:
        return rule_based_tts(user_text)
    if verbose:
        print(f"[infer] load checkpoint from {checkpoint}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch_load_compat(checkpoint, map_location=device)
    vocab = Vocab.from_dict(payload["vocab"])
    args = payload.get("args", {})

    hidden_size = int(args.get("hidden_size", args.get("hidden_dim", 896)))
    num_layers = int(args.get("num_layers", 12))
    num_heads = int(args.get("num_heads", 14))
    num_kv_heads = int(args.get("num_kv_heads", 2))
    max_position_embeddings = int(args.get("max_position_embeddings", 2048))

    model = TinyCharLM(
        vocab_size=len(vocab.stoi),
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        max_position_embeddings=max_position_embeddings,
        dropout=0.1,
    ).to(device)
    try:
        _load_model_state_compat(model, payload["model_state"], verbose=verbose)
    except RuntimeError as e:
        msg = str(e)
        if "self_attn.k_proj.weight" in msg and "size mismatch" in msg:
            if verbose:
                print(
                    "[infer] retry checkpoint load with legacy kv layout "
                    f"(num_kv_heads={num_heads})"
                )
            model = TinyCharLM(
                vocab_size=len(vocab.stoi),
                hidden_size=hidden_size,
                num_layers=num_layers,
                num_heads=num_heads,
                num_kv_heads=num_heads,
                max_position_embeddings=max_position_embeddings,
                dropout=0.1,
            ).to(device)
            _load_model_state_compat(model, payload["model_state"], verbose=verbose)
        else:
            raise

    if lora_adapter is not None and lora_adapter.exists():
        if verbose:
            print(f"[infer] load lora adapter from {lora_adapter}")
        adapter = torch_load_compat(lora_adapter, map_location=device)
        if adapter.get("format") != "lora-adapter-v1":
            raise RuntimeError("invalid LoRA adapter format")
        cfg = adapter.get("lora_config", {})
        replaced = apply_lora_to_linear_layers(
            model,
            rank=int(cfg.get("rank", 8)),
            alpha=float(cfg.get("alpha", 16.0)),
            dropout=float(cfg.get("dropout", 0.0)),
            target_modules=cfg.get("target_modules", ["head"]),
        )
        if verbose:
            print(f"[infer] lora target layers replaced: {replaced}")
        if replaced <= 0:
            raise RuntimeError(
                "LoRA adapter injection matched 0 layers. "
                "Check target_modules and model architecture compatibility."
            )
        load_lora_state_dict(model, adapter["lora_state"])

    if verbose:
        print("[infer] model loaded, start generation")

    prompt = build_chat_prompt(
        user_text=user_text,
        history=history,
        max_history_turns=max_history_turns,
    )
    n_candidates = max(1, int(sample_candidates))
    candidates = []
    for _ in range(n_candidates):
        generated_i = generate_text(
            model,
            vocab,
            prompt,
            device,
            max_new_tokens=int(max_new_tokens),
            temperature=float(temperature),
            do_sample=bool(do_sample),
            min_new_tokens=int(min_new_tokens),
            repetition_penalty=float(repetition_penalty),
            top_k=int(top_k),
            top_p=float(top_p),
            max_repeat_run=int(max_repeat_run),
            no_repeat_ngram_size=int(no_repeat_ngram_size),
            frequency_penalty=float(frequency_penalty),
            presence_penalty=float(presence_penalty),
            low_diversity_window=int(low_diversity_window),
            low_diversity_threshold=float(low_diversity_threshold),
            ascii_alpha_penalty=float(ascii_alpha_penalty),
            digit_penalty=float(digit_penalty),
            symbol_penalty=float(symbol_penalty),
        )
        cleaned_i = _clean_generated_text(generated_i, prompt)
        score_i = _text_quality_score(cleaned_i)
        candidates.append((score_i, generated_i, cleaned_i))

    candidates.sort(key=lambda x: x[0], reverse=True)
    generated = candidates[0][1]
    if verbose:
        print("[infer] generation finished")
        if len(candidates) > 1:
            top_scores = [round(item[0], 3) for item in candidates[:4]]
            print(f"[infer] candidate_scores(top)={top_scores}")
        preview = generated.replace("\n", "\\n")
        if len(preview) > 240:
            preview = preview[:240] + "..."
        print(f"[infer] raw_generated={preview}")
    return _result_from_generation(
        generated,
        prompt=prompt,
        user_text=user_text,
        allow_rule_tts_fallback=allow_rule_tts_fallback,
    )


def _resolve_checkpoint_for_infer(checkpoint: Path, lora_adapter: Path, verbose: bool):
    resolved_ckpt = _resolve_project_path(checkpoint)
    resolved_lora = _resolve_project_path(lora_adapter)

    if (not resolved_ckpt.exists()) and resolved_lora is not None:
        adapter_payload = torch_load_compat(resolved_lora, map_location="cpu")
        base_checkpoint = adapter_payload.get("base_checkpoint")
        if base_checkpoint is None:
            raise RuntimeError("LoRA adapter does not include base checkpoint")
        resolved_ckpt = _resolve_project_path(Path(base_checkpoint))
        if verbose:
            print(f"[infer] use base checkpoint from adapter: {resolved_ckpt}")

    if not resolved_ckpt.exists():
        raise RuntimeError(f"Checkpoint not found: {resolved_ckpt}")
    return resolved_ckpt, resolved_lora


def main():
    parser = argparse.ArgumentParser(
        description="Infer TTS structured JSON and optionally speak it."
    )
    parser.add_argument("--text", type=str, default="")
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("checkpoints/checkpoint-latest.pt")
    )
    parser.add_argument("--lora-adapter", type=Path, default=None)
    parser.add_argument("--speak", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--show-json", action="store_true")
    parser.add_argument(
        "--max-history-turns",
        "--max-history-turn",
        dest="max_history_turns",
        type=int,
        default=0,
    )
    parser.add_argument("--disable-retrieval", action="store_true")
    parser.add_argument("--retrieval-min-score", type=float, default=0.35)
    parser.add_argument(
        "--chat-disable-lora",
        action="store_true",
        help="Disable LoRA adapter for non-TTS chat turns to preserve general dialog quality.",
    )
    parser.add_argument(
        "--routing",
        type=str,
        default="rule_first",
        choices=["rule_first", "model_first", "compare"],
        help="Inference routing strategy: rule_first/model_first/compare",
    )
    parser.add_argument(
        "--hf-model-dir",
        type=Path,
        default=None,
        help="Optional HuggingFace chat model directory (e.g., MiniMind2).",
    )
    parser.add_argument("--hf-max-new-tokens", type=int, default=180)
    parser.add_argument("--hf-temperature", type=float, default=0.7)
    parser.add_argument("--hf-top-p", type=float, default=0.9)
    parser.add_argument(
        "--hf-system-prompt",
        type=str,
        default="你是一个简洁、准确的中文助手。",
    )
    args = parser.parse_args()

    if args.interactive:
        history = []
        print("[interactive] 输入 exit 或 quit 结束会话")
        while True:
            try:
                user_text = input("你: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n[interactive] bye")
                break
            if not user_text:
                continue
            if user_text.lower() in {"exit", "quit"}:
                print("[interactive] bye")
                break

            turn_result = run_single_inference(
                text=user_text,
                checkpoint=args.checkpoint,
                lora_adapter=args.lora_adapter,
                verbose=args.verbose,
                max_history_turns=args.max_history_turns,
                history=history,
                disable_retrieval=args.disable_retrieval,
                retrieval_min_score=args.retrieval_min_score,
                routing=args.routing,
                chat_disable_lora=args.chat_disable_lora,
                hf_model_dir=args.hf_model_dir,
                hf_max_new_tokens=args.hf_max_new_tokens,
                hf_temperature=args.hf_temperature,
                hf_top_p=args.hf_top_p,
                hf_system_prompt=args.hf_system_prompt,
            )
            if args.show_json:
                print(json.dumps(turn_result, ensure_ascii=False))
            chat_text = str(turn_result.get("text", "")).strip()
            if chat_text:
                print(f"助手: {chat_text}")
            else:
                print("助手: (无文本输出)")
            if args.speak:
                maybe_speak(turn_result, verbose=args.verbose)

            if int(args.max_history_turns) > 0:
                history.append((user_text, chat_text))
                if len(history) > int(args.max_history_turns):
                    history[:] = history[-int(args.max_history_turns) :]
        return

    if not args.text.strip():
        raise RuntimeError("--text is required when --interactive is not set")

    result = run_single_inference(
        text=args.text,
        checkpoint=args.checkpoint,
        lora_adapter=args.lora_adapter,
        verbose=args.verbose,
        max_history_turns=args.max_history_turns,
        history=None,
        disable_retrieval=args.disable_retrieval,
        retrieval_min_score=args.retrieval_min_score,
        routing=args.routing,
        chat_disable_lora=args.chat_disable_lora,
        hf_model_dir=args.hf_model_dir,
        hf_max_new_tokens=args.hf_max_new_tokens,
        hf_temperature=args.hf_temperature,
        hf_top_p=args.hf_top_p,
        hf_system_prompt=args.hf_system_prompt,
    )

    print(json.dumps(result, ensure_ascii=False))

    if args.speak:
        if args.verbose:
            print("[stage] local tts speak")
        maybe_speak(result, verbose=args.verbose)


def run_single_inference(
    text: str,
    checkpoint: Path,
    lora_adapter: Path,
    verbose: bool,
    max_history_turns: int,
    history=None,
    disable_retrieval: bool = False,
    retrieval_min_score: float = 0.35,
    routing: str = "rule_first",
    chat_disable_lora: bool = False,
    hf_model_dir: Path = None,
    hf_max_new_tokens: int = 180,
    hf_temperature: float = 0.7,
    hf_top_p: float = 0.9,
    hf_system_prompt: str = "你是一个简洁、准确的中文助手。",
):
    if routing not in {"rule_first", "model_first", "compare"}:
        raise RuntimeError(f"Unsupported --routing: {routing}")

    intent = rule_based_tts(text)
    if routing == "rule_first" and intent.get("action") == "tts":
        return {"action": "tts", "text": str(intent.get("text", "")).strip() or text}

    resolved_hf_model_dir = _resolve_project_path(hf_model_dir)
    resolved_ckpt_arg = _resolve_project_path(checkpoint)
    resolved_lora_arg = _resolve_project_path(lora_adapter)

    if resolved_hf_model_dir is not None:
        if intent.get("action") == "tts":
            return {
                "action": "tts",
                "text": str(intent.get("text", "")).strip() or text,
            }
        try:
            model, tokenizer = _load_hf_chat_model(
                resolved_hf_model_dir, verbose=verbose
            )
        except Exception as e:
            return {
                "action": "text",
                "text": "MiniMind2 聊天后端不可用：缺少 torch/transformers 或模型目录无效。"
                "请在已安装依赖的环境中运行。"
                f" detail={e}",
            }
        if verbose:
            print("[stage] hf chat infer")
        chat_text = _generate_hf_chat_text(
            model=model,
            tokenizer=tokenizer,
            user_text=text,
            history=history,
            max_history_turns=max_history_turns,
            max_new_tokens=hf_max_new_tokens,
            temperature=hf_temperature,
            top_p=hf_top_p,
            system_prompt=hf_system_prompt,
        )
        if not chat_text:
            chat_text = "这个问题我暂时回答得不够好，你可以换个问法试试。"
        out = {"action": "text", "text": chat_text}
        if routing == "compare":
            out["_compare"] = {
                "selected_by": "hf_chat",
                "model_result": out,
                "rule_result": intent,
            }
        return out

    model_result = None
    if TORCH_AVAILABLE and (
        resolved_ckpt_arg.exists() or resolved_lora_arg is not None
    ):
        resolved_ckpt, resolved_lora_arg = _resolve_checkpoint_for_infer(
            checkpoint=resolved_ckpt_arg,
            lora_adapter=resolved_lora_arg,
            verbose=verbose,
        )

        if verbose:
            print("[stage] torch checkpoint infer")

        effective_lora_adapter = resolved_lora_arg
        # JSON-task LoRA may hurt open-domain chat; allow disabling it for chat turns.
        if chat_disable_lora and intent.get("action") != "tts":
            effective_lora_adapter = None

        try:
            model_result = infer_with_checkpoint(
                resolved_ckpt,
                text,
                verbose=verbose,
                lora_adapter=effective_lora_adapter,
                history=history,
                max_history_turns=max_history_turns,
            )
        except Exception as e:
            if verbose:
                print(f"[warn] checkpoint infer failed: {e}")
                print("[warn] fallback to retrieval/text mode instead of exiting")
            fallback_index = PROJECT_ROOT / "checkpoints/retrieval_index.json"
            if fallback_index.exists() and not disable_retrieval:
                candidate = retrieve_answer(fallback_index, text)
                if candidate is not None:
                    score = float(candidate.get("score", 0.0))
                    if score >= float(retrieval_min_score):
                        return candidate
            return {
                "action": "text",
                "text": "当前 checkpoint 与运行时代码不兼容，已跳过该轮模型推理。"
                "建议使用 --hf-model-dir MiniMind2 作为展示路径。",
            }

        # If model output is empty/default, back off to retrieval instead of
        # always returning the placeholder sentence.
        model_text = str(model_result.get("text", "")).strip()
        placeholder = "我还在学习中，可以换个问法再试一次。"
        if model_result.get("action") == "text" and (
            not model_text or model_text == placeholder or _is_prompt_echo(model_text)
        ):
            fallback_index = PROJECT_ROOT / "checkpoints/retrieval_index.json"
            if fallback_index.exists() and not disable_retrieval:
                candidate = retrieve_answer(fallback_index, text)
                if candidate is not None:
                    score = float(candidate.get("score", 0.0))
                    if score >= float(retrieval_min_score):
                        if verbose:
                            print(
                                f"[infer] model text empty/default, fallback retrieval hit score={score:.4f}"
                            )
                        model_result = candidate

        if routing == "model_first":
            return model_result

        if routing == "compare":
            selected = model_result
            selected_by = "model"
            if (
                model_result.get("action") in {"none", ""}
                and intent.get("action") == "tts"
            ):
                selected = intent
                selected_by = "rule"
            out = dict(selected)
            out["_compare"] = {
                "selected_by": selected_by,
                "model_result": model_result,
                "rule_result": intent,
            }
            return out

        # routing=rule_first and no rule hit => use model result.
        return model_result

    fallback_ckpt = PROJECT_ROOT / "checkpoints/checkpoint-latest.json"
    fallback_index = PROJECT_ROOT / "checkpoints/retrieval_index.json"
    if fallback_ckpt.exists() and fallback_index.exists():
        if intent.get("action") == "tts":
            return {
                "action": "tts",
                "text": str(intent.get("text", "")).strip() or text,
            }

        if disable_retrieval:
            return {"action": "text", "text": "当前运行在 fallback 模式，检索已禁用。"}

        if verbose:
            print("[stage] fallback retrieval infer")
        candidate = retrieve_answer(fallback_index, text)
        if candidate is not None:
            score = float(candidate.get("score", 0.0))
            if score >= float(retrieval_min_score):
                if routing == "compare":
                    out = dict(candidate)
                    out["_compare"] = {
                        "selected_by": "retrieval",
                        "model_result": None,
                        "rule_result": intent,
                        "retrieval_result": candidate,
                    }
                    return out
                return candidate
            if verbose:
                print(
                    f"[infer] retrieval score too low: {score:.4f} < {float(retrieval_min_score):.4f}"
                )
        if verbose:
            print("[infer] retrieval miss, switch to rule-based tts parser")
        miss = {
            "action": "text",
            "text": "我暂时没有命中可靠答案，请换个问法或切换到 checkpoint 推理模式。",
        }
        if routing == "compare":
            miss["_compare"] = {
                "selected_by": "fallback_text",
                "model_result": None,
                "rule_result": intent,
                "retrieval_result": None,
            }
        return miss

    if verbose:
        print("[stage] pure rule-based tts parser")
    intent = rule_based_tts(text)
    if intent.get("action") == "none":
        return {"action": "text", "text": "当前仅支持 TTS 指令解析模式。"}
    return intent


if __name__ == "__main__":
    main()
