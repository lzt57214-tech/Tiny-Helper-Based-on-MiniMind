import argparse
import json
import re
import sys
from pathlib import Path

try:
    from infer_and_tts import maybe_speak
except ModuleNotFoundError:
    THIS_DIR = Path(__file__).resolve().parent
    if str(THIS_DIR) not in sys.path:
        sys.path.insert(0, str(THIS_DIR))
    from infer_and_tts import maybe_speak


ACTION_KEYS = ["action", "class", "intent", "type"]
TEXT_KEYS = ["text", "content", "message", "value"]


def normalize_ws(text: str) -> str:
    return " ".join(str(text or "").strip().split())


def normalize_action(action: str) -> str:
    return str(action or "").strip().lower()


def extract_json_obj(raw_text: str):
    text = str(raw_text or "").strip()
    if not text:
        return None

    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None

    candidate = text[start : end + 1]
    try:
        obj = json.loads(candidate)
    except Exception:
        return None
    return obj if isinstance(obj, dict) else None


def parse_action_text(raw_text: str, default_action: str):
    obj = extract_json_obj(raw_text)
    if isinstance(obj, dict):
        action = ""
        for key in ACTION_KEYS:
            value = obj.get(key)
            if isinstance(value, str) and value.strip():
                action = normalize_action(value)
                break

        text = ""
        for key in TEXT_KEYS:
            value = obj.get(key)
            if isinstance(value, str) and value.strip():
                text = normalize_ws(value)
                break

        if action and text:
            return {"action": action, "text": text}
        if text:
            return {"action": normalize_action(default_action), "text": text}

    clean_text = normalize_ws(raw_text)
    # Remove single leading assistant marker if present.
    clean_text = re.sub(r"^助手\s*[:：]\s*", "", clean_text)
    return {
        "action": normalize_action(default_action),
        "text": clean_text,
    }


def resolve_optional_path(path_value: Path | None):
    if path_value is None:
        return None
    p = Path(path_value)
    return p if p.exists() else None


def run_once(
    user_text: str,
    runner,
    max_new_tokens: int,
    temperature: float,
    do_sample: bool,
    default_action: str,
):
    result = runner(
        user_text,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        do_sample=do_sample,
    )
    raw_text = str(result.get("text", "")).strip()
    parsed = parse_action_text(raw_text, default_action=default_action)

    if not parsed.get("text"):
        parsed["text"] = normalize_ws(user_text)
    if not parsed.get("action"):
        parsed["action"] = normalize_action(default_action)

    return parsed, raw_text


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Simple stage1+LoRA chat runtime. "
            "Model output is normalized to {action,text}."
        )
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/stage1_pretrain/checkpoint-latest.pt"),
    )
    parser.add_argument(
        "--lora-adapter",
        type=Path,
        default=Path("checkpoints/stage1_lora_action/lora-adapter-latest.pt"),
    )
    parser.add_argument("--text", type=str, default="")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--show-json", action="store_true")
    parser.add_argument("--show-raw", action="store_true")
    parser.add_argument("--speak", action="store_true")
    parser.add_argument("--default-action", type=str, default="chat")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.4)
    parser.add_argument("--do-sample", action="store_true")
    args = parser.parse_args()

    try:
        from infer_strict import build_runner
    except Exception as e:
        raise RuntimeError(
            "Failed to import infer_strict runner. "
            "Please run this script in the same environment as training/inference."
        ) from e

    if not args.checkpoint.exists():
        raise RuntimeError(f"checkpoint not found: {args.checkpoint}")

    lora_adapter = resolve_optional_path(args.lora_adapter)
    if args.lora_adapter is not None and lora_adapter is None:
        print(
            f"[warn] lora adapter not found, fallback to base only: {args.lora_adapter}"
        )

    runner = build_runner(
        checkpoint=args.checkpoint,
        lora_adapter=lora_adapter,
        verbose=False,
    )

    if args.interactive:
        print("[chat_tts] input exit or quit to stop")
        while True:
            try:
                user_text = input("你: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n[chat_tts] bye")
                break

            if not user_text:
                continue
            if user_text.lower() in {"exit", "quit"}:
                print("[chat_tts] bye")
                break

            out, raw_text = run_once(
                user_text=user_text,
                runner=runner,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                do_sample=args.do_sample,
                default_action=args.default_action,
            )
            if args.show_json:
                print(json.dumps(out, ensure_ascii=False))
            if args.show_raw:
                print(f"[raw] {raw_text}")
            print(f"助手: {out.get('text', '')}")
            if args.speak and out.get("action") == "tts":
                maybe_speak({"action": "tts", "text": out.get("text", "")})
        return

    if not args.text.strip():
        raise RuntimeError("--text is required when --interactive is not set")

    out, raw_text = run_once(
        user_text=args.text,
        runner=runner,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        do_sample=args.do_sample,
        default_action=args.default_action,
    )
    if args.show_json:
        print(json.dumps(out, ensure_ascii=False))
    else:
        print(out.get("text", ""))
    if args.show_raw:
        print(f"[raw] {raw_text}")
    if args.speak and out.get("action") == "tts":
        maybe_speak({"action": "tts", "text": out.get("text", "")})


if __name__ == "__main__":
    main()
