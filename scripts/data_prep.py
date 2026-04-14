import argparse
import json
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SFT = ROOT / "dataset" / "processed" / "sft.jsonl"
DEFAULT_TTS_STRUCTURED = ROOT / "dataset" / "processed" / "tts_structured.jsonl"
DEFAULT_OUTPUT = ROOT / "dataset" / "processed" / "lora_stage1_action.jsonl"


def resolve_path(path_like: str) -> Path:
    p = Path(path_like)
    return p if p.is_absolute() else (ROOT / p)


def iter_json_lines(path: Path):
    encodings = ["utf-8", "utf-8-sig", "gb18030"]
    for enc in encodings:
        try:
            with path.open("r", encoding=enc) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(row, dict):
                        yield row
            return
        except UnicodeDecodeError:
            continue

    # Last-resort fallback for mixed encodings.
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                yield row


def parse_json_object(raw):
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        return None

    text = raw.strip()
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


def compact_json(action: str, text: str) -> str:
    return json.dumps(
        {"action": action, "text": text},
        ensure_ascii=False,
        separators=(",", ":"),
    )


def load_tts_samples(tts_path: Path):
    rows = []
    seen = set()

    for item in iter_json_lines(tts_path):
        inp = str(item.get("input", "")).strip()
        out_obj = parse_json_object(item.get("output"))
        if not inp or not out_obj:
            continue

        action = str(out_obj.get("action", "")).strip().lower()
        text = str(out_obj.get("text", "")).strip()
        if action != "tts" or not text:
            continue

        key = (inp, text)
        if key in seen:
            continue
        seen.add(key)
        rows.append(key)

    return rows


def load_chat_samples(sft_path: Path, target_count: int, seed: int):
    if target_count <= 0:
        return [], 0

    rng = random.Random(seed)
    reservoir = []
    valid_seen = 0

    # Reservoir sampling keeps memory fixed while preserving uniform randomness.
    for item in iter_json_lines(sft_path):
        inp = str(item.get("input", "")).strip()
        out = str(item.get("output", "")).strip()
        if not inp or not out:
            continue

        pair = (inp, out)
        valid_seen += 1

        if len(reservoir) < target_count:
            reservoir.append(pair)
            continue

        pick = rng.randint(0, valid_seen - 1)
        if pick < target_count:
            reservoir[pick] = pair

    return reservoir, valid_seen


def build_lora_dataset(
    sft_path: Path,
    tts_path: Path,
    output_path: Path,
    tts_count: int,
    chat_count: int,
    chat_action: str,
    seed: int,
    shuffle: bool,
):
    if tts_count <= 0 or chat_count <= 0:
        raise RuntimeError("tts_count and chat_count must be > 0")

    if not sft_path.exists():
        raise RuntimeError(f"SFT file not found: {sft_path}")
    if not tts_path.exists():
        raise RuntimeError(f"TTS structured file not found: {tts_path}")

    tts_source = load_tts_samples(tts_path)
    if not tts_source:
        raise RuntimeError(f"No valid tts samples in: {tts_path}")

    chat_source, chat_pool_size = load_chat_samples(
        sft_path,
        target_count=chat_count,
        seed=seed,
    )
    if len(chat_source) < chat_count:
        raise RuntimeError(
            f"Not enough chat samples in {sft_path}. "
            f"required={chat_count}, loaded={len(chat_source)}, valid_pool={chat_pool_size}"
        )

    tts_rows = []
    for i in range(tts_count):
        inp, text = tts_source[i % len(tts_source)]
        tts_rows.append(
            {
                "input": inp,
                "output": compact_json("tts", text),
                "source": "lora_stage1_tts",
            }
        )

    chat_rows = []
    normalized_chat_action = str(chat_action).strip() or "chat"
    for inp, out in chat_source:
        chat_rows.append(
            {
                "input": inp,
                "output": compact_json(normalized_chat_action, out),
                "source": "lora_stage1_chat",
            }
        )

    merged = tts_rows + chat_rows
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(merged)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for row in merged:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "output": str(output_path),
        "total": len(merged),
        "tts_target": tts_count,
        "chat_target": chat_count,
        "chat_action": normalized_chat_action,
        "tts_unique_source": len(tts_source),
        "chat_loaded_from_sft": len(chat_source),
        "chat_valid_pool": int(chat_pool_size),
        "chat_sample_method": "random_reservoir",
        "shuffle": bool(shuffle),
        "seed": int(seed),
        "sft_path": str(sft_path),
        "tts_path": str(tts_path),
    }

    summary_path = output_path.with_suffix(".summary.json")
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return summary


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Build stage1-direct LoRA dataset with unified JSON output schema. "
            'Output format: {"action":"...","text":"..."}.'
        )
    )
    parser.add_argument("--sft-path", type=str, default=str(DEFAULT_SFT))
    parser.add_argument("--tts-path", type=str, default=str(DEFAULT_TTS_STRUCTURED))
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT))
    parser.add_argument("--tts-count", type=int, default=2000)
    parser.add_argument("--chat-count", type=int, default=2000)
    parser.add_argument(
        "--chat-action",
        type=str,
        default="chat",
        help="Action value for chat samples. Default: chat.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shuffle", action="store_true")
    args = parser.parse_args()

    sft_path = resolve_path(args.sft_path)
    tts_path = resolve_path(args.tts_path)
    output_path = resolve_path(args.output)

    summary = build_lora_dataset(
        sft_path=sft_path,
        tts_path=tts_path,
        output_path=output_path,
        tts_count=int(args.tts_count),
        chat_count=int(args.chat_count),
        chat_action=args.chat_action,
        seed=int(args.seed),
        shuffle=bool(args.shuffle),
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
