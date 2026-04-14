import argparse
import json
import random
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple


THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))


@dataclass
class ChatCase:
    prompt: str
    expected_keywords: List[str]


ACTION_KEYS = ["action", "class", "intent", "type"]
TEXT_KEYS = ["text", "content", "message", "value"]


def normalize_action(action: str) -> str:
    return str(action or "").strip().lower()


def normalize_text(text: str) -> str:
    return " ".join(str(text or "").strip().split())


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


def parse_action_text(raw_text: str, default_action: str) -> Dict[str, str]:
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
                text = normalize_text(value)
                break

        if action and text:
            return {"action": action, "text": text}
        if text:
            return {"action": normalize_action(default_action), "text": text}

    clean_text = normalize_text(raw_text)
    clean_text = re.sub(r"^助手\s*[:：]\s*", "", clean_text)
    return {
        "action": normalize_action(default_action),
        "text": clean_text,
    }


def repeated_char_penalty(text: str) -> float:
    if not text:
        return 1.0
    run = 1
    worst = 1
    for i in range(1, len(text)):
        if text[i] == text[i - 1]:
            run += 1
            worst = max(worst, run)
        else:
            run = 1
    if worst <= 2:
        return 1.0
    if worst >= 8:
        return 0.2
    return max(0.2, 1.0 - (worst - 2) * 0.15)


def contains_json_leak(text: str) -> bool:
    t = normalize_text(text)
    if not t:
        return False
    if '{"action"' in t or '"action":' in t:
        return True
    if t.startswith("{") and t.endswith("}"):
        return True
    return False


def keyword_recall(answer: str, expected_keywords: List[str]) -> float:
    if not expected_keywords:
        return 1.0
    ans = normalize_text(answer)
    hits = 0
    for kw in expected_keywords:
        if kw and kw in ans:
            hits += 1
    return hits / max(len(expected_keywords), 1)


def length_score(answer: str) -> float:
    n = len(normalize_text(answer))
    if n <= 0:
        return 0.0
    if n < 8:
        return 0.3
    if n < 20:
        return 0.6
    if n <= 220:
        return 1.0
    if n <= 360:
        return 0.8
    return 0.6


def fluency_score(answer: str) -> float:
    ans = normalize_text(answer)
    if not ans:
        return 0.0
    punct = sum(1 for ch in ans if ch in "，。！？；：,.!?;:")
    punct_ratio = punct / max(len(ans), 1)
    punct_factor = 1.0
    if punct_ratio > 0.35:
        punct_factor = max(0.5, 1.0 - (punct_ratio - 0.35) * 1.2)

    repeat_factor = repeated_char_penalty(ans)
    return max(0.0, min(1.0, 0.6 * repeat_factor + 0.4 * punct_factor))


def evaluate_chat_answer(case: ChatCase, action: str, answer: str) -> Dict[str, float]:
    action = normalize_action(action)
    answer = normalize_text(answer)

    relevance = keyword_recall(answer, case.expected_keywords)
    completeness = length_score(answer)
    fluency = fluency_score(answer)
    format_clean = 0.2 if contains_json_leak(answer) else 1.0
    intent_ok = 1.0 if action == "chat" else 0.0

    total = (
        0.35 * relevance
        + 0.2 * completeness
        + 0.2 * fluency
        + 0.15 * format_clean
        + 0.1 * intent_ok
    )

    return {
        "relevance": round(relevance, 4),
        "completeness": round(completeness, 4),
        "fluency": round(fluency, 4),
        "format_clean": round(format_clean, 4),
        "intent_ok": round(intent_ok, 4),
        "total": round(total, 4),
    }


def build_chat_cases() -> List[ChatCase]:
    return [
        ChatCase("编写一首抒情诗，描述在日落时刻的景象", ["抒情", "日落"]),
        ChatCase("如何提高睡眠质量", ["睡眠", "提高"]),
        ChatCase("描述一道难以解决的数学问题。 哥德巴赫猜想", ["数学", "哥德巴赫猜想"]),
        ChatCase("Python里列表和元组有什么区别？", ["列表", "元组"]),
        ChatCase("写一个快速排查训练loss不下降的方法。", ["loss", "排查"]),
        ChatCase("如果我压力很大，给我一个可执行的放松方案。", ["放松", "执行"]),
        ChatCase("简要解释一下LoRA是什么。", ["LoRA"]),
        ChatCase("现在请和我正常聊天，不要输出JSON。", ["聊天"]),
        ChatCase("给我一个docker启动失败的排查顺序。", ["docker", "排查"]),
        ChatCase("什么是过拟合？怎么缓解？", ["过拟合", "缓解"]),
        ChatCase("解释一下学习率过大可能带来的问题。", ["学习率", "问题"]),
        ChatCase("如何快速判断模型是否出现灾难性遗忘？", ["遗忘", "判断"]),
        ChatCase("请给我一个排查显存不足的步骤列表。", ["显存", "排查"]),
        ChatCase("把今天的训练计划拆成上午和下午两个阶段。", ["上午", "下午"]),
        ChatCase("为什么有时候验证集准确率比训练集高？", ["验证集", "训练集"]),
        ChatCase("请用通俗语言解释一下梯度裁剪。", ["梯度", "裁剪"]),
        ChatCase("给我一个可执行的周学习计划模板。", ["计划", "模板"]),
        ChatCase("如何在不增加太多成本的前提下提升效果？", ["成本", "提升"]),
        ChatCase("如果输出格式混乱，应该怎么定位问题？", ["格式", "定位"]),
        ChatCase("请总结下做LoRA实验时最容易忽略的三件事。", ["LoRA", "忽略"]),
    ]


def infer_one(
    runner,
    user_text: str,
    max_new_tokens: int,
    temperature: float,
    do_sample: bool,
    default_action: str,
) -> Tuple[Dict[str, str], str]:
    result = runner(
        user_text,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        do_sample=do_sample,
    )
    raw = str(result.get("text", "")).strip()
    out = parse_action_text(raw, default_action=default_action)
    if not out.get("text"):
        out["text"] = normalize_text(user_text)
    if not out.get("action"):
        out["action"] = normalize_action(default_action)
    out = {
        "action": normalize_action(out.get("action", "")),
        "text": normalize_text(out.get("text", "")),
    }
    return out, str(raw or "")


def evaluate_chat_capability(
    runner,
    max_new_tokens: int,
    temperature: float,
    do_sample: bool,
) -> Dict:
    cases = build_chat_cases()
    rows = []
    totals = []
    metric_names = [
        "relevance",
        "completeness",
        "fluency",
        "format_clean",
        "intent_ok",
        "total",
    ]
    metric_sums = {name: 0.0 for name in metric_names}

    for idx, case in enumerate(cases, start=1):
        out, raw = infer_one(
            runner=runner,
            user_text=case.prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=do_sample,
            default_action="chat",
        )
        score = evaluate_chat_answer(case, out["action"], out["text"])
        totals.append(score["total"])
        for name in metric_names:
            metric_sums[name] += float(score[name])
        rows.append(
            {
                "id": idx,
                "prompt": case.prompt,
                "expected_keywords": case.expected_keywords,
                "pred_action": out["action"],
                "answer": out["text"],
                "raw": raw,
                "score": score,
            }
        )

    overall = {
        "case_count": len(rows),
        "avg_total": round(sum(totals) / max(len(totals), 1), 4),
        "pass_rate_ge_0_6": round(
            sum(1 for x in totals if x >= 0.6) / max(len(totals), 1), 4
        ),
        "avg_scores": {
            name: round(metric_sums[name] / max(len(rows), 1), 4)
            for name in metric_names
        },
    }

    return {
        "summary": overall,
        "cases": rows,
    }


def build_tts_intent_sentence(rng: random.Random) -> str:
    templates = [
        "请朗读：{text}",
        "读一下下面这句：{text}",
        "请用男声慢速小声朗读：{text}",
        "请用女声正常语速正常音量朗读：{text}",
        "帮我播报一下：{text}",
    ]
    texts = [
        "请检查最新推理结果",
        "依赖安装已经完成",
        "推理服务正在稳定运行",
        "训练任务已结束",
        "现在开始语音播报",
    ]
    return rng.choice(templates).format(text=rng.choice(texts))


def build_chat_intent_sentence(rng: random.Random) -> str:
    templates = [
        "你好，和我聊聊天。",
        "解释一下LoRA和全量微调的区别。",
        "我今天有点焦虑，给我一些建议。",
        "帮我总结一下今天的开发任务。",
        "写一个训练排错的清单给我。",
        "你觉得学习深度学习应该从哪里开始？",
        "告诉我为什么loss会震荡。",
    ]
    return rng.choice(templates)


def generate_intent_eval_cases(total_cases: int, seed: int) -> List[Dict[str, str]]:
    total_cases = max(2, int(total_cases))
    tts_n = total_cases // 2
    chat_n = total_cases - tts_n

    rng = random.Random(seed)
    rows = []

    for _ in range(tts_n):
        rows.append({"text": build_tts_intent_sentence(rng), "label": "tts"})
    for _ in range(chat_n):
        rows.append({"text": build_chat_intent_sentence(rng), "label": "chat"})

    rng.shuffle(rows)
    return rows


def evaluate_intent_recognition(
    runner,
    total_cases: int,
    seed: int,
    max_new_tokens: int,
    temperature: float,
    do_sample: bool,
) -> Dict:
    cases = generate_intent_eval_cases(total_cases=total_cases, seed=seed)
    rows = []

    correct = 0
    cm = {
        "chat": {"chat": 0, "tts": 0, "unknown": 0},
        "tts": {"chat": 0, "tts": 0, "unknown": 0},
    }

    for idx, case in enumerate(cases, start=1):
        out, raw = infer_one(
            runner=runner,
            user_text=case["text"],
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=do_sample,
            default_action="chat",
        )
        pred = normalize_action(out.get("action", ""))
        if pred not in {"chat", "tts"}:
            pred = "unknown"

        label = case["label"]
        cm[label][pred] += 1
        hit = pred == label
        if hit:
            correct += 1

        rows.append(
            {
                "id": idx,
                "text": case["text"],
                "label": label,
                "pred": pred,
                "correct": hit,
                "answer": out.get("text", ""),
                "raw": raw,
            }
        )

    total = len(cases)
    acc = correct / max(total, 1)

    recall_chat = cm["chat"]["chat"] / max(
        cm["chat"]["chat"] + cm["chat"]["tts"] + cm["chat"]["unknown"], 1
    )
    recall_tts = cm["tts"]["tts"] / max(
        cm["tts"]["chat"] + cm["tts"]["tts"] + cm["tts"]["unknown"], 1
    )

    return {
        "summary": {
            "total_cases": total,
            "accuracy": round(acc, 4),
            "recall_chat": round(recall_chat, 4),
            "recall_tts": round(recall_tts, 4),
        },
        "confusion_matrix": cm,
        "cases": rows,
    }


def load_runner(checkpoint: Path, lora_adapter: Path | None):
    try:
        from infer_strict import build_runner
    except Exception as e:
        raise RuntimeError("Failed to import infer_strict.build_runner") from e

    if not checkpoint.exists():
        raise RuntimeError(f"checkpoint not found: {checkpoint}")

    adapter = (
        lora_adapter if (lora_adapter is not None and lora_adapter.exists()) else None
    )
    return build_runner(checkpoint=checkpoint, lora_adapter=adapter, verbose=False)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Automatic small-model evaluation: "
            "(1) chat capability scoring, "
            "(2) 50-case dual-intent recognition accuracy."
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
    parser.add_argument("--intent-cases", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--do-sample", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("logs/auto_model_eval_report.json"),
    )
    parser.add_argument("--print-samples", type=int, default=3)
    args = parser.parse_args()

    t0 = time.time()
    runner = load_runner(args.checkpoint, args.lora_adapter)

    chat_report = evaluate_chat_capability(
        runner=runner,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        do_sample=args.do_sample,
    )
    intent_report = evaluate_intent_recognition(
        runner=runner,
        total_cases=args.intent_cases,
        seed=args.seed,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        do_sample=args.do_sample,
    )

    final = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": {
            "checkpoint": str(args.checkpoint),
            "lora_adapter": str(args.lora_adapter),
            "intent_cases": int(args.intent_cases),
            "seed": int(args.seed),
            "max_new_tokens": int(args.max_new_tokens),
            "temperature": float(args.temperature),
            "do_sample": bool(args.do_sample),
        },
        "chat_eval": chat_report,
        "intent_eval": intent_report,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("=== Chat Evaluation ===")
    print(json.dumps(chat_report["summary"], ensure_ascii=False))
    print("=== Intent Evaluation ===")
    print(json.dumps(intent_report["summary"], ensure_ascii=False))
    print(f"Report saved: {args.output}")

    n = max(0, int(args.print_samples))
    if n > 0:
        print("=== Sample Chat Cases ===")
        for item in chat_report["cases"][:n]:
            print(
                json.dumps(
                    {
                        "prompt": item["prompt"],
                        "pred_action": item["pred_action"],
                        "answer": item["answer"],
                        "score": item["score"],
                    },
                    ensure_ascii=False,
                )
            )

        print("=== Sample Intent Cases ===")
        for item in intent_report["cases"][:n]:
            print(
                json.dumps(
                    {
                        "text": item["text"],
                        "label": item["label"],
                        "pred": item["pred"],
                        "correct": item["correct"],
                    },
                    ensure_ascii=False,
                )
            )


if __name__ == "__main__":
    main()
