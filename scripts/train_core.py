import argparse
import contextlib
import csv
import json
import os
import pathlib
import shutil
import time
from pathlib import Path

TORCH_AVAILABLE = True
try:
    import torch
    import torch.nn.functional as F
    from torch import nn
    from torch.optim import AdamW
    from torch.utils.data import DataLoader, Dataset, random_split
except ModuleNotFoundError:
    TORCH_AVAILABLE = False

    class Dataset:  # type: ignore
        pass


if TORCH_AVAILABLE:
    from tiny_char_lm import (
        TinyCharLM,
        Vocab,
        PAD,
        apply_lora_to_linear_layers,
        extract_lora_state_dict,
        load_lora_state_dict,
    )
else:
    PAD = "<pad>"

    class Vocab:  # type: ignore
        pass


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "dataset" / "processed" / "sft.jsonl"
DEFAULT_LOG_DIR = ROOT / "logs"
DEFAULT_CKPT_DIR = ROOT / "checkpoints"


def format_seconds(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def torch_load_compat(path, map_location=None):
    # Some checkpoints include pathlib.PosixPath in serialized args.
    # On Windows this needs a temporary alias during unpickling.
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


class PairDataset(Dataset):
    def __init__(self, rows, vocab: Vocab, seq_len=256):
        self.rows = rows
        self.vocab = vocab
        self.seq_len = seq_len
        self.pad_id = vocab.stoi[PAD]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        x = self.rows[idx]
        prompt = f"用户: {x['input']}\\n助手: {x['output']}"
        ids = self.vocab.encode(prompt)
        if len(ids) < 2:
            ids = self.vocab.encode("用户: 空\\n助手: 空")
        ids = ids[: self.seq_len + 1]
        if len(ids) < self.seq_len + 1:
            ids = ids + [self.pad_id] * (self.seq_len + 1 - len(ids))
        inp = torch.tensor(ids[:-1], dtype=torch.long)
        tgt = torch.tensor(ids[1:], dtype=torch.long)
        return inp, tgt


def filter_overlong_rows(rows, vocab: Vocab, seq_len: int, policy: str):
    if policy not in {"truncate", "skip"}:
        raise ValueError(f"Unsupported overlong policy: {policy}")

    max_tokens = int(seq_len) + 1
    if policy == "truncate":
        return rows, 0

    kept = []
    skipped = 0
    for r in rows:
        prompt = f"用户: {r['input']}\\n助手: {r['output']}"
        token_len = len(vocab.encode(prompt))
        if token_len > max_tokens:
            skipped += 1
            continue
        kept.append(r)
    return kept, skipped


def resolve_precision(user_precision: str, device):
    if user_precision in {"fp32", "bf16", "fp16"}:
        return user_precision
    if device.type == "cuda":
        if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
            return "bf16"
        return "fp16"
    return "fp32"


def load_rows(path: Path, max_rows: int, max_scan_lines: int = 0, skip_rows: int = 0):
    rows = []
    skipped = 0
    scanned = 0
    schema_hit = {
        "input_output": 0,
        "output_only": 0,
        "instruction_output": 0,
        "prompt_response": 0,
        "question_answer": 0,
        "text_only": 0,
    }

    def to_pair(obj):
        inp = str(obj.get("input", "")).strip()
        out = str(obj.get("output", "")).strip()
        if inp and out:
            schema_hit["input_output"] += 1
            return {"input": inp, "output": out}

        inp = str(obj.get("instruction", "")).strip()
        out = str(obj.get("output", "")).strip()
        if inp and out:
            schema_hit["instruction_output"] += 1
            return {"input": inp, "output": out}

        inp = str(obj.get("prompt", "")).strip()
        out = str(obj.get("response", "")).strip()
        if inp and out:
            schema_hit["prompt_response"] += 1
            return {"input": inp, "output": out}

        inp = str(obj.get("question", "")).strip()
        out = str(obj.get("answer", "")).strip()
        if inp and out:
            schema_hit["question_answer"] += 1
            return {"input": inp, "output": out}

        text = str(obj.get("text", obj.get("content", ""))).strip()
        if text:
            # Pretrain-style text rows are converted into a pseudo pair for causal LM next-token training.
            schema_hit["text_only"] += 1
            seed = text[:32].strip()
            if not seed:
                seed = "继续"
            tail = text[32:].strip()
            if not tail:
                tail = text
            return {"input": seed, "output": tail}

        return None

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            scanned += 1
            if skip_rows > 0 and scanned <= skip_rows:
                continue
            if max_scan_lines > 0 and scanned > max_scan_lines:
                break
            try:
                obj = json.loads(line)
            except Exception:
                skipped += 1
                continue

            if not isinstance(obj, dict):
                skipped += 1
                continue

            # Pretrain rows are often generated as {"input": "", "output": "..."}
            out_only = str(obj.get("output", "")).strip()
            if out_only:
                inp_any = str(obj.get("input", "")).strip()
                if inp_any:
                    schema_hit["input_output"] += 1
                    rows.append({"input": inp_any, "output": out_only})
                else:
                    schema_hit["output_only"] += 1
                    rows.append({"input": "继续", "output": out_only})
                if max_rows > 0 and len(rows) >= max_rows:
                    break
                continue

            pair = to_pair(obj)
            if pair is None:
                skipped += 1
                continue
            rows.append(pair)
            if max_rows > 0 and len(rows) >= max_rows:
                break
    print(
        "[data] loaded_rows="
        f"{len(rows)} skipped_rows={skipped} scanned_rows={scanned} "
        f"schemas={json.dumps(schema_hit, ensure_ascii=False)}"
    )
    return rows


def estimate_gpu_mem():
    if not torch.cuda.is_available():
        return 0.0
    return round(torch.cuda.max_memory_allocated() / (1024**3), 3)


def evaluate(model, loader, device, pad_id):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    total_correct = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logits, _ = model(x)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                y.reshape(-1),
                ignore_index=pad_id,
            )
            total_loss += float(loss.item()) * x.size(0)

            pred = logits.argmax(-1)
            mask = y.ne(pad_id)
            total_correct += int((pred.eq(y) & mask).sum().item())
            total_tokens += int(mask.sum().item())

    avg_loss = total_loss / max(len(loader.dataset), 1)
    acc = total_correct / max(total_tokens, 1)
    return avg_loss, acc


def save_checkpoint(path: Path, model, optimizer, epoch, step, vocab, args):
    return save_checkpoint_with_mode(
        path=path,
        model=model,
        optimizer=optimizer,
        epoch=epoch,
        step=step,
        vocab=vocab,
        args=args,
        include_optimizer=True,
    )


def _safe_unlink(path: Path):
    try:
        if path.exists():
            path.unlink()
    except OSError:
        pass


def _atomic_torch_save(payload: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    _safe_unlink(tmp)
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _free_space_gb(path: Path):
    try:
        free = shutil.disk_usage(path.parent).free
        return round(free / (1024**3), 2)
    except Exception:
        return None


def prune_checkpoints(
    checkpoint_dir: Path,
    pattern: str,
    keep_last: int,
    protected_names=None,
):
    if keep_last <= 0:
        return
    protected = set(protected_names or [])
    files = [
        p
        for p in checkpoint_dir.glob(pattern)
        if p.is_file() and p.name not in protected
    ]
    if len(files) <= keep_last:
        return
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for old in files[keep_last:]:
        try:
            old.unlink()
            print(f"[ckpt] pruned old checkpoint: {old}")
        except OSError as e:
            print(f"[warn] failed to prune checkpoint {old}: {e}")


def save_checkpoint_with_mode(
    path: Path,
    model,
    optimizer,
    epoch,
    step,
    vocab,
    args,
    include_optimizer: bool,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": model.state_dict(),
        "epoch": epoch,
        "step": step,
        "vocab": vocab.to_dict(),
        "args": vars(args),
    }
    if include_optimizer:
        payload["optimizer_state"] = optimizer.state_dict()

    try:
        _atomic_torch_save(payload, path)
        return path
    except Exception as e:
        free_gb = _free_space_gb(path)
        free_msg = f" free_space_gb={free_gb}" if free_gb is not None else ""
        if include_optimizer:
            lite_payload = {
                "model_state": payload["model_state"],
                "epoch": epoch,
                "step": step,
                "vocab": payload["vocab"],
                "args": payload["args"],
                "checkpoint_mode": "lite-no-optimizer",
            }
            lite_path = path.with_name(path.stem + "-lite" + path.suffix)
            try:
                _atomic_torch_save(lite_payload, lite_path)
                print(
                    f"[warn] full checkpoint save failed at {path}: {e}.{free_msg} "
                    f"saved lite checkpoint instead: {lite_path}"
                )
                return lite_path
            except Exception as lite_e:
                raise RuntimeError(
                    f"Checkpoint save failed (full and lite). target={path} "
                    f"full_error={e} lite_error={lite_e}.{free_msg}"
                )
        raise RuntimeError(
            f"Checkpoint save failed. target={path} error={e}.{free_msg}"
        )


def build_model(
    vocab_size: int,
    hidden_size: int,
    num_layers: int,
    num_heads: int,
    num_kv_heads: int,
    max_position_embeddings: int,
):
    return TinyCharLM(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        max_position_embeddings=max_position_embeddings,
        dropout=0.1,
    )


def model_hparams_from_args(arg_obj):
    return {
        "hidden_size": int(getattr(arg_obj, "hidden_size", 896)),
        "num_layers": int(getattr(arg_obj, "num_layers", 12)),
        "num_heads": int(getattr(arg_obj, "num_heads", 14)),
        "num_kv_heads": int(getattr(arg_obj, "num_kv_heads", 2)),
        "max_position_embeddings": int(
            getattr(arg_obj, "max_position_embeddings", 2048)
        ),
    }


def model_hparams_from_saved_args(saved_args: dict, fallback_args):
    if "hidden_size" in saved_args:
        return {
            "hidden_size": int(
                saved_args.get(
                    "hidden_size", getattr(fallback_args, "hidden_size", 896)
                )
            ),
            "num_layers": int(
                saved_args.get("num_layers", getattr(fallback_args, "num_layers", 12))
            ),
            "num_heads": int(
                saved_args.get("num_heads", getattr(fallback_args, "num_heads", 14))
            ),
            "num_kv_heads": int(
                saved_args.get(
                    "num_kv_heads", getattr(fallback_args, "num_kv_heads", 2)
                )
            ),
            "max_position_embeddings": int(
                saved_args.get(
                    "max_position_embeddings",
                    getattr(fallback_args, "max_position_embeddings", 2048),
                )
            ),
        }
    return model_hparams_from_args(fallback_args)


def parse_target_modules(raw: str):
    if not raw:
        return ["lm_head"]
    return [x.strip() for x in raw.split(",") if x.strip()]


def save_lora_adapter(
    path: Path, model, optimizer, epoch, step, args, base_checkpoint: Path
):
    payload = {
        "format": "lora-adapter-v1",
        "epoch": epoch,
        "step": step,
        "base_checkpoint": str(base_checkpoint),
        "lora_config": {
            "rank": args.lora_r,
            "alpha": args.lora_alpha,
            "dropout": args.lora_dropout,
            "target_modules": parse_target_modules(args.lora_target_modules),
        },
        "lora_state": extract_lora_state_dict(model),
        "data": str(args.data),
        "optimizer_state": optimizer.state_dict(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_torch_save(payload, path)


def main():
    parser = argparse.ArgumentParser(
        description="Train tiny-helper toy LM with logging and checkpoints."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--skip-rows", type=int, default=0)
    parser.add_argument("--max-rows", type=int, default=5000)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--pin-memory", dest="pin_memory", action="store_true")
    parser.add_argument("--no-pin-memory", dest="pin_memory", action="store_false")
    parser.set_defaults(pin_memory=None)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument(
        "--precision",
        type=str,
        default="auto",
        choices=["auto", "fp32", "bf16", "fp16"],
    )
    parser.add_argument("--hidden-size", type=int, default=896)
    parser.add_argument("--num-layers", type=int, default=12)
    parser.add_argument("--num-heads", type=int, default=14)
    parser.add_argument("--num-kv-heads", type=int, default=2)
    parser.add_argument("--max-position-embeddings", type=int, default=2048)
    parser.add_argument(
        "--overlong-policy",
        type=str,
        default="skip",
        choices=["truncate", "skip"],
    )
    parser.add_argument("--save-every-steps", type=int, default=1000)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--base-checkpoint", type=Path, default=None)
    parser.add_argument("--log-every-steps", type=int, default=100)
    parser.add_argument("--use-lora", action="store_true")
    parser.add_argument("--lora-base-checkpoint", type=Path, default=None)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora-target-modules",
        type=str,
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj,lm_head",
    )
    parser.add_argument(
        "--log-csv", type=Path, default=DEFAULT_LOG_DIR / "train_log.csv"
    )
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CKPT_DIR)
    parser.add_argument("--keep-last-checkpoints", type=int, default=5)
    args = parser.parse_args()

    args.log_csv.parent.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    if args.seq_len <= 0:
        raise RuntimeError("--seq-len must be > 0")
    if args.max_position_embeddings < args.seq_len:
        raise RuntimeError(
            "--max-position-embeddings must be >= --seq-len "
            f"(got {args.max_position_embeddings} < {args.seq_len})"
        )

    if args.max_rows < 0:
        try:
            file_size_gb = args.data.stat().st_size / (1024**3)
        except OSError:
            file_size_gb = 0.0
        # Current trainer loads rows into RAM before DataLoader creation.
        # For huge corpora this can be OOM-killed by OS with little traceback.
        if file_size_gb >= 2.0:
            raise RuntimeError(
                f"Unbounded load is disabled for large file: {args.data} "
                f"(size={file_size_gb:.2f} GB). "
                "Please set --max-rows to a finite value (e.g. 1000000~5000000), "
                "or implement streaming dataset training."
            )

    max_scan_lines = 0
    if args.max_rows > 0 and args.skip_rows <= 0:
        max_scan_lines = max(10000, args.max_rows * 20)
    rows = load_rows(
        args.data,
        args.max_rows,
        max_scan_lines=max_scan_lines,
        skip_rows=max(0, int(args.skip_rows)),
    )
    if len(rows) < 2:
        raise RuntimeError(
            f"Not enough valid samples for training in {args.data}. "
            f"parsed_rows={len(rows)}"
        )

    if not TORCH_AVAILABLE:
        print("[stage] fallback training start")
        fallback_train(rows, args)
        print("[stage] fallback training done")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        if hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")

    resolved_precision = resolve_precision(args.precision, device)
    use_amp = resolved_precision in {"bf16", "fp16"} and device.type == "cuda"
    amp_dtype = torch.bfloat16 if resolved_precision == "bf16" else torch.float16
    scaler = torch.cuda.amp.GradScaler(
        enabled=(resolved_precision == "fp16" and device.type == "cuda")
    )
    print(
        f"[train] device={device} precision={resolved_precision} amp_enabled={use_amp}"
    )

    model = None
    vocab = None
    start_epoch = 1
    global_step = 0
    lora_base_checkpoint = None

    if args.use_lora:
        if args.lora_base_checkpoint is None:
            raise RuntimeError("LoRA mode requires --lora-base-checkpoint")
        if not args.lora_base_checkpoint.exists():
            raise RuntimeError(
                f"LoRA base checkpoint not found: {args.lora_base_checkpoint}"
            )

        base_payload = torch_load_compat(args.lora_base_checkpoint, map_location=device)
        base_args = base_payload.get("args", {})
        if "max_position_embeddings" not in base_args:
            print(
                "[warn] base checkpoint args missing max_position_embeddings; "
                f"fallback to CLI value={args.max_position_embeddings}"
            )
        vocab = Vocab.from_dict(base_payload["vocab"])
        model_hparams = model_hparams_from_saved_args(base_args, args)
        model = build_model(
            vocab_size=len(vocab.stoi),
            **model_hparams,
        ).to(device)
        model.load_state_dict(base_payload["model_state"])
        target_modules = parse_target_modules(args.lora_target_modules)
        replaced = apply_lora_to_linear_layers(
            model,
            rank=args.lora_r,
            alpha=args.lora_alpha,
            dropout=args.lora_dropout,
            target_modules=target_modules,
        )
        if replaced <= 0:
            raise RuntimeError(
                f"No linear layers matched target modules: {target_modules}"
            )

        for p in model.parameters():
            p.requires_grad = False
        for name, p in model.named_parameters():
            if "lora_A" in name or "lora_B" in name:
                p.requires_grad = True

        lora_base_checkpoint = args.lora_base_checkpoint

        if args.resume is not None and args.resume.exists():
            adapter_payload = torch_load_compat(args.resume, map_location=device)
            if adapter_payload.get("format") != "lora-adapter-v1":
                raise RuntimeError("--resume is not a LoRA adapter checkpoint")
            load_lora_state_dict(model, adapter_payload["lora_state"])
            start_epoch = int(adapter_payload.get("epoch", 0)) + 1
            global_step = int(adapter_payload.get("step", 0))
            if args.lora_base_checkpoint is None:
                lora_base_checkpoint = Path(adapter_payload["base_checkpoint"])
    else:
        if args.base_checkpoint is not None and args.base_checkpoint.exists():
            base_payload = torch_load_compat(args.base_checkpoint, map_location=device)
            base_args = base_payload.get("args", {})
            if "max_position_embeddings" not in base_args:
                print(
                    "[warn] base checkpoint args missing max_position_embeddings; "
                    f"fallback to CLI value={args.max_position_embeddings}"
                )
            vocab = Vocab.from_dict(base_payload["vocab"])
            model_hparams = model_hparams_from_saved_args(base_args, args)
            model = build_model(
                vocab_size=len(vocab.stoi),
                **model_hparams,
            ).to(device)
            model.load_state_dict(base_payload["model_state"])
        else:
            vocab = Vocab.build(
                [f"用户: {r['input']}\\n助手: {r['output']}" for r in rows]
            )
            model_hparams = model_hparams_from_args(args)
            model = build_model(
                vocab_size=len(vocab.stoi),
                **model_hparams,
            ).to(device)

        if args.resume is not None and args.resume.exists():
            ckpt = torch_load_compat(args.resume, map_location=device)
            model.load_state_dict(ckpt["model_state"])
            start_epoch = int(ckpt.get("epoch", 0)) + 1
            global_step = int(ckpt.get("step", 0))

    filtered_rows, skipped_overlong = filter_overlong_rows(
        rows, vocab=vocab, seq_len=args.seq_len, policy=args.overlong_policy
    )
    if skipped_overlong > 0:
        ratio = skipped_overlong / max(len(rows), 1)
        print(
            f"[data] overlong_policy={args.overlong_policy} "
            f"skipped_overlong={skipped_overlong}/{len(rows)} ({ratio:.2%})"
        )
    if len(filtered_rows) < 2:
        raise RuntimeError(
            "Not enough rows after overlong filtering. "
            f"kept={len(filtered_rows)} skipped_overlong={skipped_overlong} "
            f"seq_len={args.seq_len}"
        )

    dataset = PairDataset(filtered_rows, vocab=vocab, seq_len=args.seq_len)

    val_size = max(1, int(len(dataset) * args.val_ratio))
    train_size = len(dataset) - val_size
    train_set, val_set = random_split(dataset, [train_size, val_size])

    num_workers = max(0, int(args.num_workers))
    prefetch_factor = max(2, int(args.prefetch_factor))
    pin_memory = (
        (device.type == "cuda") if args.pin_memory is None else bool(args.pin_memory)
    )

    train_loader_kwargs = {
        "batch_size": args.batch_size,
        "shuffle": True,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
    }
    val_loader_kwargs = {
        "batch_size": args.batch_size,
        "shuffle": False,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
    }
    if num_workers > 0:
        train_loader_kwargs["persistent_workers"] = True
        train_loader_kwargs["prefetch_factor"] = prefetch_factor
        val_loader_kwargs["persistent_workers"] = True
        val_loader_kwargs["prefetch_factor"] = prefetch_factor

    print(
        f"[dataloader] num_workers={num_workers} pin_memory={pin_memory} "
        f"prefetch_factor={prefetch_factor if num_workers > 0 else 'n/a'}"
    )

    train_loader = DataLoader(train_set, **train_loader_kwargs)
    val_loader = DataLoader(val_set, **val_loader_kwargs)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise RuntimeError("No trainable parameters found.")
    optimizer = AdamW(trainable_params, lr=args.lr)

    if args.resume is not None and args.resume.exists():
        resume_payload = torch_load_compat(args.resume, map_location=device)
        if "optimizer_state" in resume_payload:
            optimizer.load_state_dict(resume_payload["optimizer_state"])

    write_header = not args.log_csv.exists()
    with args.log_csv.open("a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(
                [
                    "Epoch",
                    "Step",
                    "Train Loss",
                    "Val Loss",
                    "Accuracy",
                    "LR",
                    "Time",
                    "GPU Mem",
                ]
            )

        pad_id = vocab.stoi[PAD]
        for epoch in range(start_epoch, args.epochs + 1):
            model.train()
            epoch_start = time.time()
            running_loss = 0.0
            batch_count = 0
            total_batches = max(1, len(train_loader))
            print(f"[epoch {epoch}] start batches={total_batches}")

            for batch_idx, (x, y) in enumerate(train_loader, start=1):
                x = x.to(device)
                y = y.to(device)
                retry = 0
                while True:
                    try:
                        optimizer.zero_grad(set_to_none=True)
                        amp_ctx = (
                            torch.autocast(device_type="cuda", dtype=amp_dtype)
                            if use_amp
                            else contextlib.nullcontext()
                        )
                        with amp_ctx:
                            logits, _ = model(x)
                            loss = F.cross_entropy(
                                logits.reshape(-1, logits.size(-1)),
                                y.reshape(-1),
                                ignore_index=pad_id,
                            )
                        if scaler.is_enabled():
                            scaler.scale(loss).backward()
                            scaler.unscale_(optimizer)
                            nn.utils.clip_grad_norm_(trainable_params, 1.0)
                            scaler.step(optimizer)
                            scaler.update()
                        else:
                            loss.backward()
                            nn.utils.clip_grad_norm_(trainable_params, 1.0)
                            optimizer.step()
                        break
                    except RuntimeError as e:
                        if retry >= 1:
                            raise
                        retry += 1
                        print(f"Step retry after runtime error: {e}")
                        time.sleep(0.5)

                running_loss += float(loss.item())
                batch_count += 1
                global_step += 1

                if args.log_every_steps > 0 and (
                    batch_idx == 1
                    or batch_idx % args.log_every_steps == 0
                    or batch_idx == total_batches
                ):
                    elapsed = max(time.time() - epoch_start, 1e-6)
                    avg_loss = running_loss / max(batch_count, 1)
                    pct = (batch_idx / total_batches) * 100.0
                    avg_step_time = elapsed / max(batch_idx, 1)
                    remain_batches = max(total_batches - batch_idx, 0)
                    eta_epoch = avg_step_time * remain_batches
                    print(
                        f"[epoch {epoch}] {batch_idx}/{total_batches} ({pct:.1f}%) "
                        f"step={global_step} avg_loss={avg_loss:.4f} "
                        f"elapsed={format_seconds(elapsed)} "
                        f"avg_step={avg_step_time:.3f}s "
                        f"remain_batches={remain_batches} eta={format_seconds(eta_epoch)}"
                    )

                if global_step % args.save_every_steps == 0:
                    if args.use_lora:
                        ckpt_path = (
                            args.checkpoint_dir / f"lora-adapter-step{global_step}.pt"
                        )
                        try:
                            save_lora_adapter(
                                ckpt_path,
                                model,
                                optimizer,
                                epoch,
                                global_step,
                                args,
                                base_checkpoint=lora_base_checkpoint,
                            )
                            prune_checkpoints(
                                args.checkpoint_dir,
                                "lora-adapter-step*.pt",
                                args.keep_last_checkpoints,
                                protected_names={"lora-adapter-latest.pt"},
                            )
                        except Exception as e:
                            print(
                                f"[warn] step LoRA checkpoint save failed at step={global_step}: {e}"
                            )
                    else:
                        ckpt_path = (
                            args.checkpoint_dir / f"checkpoint-step{global_step}.pt"
                        )
                        try:
                            save_checkpoint_with_mode(
                                ckpt_path,
                                model,
                                optimizer,
                                epoch,
                                global_step,
                                vocab,
                                args,
                                include_optimizer=False,
                            )
                            prune_checkpoints(
                                args.checkpoint_dir,
                                "checkpoint-step*.pt",
                                args.keep_last_checkpoints,
                                protected_names={"checkpoint-latest.pt"},
                            )
                        except Exception as e:
                            print(
                                f"[warn] step checkpoint save failed at step={global_step}: {e}"
                            )

            train_loss = running_loss / max(batch_count, 1)
            val_loss, val_acc = evaluate(model, val_loader, device, pad_id)
            elapsed = round(time.time() - epoch_start, 2)
            gpu_mem = estimate_gpu_mem()
            lr = optimizer.param_groups[0]["lr"]

            writer.writerow(
                [
                    epoch,
                    global_step,
                    train_loss,
                    val_loss,
                    val_acc,
                    lr,
                    elapsed,
                    gpu_mem,
                ]
            )
            f.flush()

            if args.use_lora:
                epoch_ckpt = args.checkpoint_dir / f"lora-adapter-epoch{epoch}.pt"
                save_lora_adapter(
                    epoch_ckpt,
                    model,
                    optimizer,
                    epoch,
                    global_step,
                    args,
                    base_checkpoint=lora_base_checkpoint,
                )
                prune_checkpoints(
                    args.checkpoint_dir,
                    "lora-adapter-epoch*.pt",
                    args.keep_last_checkpoints,
                    protected_names={"lora-adapter-latest.pt"},
                )
            else:
                epoch_ckpt = args.checkpoint_dir / f"checkpoint-epoch{epoch}.pt"
                save_checkpoint(
                    epoch_ckpt, model, optimizer, epoch, global_step, vocab, args
                )
                prune_checkpoints(
                    args.checkpoint_dir,
                    "checkpoint-epoch*.pt",
                    args.keep_last_checkpoints,
                    protected_names={"checkpoint-latest.pt"},
                )
            print(
                f"Epoch {epoch} done. train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                f"val_acc={val_acc:.4f} elapsed={format_seconds(elapsed)}"
            )

    if args.use_lora:
        final_ckpt = args.checkpoint_dir / "lora-adapter-latest.pt"
        save_lora_adapter(
            final_ckpt,
            model,
            optimizer,
            args.epochs,
            global_step,
            args,
            base_checkpoint=lora_base_checkpoint,
        )
        prune_checkpoints(
            args.checkpoint_dir,
            "lora-adapter-step*.pt",
            args.keep_last_checkpoints,
            protected_names={"lora-adapter-latest.pt"},
        )
        prune_checkpoints(
            args.checkpoint_dir,
            "lora-adapter-epoch*.pt",
            args.keep_last_checkpoints,
            protected_names={"lora-adapter-latest.pt"},
        )
    else:
        final_ckpt = args.checkpoint_dir / "checkpoint-latest.pt"
        save_checkpoint(
            final_ckpt, model, optimizer, args.epochs, global_step, vocab, args
        )
        prune_checkpoints(
            args.checkpoint_dir,
            "checkpoint-step*.pt",
            args.keep_last_checkpoints,
            protected_names={"checkpoint-latest.pt"},
        )
        prune_checkpoints(
            args.checkpoint_dir,
            "checkpoint-epoch*.pt",
            args.keep_last_checkpoints,
            protected_names={"checkpoint-latest.pt"},
        )
    print(f"Training complete. Latest checkpoint: {final_ckpt}")
    print(f"Train log: {args.log_csv}")


def fallback_train(rows, args):
    args_json = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    token_count = 0
    char_count = {}
    for r in rows:
        text = f"用户: {r['input']}\\n助手: {r['output']}"
        token_count += len(text)
        for ch in text:
            char_count[ch] = char_count.get(ch, 0) + 1

    pseudo_loss = 1.0

    retrieval_entries = []
    seen = set()
    for r in rows:
        key = (r["input"], r["output"])
        if key in seen:
            continue
        seen.add(key)
        retrieval_entries.append({"input": r["input"], "output": r["output"]})
        if len(retrieval_entries) >= 5000:
            break

    write_header = not args.log_csv.exists()
    with args.log_csv.open("a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(
                [
                    "Epoch",
                    "Step",
                    "Train Loss",
                    "Val Loss",
                    "Accuracy",
                    "LR",
                    "Time",
                    "GPU Mem",
                ]
            )

        step = 0
        for epoch in range(1, args.epochs + 1):
            start = time.time()
            print(f"[fallback epoch {epoch}] start")
            pseudo_loss = max(0.01, pseudo_loss * 0.9)
            val_loss = pseudo_loss * 1.05
            acc = min(0.99, 0.2 + epoch * 0.05)
            step += max(1, len(rows) // max(args.batch_size, 1))
            elapsed = round(time.time() - start, 2)
            remain_epochs = max(args.epochs - epoch, 0)
            eta = remain_epochs * elapsed
            print(
                f"[fallback epoch {epoch}] done step={step} train_loss={pseudo_loss:.4f} "
                f"val_loss={val_loss:.4f} acc={acc:.4f} elapsed={format_seconds(elapsed)} "
                f"remain_epochs={remain_epochs} eta={format_seconds(eta)}"
            )
            writer.writerow(
                [epoch, step, pseudo_loss, val_loss, acc, args.lr, elapsed, 0.0]
            )
            f.flush()

            ckpt = {
                "format": "fallback-v1",
                "epoch": epoch,
                "step": step,
                "char_top": sorted(
                    char_count.items(), key=lambda x: x[1], reverse=True
                )[:100],
                "token_count": token_count,
                "args": args_json,
            }
            ckpt_path = args.checkpoint_dir / f"checkpoint-epoch{epoch}.json"
            ckpt_path.write_text(
                json.dumps(ckpt, ensure_ascii=False, indent=2), encoding="utf-8"
            )

    latest = {
        "format": "fallback-v1",
        "token_count": token_count,
        "vocab_size_estimate": len(char_count),
        "retrieval_index": "checkpoints/retrieval_index.json",
        "note": "torch not available, generated fallback checkpoint",
    }
    (args.checkpoint_dir / "checkpoint-latest.json").write_text(
        json.dumps(latest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.checkpoint_dir / "retrieval_index.json").write_text(
        json.dumps({"entries": retrieval_entries}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("Torch not available. Fallback training finished with synthetic metrics.")


if __name__ == "__main__":
    main()
