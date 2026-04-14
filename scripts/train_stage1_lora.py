import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import train_core as shared


def resolve_path(path_like: str) -> Path:
    p = Path(path_like)
    return p if p.is_absolute() else (ROOT / p)


def build_forward_args(
    args,
    base_checkpoint: Path,
    data_path: Path,
    checkpoint_dir: Path,
    log_csv: Path,
):
    return [
        "--use-lora",
        "--lora-base-checkpoint",
        str(base_checkpoint),
        "--data",
        str(data_path),
        "--max-rows",
        str(args.max_rows),
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--seq-len",
        str(args.seq_len),
        "--num-workers",
        str(args.num_workers),
        "--prefetch-factor",
        str(args.prefetch_factor),
        "--precision",
        str(args.precision),
        "--overlong-policy",
        str(args.overlong_policy),
        "--save-every-steps",
        str(args.save_every_steps),
        "--log-every-steps",
        str(args.log_every_steps),
        "--hidden-size",
        str(args.hidden_size),
        "--num-layers",
        str(args.num_layers),
        "--num-heads",
        str(args.num_heads),
        "--num-kv-heads",
        str(args.num_kv_heads),
        "--max-position-embeddings",
        str(args.max_position_embeddings),
        "--checkpoint-dir",
        str(checkpoint_dir),
        "--log-csv",
        str(log_csv),
    ]


def run_train_in_process(forward_args):
    try:
        from train_legacy import build_model_legacy_strict
    except Exception as e:
        raise RuntimeError(
            "Failed to import legacy model builder for stage1 checkpoint compatibility."
        ) from e

    old_argv = sys.argv[:]
    try:
        # Keep strict legacy model mapping, but avoid subprocess hopping.
        shared.build_model = build_model_legacy_strict
        sys.argv = ["train_core.py", *forward_args]
        shared.main()
    finally:
        sys.argv = old_argv


def main():
    parser = argparse.ArgumentParser(
        description="Train LoRA directly on top of stage1 base checkpoint."
    )
    parser.add_argument(
        "--base-checkpoint",
        type=str,
        default="checkpoints/stage1_pretrain/checkpoint-latest.pt",
    )
    parser.add_argument(
        "--data",
        type=str,
        default="dataset/processed/lora_stage1_action.jsonl",
    )
    parser.add_argument("--max-rows", type=int, default=4000)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument(
        "--precision",
        type=str,
        default="auto",
        choices=["auto", "fp32", "bf16", "fp16"],
    )
    parser.add_argument(
        "--overlong-policy",
        type=str,
        default="skip",
        choices=["skip", "truncate"],
    )
    parser.add_argument("--save-every-steps", type=int, default=500)
    parser.add_argument("--log-every-steps", type=int, default=50)
    parser.add_argument("--hidden-size", type=int, default=896)
    parser.add_argument("--num-layers", type=int, default=12)
    parser.add_argument("--num-heads", type=int, default=14)
    parser.add_argument("--num-kv-heads", type=int, default=2)
    parser.add_argument("--max-position-embeddings", type=int, default=512)
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="checkpoints/stage1_lora_action",
    )
    parser.add_argument(
        "--log-csv",
        type=str,
        default="logs/train_stage1_lora_action.csv",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    base_checkpoint = resolve_path(args.base_checkpoint)
    data_path = resolve_path(args.data)
    checkpoint_dir = resolve_path(args.checkpoint_dir)
    log_csv = resolve_path(args.log_csv)

    if not base_checkpoint.exists():
        raise RuntimeError(f"base checkpoint not found: {base_checkpoint}")
    if not data_path.exists():
        raise RuntimeError(f"dataset not found: {data_path}")

    forward_args = build_forward_args(
        args=args,
        base_checkpoint=base_checkpoint,
        data_path=data_path,
        checkpoint_dir=checkpoint_dir,
        log_csv=log_csv,
    )

    if args.dry_run:
        print("[dry-run] train_core.py " + " ".join(forward_args))
        return

    run_train_in_process(forward_args)
    print("Stage1 direct LoRA training complete.")
    print(f"Adapter: {checkpoint_dir / 'lora-adapter-latest.pt'}")
    print(f"Log: {log_csv}")


if __name__ == "__main__":
    main()
