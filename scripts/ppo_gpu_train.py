"""Train MỘT model PPO chung trên GPU -> checkpoints/ppo_training.safetensors.

Ví dụ:
    python scripts/ppo_gpu_train.py --epochs 1024 --envs 512 --device cuda
    python scripts/ppo_gpu_train.py --epochs 2048 --envs 512 --device cuda --resume   # train tiếp

Mỗi epoch: chạy song song ``--envs`` chuyến (cặp POI, khung giờ, phút trong khung, ngân sách
ngẫu nhiên) rồi cập nhật PPO một lần. Cứ ``--eval-every`` epoch chạy greedy trên 10% cặp giữ
riêng; model có điểm kiểm tra cao nhất được lưu ra ``--out``. Log từng epoch: ``--log``.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from busroute.routing.ppo_env import GraphData  # noqa: E402
from busroute.routing.ppo_gpu_train import (  # noqa: E402
    TRAINING_CHECKPOINT,
    TRAINING_LAST_CHECKPOINT,
    TRAINING_LOG,
    train_general_gpu,
)
from busroute.routing.ppo_pairwise_gpu import GPUGraphData  # noqa: E402
from busroute.routing.ppo_train import resolve_device  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train one general PPO model on GPU.")
    ap.add_argument("--epochs", type=int, default=1024)
    ap.add_argument("--envs", type=int, default=512, help="Số chuyến chạy song song mỗi epoch.")
    ap.add_argument("--max-steps", type=int, default=1024, help="Số bước tối đa mỗi chuyến.")
    ap.add_argument("--budget-min", type=float, nargs=2, default=(30.0, 240.0), metavar=("LO", "HI"))
    ap.add_argument("--curriculum-epochs", type=int, default=200, help="Số epoch đầu chỉ dùng ngân sách 30-90 phút.")
    ap.add_argument("--update-passes", type=int, default=6)
    ap.add_argument("--minibatch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.998)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=32)
    ap.add_argument("--patience", type=int, default=10, help="Dừng sớm sau N lần đánh giá không cải thiện (0 = tắt).")
    ap.add_argument("--device", default="auto", help="auto|cuda|cpu")
    ap.add_argument("--out", default=str(TRAINING_CHECKPOINT))
    ap.add_argument("--last", default=str(TRAINING_LAST_CHECKPOINT), help="Checkpoint mới nhất (để --resume).")
    ap.add_argument("--log", default=str(TRAINING_LOG))
    ap.add_argument("--resume", action="store_true", help="Train tiếp từ --last.")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    dev = resolve_device(args.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    t0 = time.perf_counter()
    graph = GraphData.load()
    gpu_graph = GPUGraphData(graph, dev)
    print(f"graph: {graph.n} nodes, {len(graph.dst)} edges, load {time.perf_counter() - t0:.1f}s", flush=True)
    res = train_general_gpu(
        gpu_graph,
        epochs=args.epochs,
        envs=args.envs,
        max_steps=args.max_steps,
        budget_min=tuple(args.budget_min),
        curriculum_epochs=args.curriculum_epochs,
        update_passes=args.update_passes,
        minibatch=args.minibatch,
        learning_rate=args.lr,
        gamma=args.gamma,
        hidden=args.hidden,
        seed=args.seed,
        eval_every=args.eval_every,
        patience_evals=args.patience,
        checkpoint=Path(args.out),
        last_checkpoint=Path(args.last),
        log_path=Path(args.log),
        resume=args.resume,
        log=lambda m: print(m, flush=True),
    )
    print(
        f"done: best val score {res['best_val_score']:.2f} -> {res['checkpoint']} "
        f"({res['total_steps']:,} steps, {(time.perf_counter() - t0) / 3600:.2f} h)",
        flush=True,
    )


if __name__ == "__main__":
    main()
