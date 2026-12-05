"""CLI for 100%-GPU vectorized pairwise PPO training.

Trains ``--jobs-per-batch`` independent ``(origin, destination, departure_time)``
specialists simultaneously on GPU, writing resumable JSONL rows with the exact
same schema as ``scripts/ppo_pairwise_train.py``.

Examples:
    python scripts/ppo_pairwise_gpu_train.py --pairs all --jobs-per-batch 32 --out results/ppo_pairwise.jsonl
    python scripts/ppo_pairwise_gpu_train.py --pairs all --limit 32 --jobs-per-batch 32 --out results/ppo_pairwise.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from busroute.routing.ppo_env import GraphData  # noqa: E402
from busroute.routing.ppo_pairwise_gpu import GPUGraphData, train_pairs_gpu  # noqa: E402
from busroute.routing.ppo_train import (  # noqa: E402
    PAIR_BUDGET_S,
    PAIR_EPISODES,
    PAIR_MAX_STEPS,
    pair_direct_minutes,
    pair_feasible,
    resolve_device,
)
from busroute.utils.timeslots import slot_of, to_minutes  # noqa: E402

DEFAULT_TIMES = "08:00,11:15,14:30,17:45,20:30"
DEFAULT_OUT = ROOT / "results" / "ppo_pairwise.jsonl"


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="100%-GPU vectorized pairwise PPO training over (O, D, departure_time)."
    )
    ap.add_argument("--pairs", default="all", help="'all' or comma list 'P001:P010,P003:P004'.")
    ap.add_argument("--times", default=DEFAULT_TIMES, help="Comma-separated HH:MM start times.")
    ap.add_argument("--episodes", type=int, default=PAIR_EPISODES, help="Episodes per (O, D, time) job.")
    ap.add_argument("--episodes-per-update", type=int, default=16, help="Episodes per PPO update.")
    ap.add_argument("--budget-min", type=float, default=PAIR_BUDGET_S / 60, help="Budget in minutes.")
    ap.add_argument("--max-steps", type=int, default=PAIR_MAX_STEPS, help="Max steps per episode.")
    ap.add_argument(
        "--jobs-per-batch",
        type=int,
        default=32,
        help="How many independent (O, D, time) jobs to train simultaneously on GPU (default: 32).",
    )
    ap.add_argument("--device", default="auto", help="auto|cuda|cpu.")
    ap.add_argument("--hidden", type=int, default=128, help="Hidden dimension (default: 128).")
    ap.add_argument("--include-hubs", action="store_true", help="Include hubs when --pairs all.")
    ap.add_argument("--init-checkpoint", default=None, help="Warm-start all jobs from a .safetensors checkpoint.")
    ap.add_argument("--save-checkpoints", default=None, help="Directory to export per-job .safetensors checkpoints.")
    ap.add_argument("--save-times", action="store_true", help="Include all episode travel_times_min in JSONL.")
    ap.add_argument("--limit", type=int, default=0, help="Run only the first N pending jobs (0 = all).")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="Output JSONL path (resumable).")
    return ap


def job_key(start: str, end: str, hhmm: str) -> str:
    return f"{start}|{end}|{hhmm}"


def select_pairs(graph: GraphData, spec: str, include_hubs: bool) -> list[tuple[str, str]]:
    if spec != "all":
        pairs = []
        for item in spec.split(","):
            a, b = item.strip().split(":")
            for pid in (a, b):
                if pid not in graph.point_by_id:
                    raise SystemExit(f"Unknown point ID '{pid}' in graph")
            pairs.append((a, b))
        return pairs
    ids = list(graph.poi_by_id) + (
        [k for k in graph.point_by_id if k not in graph.poi_by_id] if include_hubs else []
    )
    return [(a, b) for a in ids for b in ids if a != b]


def load_done(path: Path) -> set[str]:
    done: set[str] = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            done.add(job_key(row["start"], row["end"], row["time"]))
    return done


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.max_steps < 1 or args.jobs_per_batch < 1:
        raise SystemExit("--max-steps and --jobs-per-batch must be positive")
    dev = resolve_device(args.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    t_load = time.perf_counter()
    graph = GraphData.load()
    gpu_graph = GPUGraphData(graph, dev)
    load_s = time.perf_counter() - t_load

    budget_s = args.budget_min * 60.0
    times = [t.strip() for t in args.times.split(",") if t.strip()]
    done = load_done(out)
    jobs: list[tuple[str, str, str]] = []
    skipped_infeasible = 0

    with out.open("a", encoding="utf-8") as fh:
        for a, b in select_pairs(graph, args.pairs, args.include_hubs):
            for hhmm in times:
                key = job_key(a, b, hhmm)
                if key in done:
                    continue
                minute = to_minutes(hhmm)
                if not pair_feasible(graph, a, b, minute, budget_s):
                    skipped_infeasible += 1
                    fh.write(
                        json.dumps(
                            {
                                "status": "infeasible",
                                "start": a,
                                "end": b,
                                "time": hhmm,
                                "slot": slot_of(minute),
                                "direct_min": pair_direct_minutes(graph, a, b, minute),
                            }
                        )
                        + "\n"
                    )
                    continue
                jobs.append((a, b, hhmm))
        fh.flush()
        if args.limit:
            jobs = jobs[: args.limit]
        print(
            f"{len(jobs)} jobs to run ({skipped_infeasible} infeasible recorded, {len(done)} already done); "
            f"device={dev}, jobs_per_batch={args.jobs_per_batch}, graph_load={load_s:.1f}s",
            flush=True,
        )
        if not jobs:
            return

        t0 = time.perf_counter()
        completed = 0
        for start_idx in range(0, len(jobs), args.jobs_per_batch):
            chunk = jobs[start_idx : start_idx + args.jobs_per_batch]
            t_chunk = time.perf_counter()
            rows = train_pairs_gpu(
                gpu_graph,
                chunk,
                episodes=args.episodes,
                episodes_per_update=args.episodes_per_update,
                budget_s=budget_s,
                max_steps=args.max_steps,
                hidden=args.hidden,
                base_seed=args.seed,
                init_checkpoint=args.init_checkpoint,
                save_checkpoints_dir=args.save_checkpoints,
                save_times=args.save_times,
            )
            chunk_s = time.perf_counter() - t_chunk
            for row in rows:
                fh.write(json.dumps(row) + "\n")
            fh.flush()
            completed += len(rows)
            avg_s = (time.perf_counter() - t0) / completed
            eta_h = avg_s * (len(jobs) - completed) / 3600.0
            ok_cnt = sum(1 for r in rows if r["status"] == "ok")
            mean_min = [r["mean_min"] for r in rows if r["mean_min"] is not None]
            sample = rows[-1]
            print(
                f"[{completed}/{len(jobs)}] batch={len(rows)} ok={ok_cnt}/{len(rows)} "
                f"last={sample['start']}->{sample['end']}@{sample['time']} "
                f"min={sample['min_min']:.1f} max={sample['max_min']:.1f} "
                f"batch_s={chunk_s:.1f}s ({chunk_s / len(rows):.2f}s/job, avg {avg_s:.2f}s/job, ETA {eta_h:.1f}h)"
                if sample["min_min"] is not None
                else f"[{completed}/{len(jobs)}] batch={len(rows)} ok={ok_cnt}/{len(rows)} "
                f"batch_s={chunk_s:.1f}s ({chunk_s / len(rows):.2f}s/job, avg {avg_s:.2f}s/job, ETA {eta_h:.1f}h)",
                flush=True,
            )


if __name__ == "__main__":
    main()
