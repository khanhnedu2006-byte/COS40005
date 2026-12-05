"""CLI for 100%-GPU vectorized pairwise PPO training.

Trains ``--jobs-per-batch`` independent ``(origin, destination, departure_time)``
specialists simultaneously on GPU, writing resumable JSONL rows with the exact
same schema as ``scripts/ppo_pairwise_train.py``.

Examples:
    python scripts/ppo_pairwise_gpu_train.py --pairs all --jobs-per-batch 64
    python scripts/ppo_pairwise_gpu_train.py --pairs all --limit 64 --jobs-per-batch 64   # đo tốc độ
    python scripts/ppo_pairwise_gpu_train.py --pairs all --sample 100 --seeds 0,1,2          # kiểm tra độ ổn định

Kết quả chính của mỗi job là ``greedy_*`` (policy đã train chạy tất định), không phải
thống kê các episode lúc train.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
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
DEFAULT_OUT = ROOT / "results" / "ppo_pairwise_v2.jsonl"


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
    ap.add_argument("--save-routes", action="store_true", help="Include the greedy node route in JSONL.")
    ap.add_argument("--limit", type=int, default=0, help="Run only the first N pending jobs (0 = all).")
    ap.add_argument(
        "--sample", type=int, default=0,
        help="Pick N random (O, D, time) jobs (fixed RNG) instead of all; same jobs for every seed.",
    )
    ap.add_argument("--seeds", default="0", help="Comma-separated training seeds, e.g. 0,1,2.")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="Output JSONL path (resumable).")
    return ap


def job_key(start: str, end: str, hhmm: str, seed: int = 0) -> str:
    return f"{start}|{end}|{hhmm}|{seed}"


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
            done.add(job_key(row["start"], row["end"], row["time"], int(row.get("seed", 0))))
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
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    done = load_done(out)
    jobs: list[tuple[str, str, str, int]] = []
    skipped_infeasible = 0

    candidates = [(a, b, hhmm) for a, b in select_pairs(graph, args.pairs, args.include_hubs) for hhmm in times]
    if args.sample and args.sample < len(candidates):
        rng = np.random.default_rng(12345)
        pick = sorted(rng.choice(len(candidates), size=args.sample, replace=False).tolist())
        candidates = [candidates[i] for i in pick]

    with out.open("a", encoding="utf-8") as fh:
        for seed in seeds:
            for a, b, hhmm in candidates:
                key = job_key(a, b, hhmm, seed)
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
                                "seed": seed,
                            }
                        )
                        + "\n"
                    )
                    continue
                jobs.append((a, b, hhmm, seed))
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
        # Mỗi lô chỉ chứa job cùng seed (seed là tham số của cả lô).
        chunks = []
        for seed in seeds:
            same = [j for j in jobs if j[3] == seed]
            chunks += [same[i : i + args.jobs_per_batch] for i in range(0, len(same), args.jobs_per_batch)]
        for chunk_full in chunks:
            chunk = [(a, b, hhmm) for a, b, hhmm, _ in chunk_full]
            t_chunk = time.perf_counter()
            rows = train_pairs_gpu(
                gpu_graph,
                chunk,
                episodes=args.episodes,
                episodes_per_update=args.episodes_per_update,
                budget_s=budget_s,
                max_steps=args.max_steps,
                hidden=args.hidden,
                base_seed=chunk_full[0][3],
                init_checkpoint=args.init_checkpoint,
                save_checkpoints_dir=args.save_checkpoints,
                save_times=args.save_times,
                save_routes=args.save_routes,
            )
            chunk_s = time.perf_counter() - t_chunk
            for row in rows:
                fh.write(json.dumps(row) + "\n")
            fh.flush()
            completed += len(rows)
            avg_s = (time.perf_counter() - t0) / completed
            eta_h = avg_s * (len(jobs) - completed) / 3600.0
            g_ok = [r for r in rows if r["greedy_success"]]
            g_score = float(np.mean([r["greedy_score"] for r in g_ok])) if g_ok else 0.0
            g_forced = sum(1 for r in rows if r["greedy_forced_steps"] > 0)
            print(
                f"[{completed}/{len(jobs)}] seed={chunk_full[0][3]} batch={len(rows)} "
                f"greedy_ok={len(g_ok)}/{len(rows)} greedy_score={g_score:.1f} forced={g_forced} "
                f"batch_s={chunk_s:.1f}s ({chunk_s / len(rows):.2f}s/job, avg {avg_s:.2f}s/job, ETA {eta_h:.1f}h)",
                flush=True,
            )


if __name__ == "__main__":
    main()
