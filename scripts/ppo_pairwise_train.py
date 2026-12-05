"""CLI huấn luyện PPO THEO TỪNG CẶP (O, D, giờ xuất phát) - phương pháp của giảng viên.

Với mỗi cặp có thứ tự (O, D) và mỗi giờ xuất phát: cố định O, D, giờ, ngân sách 2 giờ; mỗi
episode khởi động lại từ O; kết thúc khi tới D hoặc hết số step tối đa (256-512). Chạy 1024
episode, thu thời gian di chuyển của các episode tới D và ghi min/max ra JSONL (có thể chạy lại
để tiếp tục: các khóa đã xong sẽ bị bỏ qua).

Ví dụ:
    python scripts/ppo_pairwise_train.py --pairs P001:P010 --times 08:00 --workers 1
    python scripts/ppo_pairwise_train.py --pairs all --workers 11
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from busroute.routing.ppo_env import GraphData  # noqa: E402
from busroute.routing.ppo_train import (  # noqa: E402
    PAIR_BUDGET_S,
    PAIR_EPISODES,
    PAIR_MAX_STEPS,
    pair_direct_minutes,
    pair_feasible,
    pair_seed,
    resolve_device,
    train_pair,
)
from busroute.utils.timeslots import slot_of, to_minutes  # noqa: E402

DEFAULT_TIMES = "08:00,11:15,14:30,17:45,20:30"  # giờ đại diện 5 khung (SLOT_DEPART)
DEFAULT_OUT = ROOT / "results" / "ppo_pairwise_v2.jsonl"

_GRAPH: GraphData | None = None  # nạp trước khi fork để các worker dùng chung (copy-on-write)
_CFG: dict[str, Any] = {}


def build_parser() -> argparse.ArgumentParser:
    """Tạo bộ phân tích tham số dòng lệnh."""
    ap = argparse.ArgumentParser(description="Huấn luyện PPO theo từng cặp (O, D, giờ xuất phát).")
    ap.add_argument("--pairs", default="all", help="'all' hoặc danh sách 'P001:P010,P003:P004'.")
    ap.add_argument("--times", default=DEFAULT_TIMES, help="Giờ xuất phát HH:MM, cách nhau bởi dấu phẩy.")
    ap.add_argument("--episodes", type=int, default=PAIR_EPISODES, help="Số episode mỗi (cặp, giờ).")
    ap.add_argument("--episodes-per-update", type=int, default=16, help="Số episode mỗi lượt học PPO.")
    ap.add_argument("--budget-min", type=float, default=PAIR_BUDGET_S / 60, help="Ngân sách (phút).")
    ap.add_argument("--max-steps", type=int, default=PAIR_MAX_STEPS, help="Số step tối đa (256-512).")
    ap.add_argument("--workers", type=int, default=1, help="Số tiến trình CPU song song.")
    ap.add_argument("--device", default="auto", help="auto|cpu|cuda cho pha cập nhật (fork + workers>1 => cpu).")
    ap.add_argument("--include-hubs", action="store_true", help="Tính cả hub khi tạo danh sách cặp.")
    ap.add_argument("--init-checkpoint", default=None, help="Khởi động ấm từ checkpoint .safetensors.")
    ap.add_argument("--save-checkpoints", default=None, help="Thư mục lưu checkpoint từng cặp (mặc định: không lưu).")
    ap.add_argument("--save-times", action="store_true", help="Lưu cả danh sách thời gian mọi episode vào JSONL.")
    ap.add_argument("--limit", type=int, default=0, help="Chỉ chạy N job đầu tiên (0 = tất cả).")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="Tệp JSONL kết quả.")
    return ap


def job_key(start: str, end: str, hhmm: str) -> str:
    """Khóa duy nhất của một job, dùng cho chế độ chạy tiếp."""
    return f"{start}|{end}|{hhmm}"


def select_pairs(graph: GraphData, spec: str, include_hubs: bool) -> list[tuple[str, str]]:
    """Danh sách cặp có thứ tự: toàn bộ POI (tùy chọn thêm hub) hoặc cặp chỉ định."""
    if spec != "all":
        pairs = []
        for item in spec.split(","):
            a, b = item.strip().split(":")
            for pid in (a, b):
                if pid not in graph.point_by_id:
                    raise SystemExit(f"Không có điểm '{pid}' trong đồ thị")
            pairs.append((a, b))
        return pairs
    ids = list(graph.poi_by_id) + (
        [k for k in graph.point_by_id if k not in graph.poi_by_id] if include_hubs else []
    )
    return [(a, b) for a in ids for b in ids if a != b]


def load_done(path: Path) -> set[str]:
    """Đọc các khóa job đã hoàn tất từ JSONL (bỏ qua dòng hỏng do bị ngắt giữa chừng)."""
    done: set[str] = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            done.add(job_key(row["start"], row["end"], row["time"]))
    return done


def _run_job(job: tuple[str, str, str]) -> dict[str, Any]:
    """Chạy một (cặp, giờ) trong worker; trả về dòng kết quả (không có danh sách thời gian nếu tắt)."""
    start, end, hhmm = job
    assert _GRAPH is not None
    minute = to_minutes(hhmm)
    cfg = _CFG
    ckpt = None
    if cfg["save_checkpoints"]:
        ckpt = Path(cfg["save_checkpoints"]) / f"{start}_{end}_{hhmm.replace(':', '')}.safetensors"
    res = train_pair(
        _GRAPH,
        start,
        end,
        minute,
        episodes=cfg["episodes"],
        episodes_per_update=cfg["episodes_per_update"],
        budget_s=cfg["budget_s"],
        max_steps=cfg["max_steps"],
        seed=pair_seed(cfg["seed"], start, end, minute),
        init_checkpoint=cfg["init_checkpoint"],
        checkpoint=ckpt,
        device=cfg["device"],
    )
    res["time"] = hhmm
    res["seed"] = int(cfg["seed"])
    if not cfg["save_times"]:
        res.pop("travel_times_min", None)
    return res


def _init_worker(cfg: dict[str, Any] | None = None, load_graph: bool = False) -> None:
    global _GRAPH
    import torch

    torch.set_num_threads(1)
    if cfg is not None:
        _CFG.update(cfg)
    if load_graph and _GRAPH is None:
        _GRAPH = GraphData.load()


def main(argv: list[str] | None = None) -> None:
    """Điểm vào CLI: lập danh sách job, bỏ qua job đã xong, chạy song song và ghi JSONL."""
    global _GRAPH
    args = build_parser().parse_args(argv)
    # Suy luận batch 1 từng step: 1 luồng nhanh hơn ~7x so với mặc định (đo: 19s vs 137s / 32 episode).
    _init_worker()
    if not 1 <= args.max_steps:
        raise SystemExit("--max-steps phải dương")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    _GRAPH = GraphData.load()
    start_method = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
    use_cpu_only = args.workers > 1 and start_method == "fork"
    device = resolve_device("cpu" if use_cpu_only else args.device)
    _CFG.update(
        episodes=args.episodes,
        episodes_per_update=args.episodes_per_update,
        budget_s=args.budget_min * 60.0,
        max_steps=args.max_steps,
        seed=args.seed,
        init_checkpoint=args.init_checkpoint,
        save_checkpoints=args.save_checkpoints,
        save_times=args.save_times,
        device=str(device),
    )
    times = [t.strip() for t in args.times.split(",") if t.strip()]
    done = load_done(out)
    jobs: list[tuple[str, str, str]] = []
    skipped_infeasible = 0
    with out.open("a", encoding="utf-8") as fh:
        for a, b in select_pairs(_GRAPH, args.pairs, args.include_hubs):
            for hhmm in times:
                key = job_key(a, b, hhmm)
                if key in done:
                    continue
                minute = to_minutes(hhmm)
                if not pair_feasible(_GRAPH, a, b, minute, _CFG["budget_s"]):
                    skipped_infeasible += 1
                    fh.write(
                        json.dumps(
                            {
                                "status": "infeasible",
                                "start": a,
                                "end": b,
                                "time": hhmm,
                                "slot": slot_of(minute),
                                "direct_min": pair_direct_minutes(_GRAPH, a, b, minute),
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
            f"device={device}, workers={args.workers}",
            flush=True,
        )
        t0 = time.perf_counter()

        def report(i: int, row: dict[str, Any]) -> None:
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            rate = (time.perf_counter() - t0) / i
            print(
                f"[{i}/{len(jobs)}] {row['start']}->{row['end']} @{row['time']} {row['status']} "
                f"min={row['min_min']} max={row['max_min']} ok={row['n_success']}/{row['n_episodes']} "
                f"({row['elapsed_s']:.1f}s, avg {rate:.1f}s/job)",
                flush=True,
            )

        if args.workers <= 1:
            for i, job in enumerate(jobs, 1):
                report(i, _run_job(job))
        else:
            ctx = mp.get_context(start_method)
            if start_method == "spawn":
                _GRAPH = None  # mỗi worker tự nạp trên Windows, giải phóng bản sao ở tiến trình cha
                initargs: tuple[Any, ...] = (dict(_CFG), True)
            else:
                initargs = ()
            with ctx.Pool(args.workers, initializer=_init_worker, initargs=initargs) as pool:
                for i, row in enumerate(pool.imap_unordered(_run_job, jobs), 1):
                    report(i, row)


if __name__ == "__main__":
    main()
