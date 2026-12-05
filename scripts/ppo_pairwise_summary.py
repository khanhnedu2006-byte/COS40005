"""Tổng hợp kết quả pairwise PPO (JSONL của ppo_pairwise_gpu_train.py) theo chỉ số chuẩn.

Chỉ số chính là kết quả GREEDY của policy đã train (không phải các episode lúc train):
  * tỉ lệ tới B đúng hạn không cần ép (greedy_success và greedy_forced_steps == 0),
  * điểm POI greedy, so với episode tốt nhất lúc train (best_score),
  * độ ổn định giữa các seed: độ lệch chuẩn điểm greedy của cùng một (O, D, giờ).

Ví dụ:
    python scripts/ppo_pairwise_summary.py results/ppo_pairwise_v2.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load_rows(path: Path) -> pd.DataFrame:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    df = pd.DataFrame(rows)
    if "seed" not in df.columns:
        df["seed"] = 0
    df["seed"] = df["seed"].fillna(0).astype(int)
    return df


def summarize(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    trained = df[df.status != "infeasible"].copy()
    if "greedy_score" not in trained.columns:
        raise SystemExit("File không có cột greedy_* (kết quả của phiên bản cũ).")
    trained["clean_success"] = trained.greedy_success & (trained.greedy_forced_steps == 0)
    per_seed = trained.groupby("seed").agg(
        jobs=("start", "size"),
        greedy_success=("greedy_success", "mean"),
        clean_success=("clean_success", "mean"),
        greedy_score=("greedy_score", "mean"),
        greedy_n_pois=("greedy_n_pois", "mean"),
        best_score=("best_score", "mean"),
        greedy_min=("greedy_min", "mean"),
    )
    across = None
    if trained.seed.nunique() > 1:
        g = trained.groupby(["start", "end", "time"]).greedy_score
        across = pd.DataFrame(
            {
                "seeds": g.size(),
                "mean": g.mean(),
                "std": g.std(ddof=1),
            }
        )
        across = across[across.seeds > 1]
    return per_seed, across


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("jsonl", nargs="?", default=str(ROOT / "results" / "ppo_pairwise_v2.jsonl"))
    ap.add_argument("--csv", default=None, help="Ghi bảng theo seed ra CSV.")
    args = ap.parse_args(argv)

    df = load_rows(Path(args.jsonl))
    n_inf = int((df.status == "infeasible").sum())
    per_seed, across = summarize(df)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    print(f"{len(df)} dòng, {n_inf} cặp không khả thi trong ngân sách.\n")
    print("Theo seed (trung bình trên các job):")
    print(per_seed.to_string())
    if across is not None and len(across):
        cv = (across["std"] / across["mean"].replace(0, np.nan)).mean()
        print(
            f"\nĐộ ổn định giữa seed ({len(across)} job): std điểm greedy trung bình "
            f"{across['std'].mean():.2f}, hệ số biến thiên {cv:.1%}"
        )
    if args.csv:
        per_seed.to_csv(args.csv)


if __name__ == "__main__":
    main()
