"""Build data/stage1/edge_geometries.parquet from local Overpass JSON caches."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from busroute.graph.edge_geometry import (  # noqa: E402
    DEFAULT_GEOMETRY_FILE,
    FINAL_GEOMETRY_FILE,
    build_edge_geometries,
    build_final_edge_geometries,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nodes", default=str(ROOT / "data" / "stage1" / "nodes_base.parquet"))
    ap.add_argument("--edges", default=str(ROOT / "data" / "stage1" / "edges_base.parquet"))
    ap.add_argument("--cache-dir", default=str(ROOT / "data" / "cache"))
    ap.add_argument("--out", default=str(DEFAULT_GEOMETRY_FILE))
    ap.add_argument("--final-dir", default=str(ROOT / "data" / "final"))
    ap.add_argument("--final-out", default=str(FINAL_GEOMETRY_FILE))
    args = ap.parse_args()

    t0 = time.perf_counter()
    stats = build_edge_geometries(args.nodes, args.edges, args.cache_dir, args.out)
    elapsed = time.perf_counter() - t0
    size_mb = Path(args.out).stat().st_size / 1e6
    print(
        f"Built {args.out} ({size_mb:.2f} MB) in {elapsed:.1f}s: "
        f"{stats['curved_edges']:,} curved edges / {stats['matched_edges']:,} matched "
        f"(out of {stats['base_edges']:,} base edges; {stats['osm_nodes']:,} OSM nodes, {stats['osm_ways']:,} ways)"
    )

    final_dir = Path(args.final_dir)
    if (final_dir / "road_nodes.csv").is_file() and (final_dir / "road_edges.csv").is_file():
        t1 = time.perf_counter()
        fstats = build_final_edge_geometries(
            final_dir / "road_nodes.csv",
            final_dir / "road_edges.csv",
            args.nodes,
            args.edges,
            args.out,
            args.final_out,
        )
        f_elapsed = time.perf_counter() - t1
        f_mb = Path(args.final_out).stat().st_size / 1e6
        print(
            f"Built {args.final_out} ({f_mb:.2f} MB) in {f_elapsed:.1f}s: "
            f"{fstats['curved_edges']:,} curved edges / {fstats['matched_edges']:,} matched "
            f"(out of {fstats['final_edges']:,} final edges)"
        )


if __name__ == "__main__":
    main()
