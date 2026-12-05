"""Build data/stage1/edge_geometries.parquet from local Overpass JSON caches."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from busroute.graph.edge_geometry import DEFAULT_GEOMETRY_FILE, build_edge_geometries  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nodes", default=str(ROOT / "data" / "stage1" / "nodes_base.parquet"))
    ap.add_argument("--edges", default=str(ROOT / "data" / "stage1" / "edges_base.parquet"))
    ap.add_argument("--cache-dir", default=str(ROOT / "data" / "cache"))
    ap.add_argument("--out", default=str(DEFAULT_GEOMETRY_FILE))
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


if __name__ == "__main__":
    main()
