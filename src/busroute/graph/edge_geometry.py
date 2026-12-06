"""Reconstruct curved OSM edge polylines from local Overpass JSON caches.

Stores intermediate ``(lon, lat)`` shape points per directed base edge
``(from_idx, to_idx)`` in a compact sidecar Parquet file
(``data/stage1/edge_geometries.parquet``) without altering base/reduced graph
topology or trained PPO checkpoints.
"""

from __future__ import annotations

import heapq
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_GEOMETRY_FILE = _REPO_ROOT / "data" / "stage1" / "edge_geometries.parquet"
FINAL_GEOMETRY_FILE = _REPO_ROOT / "data" / "final" / "edge_geometries.parquet"
_GEOM_CACHE: dict[str, tuple[int, int, dict[tuple[int, int], bytes]]] = {}


def _seg_len_m(a: tuple[float, float], b: tuple[float, float]) -> float:
    # Fast equirectangular distance in metres (accurate at Da Nang latitude ~16 deg).
    dx = (b[0] - a[0]) * 106800.0
    dy = (b[1] - a[1]) * 111320.0
    return math.hypot(dx, dy)


def _polyline_len_m(coords: list[tuple[float, float]]) -> float:
    total = 0.0
    for i in range(len(coords) - 1):
        total += _seg_len_m(coords[i], coords[i + 1])
    return total


def _extract_single_way_mid(
    way_nodes: list[int],
    u_osm: int,
    v_osm: int,
    osm_coords: dict[int, tuple[float, float]],
    target_len_m: float,
) -> list[tuple[float, float]] | None:
    u_pos = [i for i, nid in enumerate(way_nodes) if nid == u_osm]
    v_pos = [i for i, nid in enumerate(way_nodes) if nid == v_osm]
    if not u_pos or not v_pos:
        return None

    best_mid: list[tuple[float, float]] | None = None
    best_err = float("inf")
    for i in u_pos:
        for j in v_pos:
            if i == j:
                continue
            seq = way_nodes[i : j + 1] if i < j else way_nodes[j : i + 1][::-1]
            if any(nid not in osm_coords for nid in seq):
                continue
            pts = [osm_coords[nid] for nid in seq]
            err = abs(_polyline_len_m(pts) - target_len_m)
            if err < best_err:
                best_err = err
                best_mid = pts[1:-1]
    return best_mid


def _extract_multi_way_mid(
    way_ids: list[int],
    osm_ways: dict[int, list[int]],
    u_osm: int,
    v_osm: int,
    osm_coords: dict[int, tuple[float, float]],
) -> list[tuple[float, float]] | None:
    adj: dict[int, list[tuple[int, float]]] = {}
    for wid in way_ids:
        wnodes = osm_ways.get(wid)
        if not wnodes:
            continue
        for k in range(len(wnodes) - 1):
            a, b = wnodes[k], wnodes[k + 1]
            ca, cb = osm_coords.get(a), osm_coords.get(b)
            if ca is None or cb is None:
                continue
            d = _seg_len_m(ca, cb)
            adj.setdefault(a, []).append((b, d))
            adj.setdefault(b, []).append((a, d))
    if u_osm not in adj or v_osm not in adj:
        return None

    # Tiny Dijkstra over just the nodes belonging to this edge's ways.
    dist: dict[int, float] = {u_osm: 0.0}
    prev: dict[int, int] = {}
    pq: list[tuple[float, int]] = [(0.0, u_osm)]
    while pq:
        d, cur = heapq.heappop(pq)
        if cur == v_osm:
            break
        if d > dist.get(cur, float("inf")):
            continue
        for nxt, w in adj.get(cur, ()):
            nd = d + w
            if nd < dist.get(nxt, float("inf")):
                dist[nxt] = nd
                prev[nxt] = cur
                heapq.heappush(pq, (nd, nxt))
    if v_osm not in prev:
        return None

    path = [v_osm]
    cur = v_osm
    while cur != u_osm:
        cur = prev[cur]
        path.append(cur)
    path.reverse()
    return [osm_coords[nid] for nid in path[1:-1]]


def build_edge_geometries(
    nodes_path: str | Path,
    edges_path: str | Path,
    cache_dir: str | Path,
    out_path: str | Path = DEFAULT_GEOMETRY_FILE,
) -> dict[str, int]:
    """Extract intermediate OSM curve points from ``cache_dir/*.json`` for base edges."""
    osm_coords: dict[int, tuple[float, float]] = {}
    osm_ways: dict[int, list[int]] = {}

    for json_path in sorted(Path(cache_dir).glob("*.json")):
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for el in payload.get("elements", ()):
            etype = el.get("type")
            if etype == "node":
                nid = el.get("id")
                lon, lat = el.get("lon"), el.get("lat")
                if nid is not None and lon is not None and lat is not None:
                    osm_coords[int(nid)] = (float(lon), float(lat))
            elif etype == "way":
                wid = el.get("id")
                wnodes = el.get("nodes")
                if wid is not None and wnodes:
                    osm_ways[int(wid)] = [int(n) for n in wnodes]

    nodes_df = pd.read_parquet(nodes_path, columns=["node_idx", "osm_node_id"])
    edges_df = pd.read_parquet(
        edges_path, columns=["from_idx", "to_idx", "osm_way_ids", "length_m"]
    )
    node_to_osm = dict(
        zip(
            nodes_df["node_idx"].to_numpy(np.int64),
            nodes_df["osm_node_id"].to_numpy(np.int64),
        )
    )

    from_out: list[int] = []
    to_out: list[int] = []
    blobs: list[bytes] = []
    seen_pairs: set[tuple[int, int]] = set()
    matched = 0
    curved = 0

    for from_i, to_i, ways_raw, length_m in zip(
        edges_df["from_idx"].to_numpy(np.int64),
        edges_df["to_idx"].to_numpy(np.int64),
        edges_df["osm_way_ids"].fillna("").astype(str),
        edges_df["length_m"].to_numpy(np.float64),
    ):
        key = (int(from_i), int(to_i))
        if key in seen_pairs:
            continue
        u_osm = node_to_osm.get(key[0])
        v_osm = node_to_osm.get(key[1])
        if u_osm is None or v_osm is None:
            continue
        way_ids = [int(tok) for tok in ways_raw.split(";") if tok]
        if not way_ids:
            continue

        mid: list[tuple[float, float]] | None = None
        if len(way_ids) == 1:
            wnodes = osm_ways.get(way_ids[0])
            if wnodes is not None:
                mid = _extract_single_way_mid(wnodes, u_osm, v_osm, osm_coords, float(length_m))
        if mid is None:
            mid = _extract_multi_way_mid(way_ids, osm_ways, u_osm, v_osm, osm_coords)
        if mid is None:
            continue

        matched += 1
        seen_pairs.add(key)
        if mid:
            curved += 1
            arr = np.asarray(mid, dtype=np.float32).reshape(-1)
            from_out.append(key[0])
            to_out.append(key[1])
            blobs.append(arr.tobytes())

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "from_idx": np.asarray(from_out, dtype=np.int32),
            "to_idx": np.asarray(to_out, dtype=np.int32),
            "coords_blob": blobs,
        }
    ).to_parquet(out, index=False)

    return {
        "osm_nodes": len(osm_coords),
        "osm_ways": len(osm_ways),
        "base_edges": len(edges_df),
        "matched_edges": matched,
        "curved_edges": curved,
    }


def load_edge_geometries(
    path: str | Path = DEFAULT_GEOMETRY_FILE,
) -> dict[tuple[int, int], bytes]:
    """Load cached packed float32 curve points keyed by ``(from_idx, to_idx)``."""
    p = Path(path)
    if not p.is_file():
        return {}
    stat = p.stat()
    resolved = str(p.resolve())
    cached = _GEOM_CACHE.get(resolved)
    if cached is not None and cached[0] == stat.st_mtime_ns and cached[1] == stat.st_size:
        return cached[2]
    df = pd.read_parquet(p, columns=["from_idx", "to_idx", "coords_blob"])
    mapping = {
        (int(u), int(v)): bytes(b)
        for u, v, b in zip(
            df["from_idx"].to_numpy(np.int64),
            df["to_idx"].to_numpy(np.int64),
            df["coords_blob"].tolist(),
        )
    }
    _GEOM_CACHE[resolved] = (stat.st_mtime_ns, stat.st_size, mapping)
    return mapping


def build_final_edge_geometries(
    final_nodes_path: str | Path,
    final_edges_path: str | Path,
    base_nodes_path: str | Path,
    base_edges_path: str | Path,
    base_geom_path: str | Path = DEFAULT_GEOMETRY_FILE,
    out_path: str | Path = FINAL_GEOMETRY_FILE,
) -> dict[str, int]:
    """Reconstruct full curved polylines for ``data/final/road_edges.csv`` via base graph chains."""
    from scipy.spatial import cKDTree

    rn = pd.read_csv(final_nodes_path, encoding="utf-8-sig", usecols=["node_id", "lat", "lon"])
    re = pd.read_csv(
        final_edges_path, encoding="utf-8-sig", usecols=["from_node", "to_node", "length_m"]
    )
    bn = pd.read_parquet(base_nodes_path, columns=["node_idx", "lat", "lon"]).sort_values("node_idx")
    be = pd.read_parquet(base_edges_path, columns=["from_idx", "to_idx", "length_m"])
    base_geoms = load_edge_geometries(base_geom_path)

    base_lon = bn["lon"].to_numpy(np.float64)
    base_lat = bn["lat"].to_numpy(np.float64)
    scale = np.array([111320.0, 106800.0])
    tree = cKDTree(np.column_stack([base_lat, base_lon]) * scale)
    _, matched_base = tree.query(rn[["lat", "lon"]].to_numpy(np.float64) * scale)
    final_to_base = dict(zip(rn["node_id"].to_numpy(np.int64), matched_base.astype(np.int64)))

    # Build lightweight CSR adjacency on base graph (keep shortest edge per (u, v)).
    be_best = be.groupby(["from_idx", "to_idx"], as_index=False)["length_m"].min()
    src = be_best["from_idx"].to_numpy(np.int64)
    dst = be_best["to_idx"].to_numpy(np.int64)
    w_len = be_best["length_m"].to_numpy(np.float64)
    n_base = len(bn)
    order = np.argsort(src, kind="stable")
    src, dst, w_len = src[order], dst[order], w_len[order]
    indptr = np.r_[0, np.cumsum(np.bincount(src, minlength=n_base))]
    direct_len = {(int(u), int(v)): float(w) for u, v, w in zip(src, dst, w_len)}

    # Group final edges by from_node so one bounded Dijkstra serves all outgoing edges from u.
    grouped: dict[int, list[tuple[int, float]]] = {}
    for fu, fv, flen in zip(
        re["from_node"].to_numpy(np.int64),
        re["to_node"].to_numpy(np.int64),
        re["length_m"].to_numpy(np.float64),
    ):
        grouped.setdefault(int(fu), []).append((int(fv), float(flen)))

    from_out: list[int] = []
    to_out: list[int] = []
    blobs: list[bytes] = []
    matched = 0
    curved = 0

    for fu, targets in grouped.items():
        u_base = final_to_base[fu]
        need_search: list[tuple[int, int, float]] = []

        for fv, flen in targets:
            v_base = final_to_base[fv]
            d_direct = direct_len.get((u_base, v_base))
            if d_direct is not None and abs(d_direct - flen) <= max(5.0, 0.03 * flen):
                matched += 1
                blob = base_geoms.get((u_base, v_base))
                if blob:
                    curved += 1
                    from_out.append(fu)
                    to_out.append(fv)
                    blobs.append(blob)
            else:
                need_search.append((fv, v_base, flen))

        if not need_search:
            continue

        target_set = {vb for _, vb, _ in need_search}
        max_lim = max(flen for _, _, flen in need_search) * 1.15 + 50.0
        dist: dict[int, float] = {u_base: 0.0}
        prev: dict[int, int] = {}
        pq: list[tuple[float, int]] = [(0.0, u_base)]
        remaining = set(target_set)
        while pq and remaining:
            d, cur = heapq.heappop(pq)
            if d > dist.get(cur, float("inf")) or d > max_lim:
                continue
            if cur in remaining:
                remaining.discard(cur)
                if not remaining:
                    break
            lo, hi = int(indptr[cur]), int(indptr[cur + 1])
            for k in range(lo, hi):
                nxt = int(dst[k])
                nd = d + float(w_len[k])
                if nd <= max_lim and nd < dist.get(nxt, float("inf")):
                    dist[nxt] = nd
                    prev[nxt] = cur
                    heapq.heappush(pq, (nd, nxt))

        for fv, v_base, _flen in need_search:
            if v_base not in prev:
                continue
            chain = [v_base]
            cur = v_base
            while cur != u_base:
                cur = prev[cur]
                chain.append(cur)
            chain.reverse()

            mid_pts: list[tuple[float, float]] = []
            for j in range(len(chain) - 1):
                a, b = chain[j], chain[j + 1]
                blob = base_geoms.get((a, b))
                if blob:
                    arr = np.frombuffer(blob, dtype=np.float32).reshape(-1, 2)
                    mid_pts.extend((float(x), float(y)) for x, y in arr)
                if j < len(chain) - 2:
                    mid_pts.append((float(base_lon[b]), float(base_lat[b])))
            matched += 1
            if mid_pts:
                curved += 1
                from_out.append(fu)
                to_out.append(fv)
                blobs.append(np.asarray(mid_pts, dtype=np.float32).reshape(-1).tobytes())

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "from_idx": np.asarray(from_out, dtype=np.int32),
            "to_idx": np.asarray(to_out, dtype=np.int32),
            "coords_blob": blobs,
        }
    ).to_parquet(out, index=False)

    return {
        "final_edges": len(re),
        "matched_edges": matched,
        "curved_edges": curved,
    }


def unpack_mid_coords(blob: bytes | None) -> list[list[float]]:
    if not blob:
        return []
    arr = np.frombuffer(blob, dtype=np.float32).reshape(-1, 2)
    return [[float(lon), float(lat)] for lon, lat in arr]


def expand_edge_polyline(
    orig_u: int,
    orig_v: int,
    via_raw: str,
    start_lonlat: list[float],
    end_lonlat: list[float],
    orig_coords: np.ndarray | None,
    edge_geoms: dict[tuple[int, int], bytes] | None,
) -> list[list[float]]:
    """Expand a base or contracted road edge into its full curved ``[[lon, lat], ...]`` polyline."""
    chain: list[int] = [int(orig_u)]
    if orig_coords is not None and via_raw:
        for token in via_raw.split(";"):
            if not token:
                continue
            vid = int(token)
            if 0 <= vid < len(orig_coords) and np.all(np.isfinite(orig_coords[vid])):
                chain.append(vid)
    chain.append(int(orig_v))

    pts: list[list[float]] = [start_lonlat]
    for k in range(len(chain) - 1):
        a, b = chain[k], chain[k + 1]
        if edge_geoms:
            blob = edge_geoms.get((a, b))
            if blob:
                pts.extend(unpack_mid_coords(blob))
        if k < len(chain) - 2 and orig_coords is not None:
            pts.append([float(orig_coords[b, 0]), float(orig_coords[b, 1])])
        else:
            pts.append(end_lonlat)
    return pts
