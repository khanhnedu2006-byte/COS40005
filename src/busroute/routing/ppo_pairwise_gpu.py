"""100%-GPU vectorized pairwise PPO trainer for BusRouteEnv.

Trains ``M`` independent ``(origin, destination, departure_time)`` specialists
simultaneously on GPU by keeping the entire reduced road graph (~60 MB) and all
``M * episodes_per_update`` parallel environments in GPU tensors and running
batched ``StreetEdgePolicy`` networks via strided batched GEMM (``torch.bmm``).

Leaves the existing CPU ``BusRouteEnv`` / ``train_pair`` untouched while matching
its observations, action masks, time-slot transitions, rewards, GAE, and PPO-clip
updates.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from busroute.graph.ab_estimator import SLOTS
from busroute.routing.ppo_env import (
    MINS_TO_SLOT_CHANGE,
    NEXT_SLOT,
    DEFAULT_LEVEL_REWARD_PER_KM,
    DEFAULT_WIDTH_M,
    SIZE_LEVELS,
    EDGE_FEATURES,
    GLOBAL_FEATURES,
    MAX_WIDTH_NORM_M,
    NARROW_WIDTH_M,
    GraphData,
)
from busroute.routing.ppo_train import (
    PAIR_BUDGET_S,
    PAIR_EPISODES,
    PAIR_MAX_STEPS,
    StreetPPOSolver,
    pair_direct_minutes,
    pair_feasible,
    pair_seed,
    resolve_device,
)
from busroute.utils.timeslots import slot_of, to_minutes

SLOT_TO_IDX: dict[str, int] = {s: i for i, s in enumerate(SLOTS)}
SLOT_REP_TIME: dict[str, str] = {
    "morning": "08:00",
    "ban_noon": "11:15",
    "afternoon": "14:30",
    "ban_evening": "17:45",
    "night": "20:30",
}
_REPO_ROOT = Path(__file__).resolve().parents[3]
PAIRWISE_CACHE_DIR = _REPO_ROOT / "checkpoints" / "pairwise"
PAIRWISE_JSONL_PATH = _REPO_ROOT / "results" / "ppo_pairwise_v2.jsonl"
PAIRWISE_CKPTS_JSONL_PATH = _REPO_ROOT / "results" / "ppo_pairwise_ckpts.jsonl"
_PAIRWISE_INDEX_CACHE: dict[str, tuple[int, int, dict[tuple[str, str, str], dict[str, Any]]]] = {}


class GPUGraphData:
    """Read-only road graph and precomputed distance tables resident on ``device``."""

    def __init__(self, graph: GraphData, device: torch.device) -> None:
        self.graph = graph
        self.device = device
        self.n = int(graph.n)
        self.n_edges = int(len(graph.dst))
        self.K = int(graph.max_degree)
        self.n_slots = len(SLOTS)
        self.n_poi = int(len(graph.poi_node))
        self.n_unique_poi = int(len(graph._unique_poi_nodes))

        # Pre-pack CSR outgoing edges into dense [N, K] tables (K = 5 on reduced graph).
        indptr = graph.indptr
        deg = np.diff(indptr).astype(np.int64)
        node_edge_valid = np.zeros((self.n, self.K), dtype=np.bool_)
        node_edge_idx = np.zeros((self.n, self.K), dtype=np.int64)
        node_dst = np.zeros((self.n, self.K), dtype=np.int64)
        node_edge_len_m = np.zeros((self.n, self.K), dtype=np.float32)
        node_edge_narrow = np.zeros((self.n, self.K), dtype=np.float32)
        node_edge_width_m = np.full((self.n, self.K), np.nan, dtype=np.float32)
        node_edge_level = np.full((self.n, self.K), -1, dtype=np.int64)
        node_edge_time = np.zeros((self.n_slots, self.n, self.K), dtype=np.float32)

        # Vectorized CSR -> dense [N, K] scatter (no Python loop over 44k nodes).
        src_nodes = graph.src
        edge_pos = np.arange(self.n_edges, dtype=np.int64) - indptr[src_nodes]
        node_edge_valid[src_nodes, edge_pos] = True
        node_edge_idx[src_nodes, edge_pos] = np.arange(self.n_edges, dtype=np.int64)
        node_dst[src_nodes, edge_pos] = graph.dst
        node_edge_len_m[src_nodes, edge_pos] = graph.length.astype(np.float32)
        node_edge_narrow[src_nodes, edge_pos] = graph.narrow.astype(np.float32)
        node_edge_width_m[src_nodes, edge_pos] = graph.width.astype(np.float32)
        node_edge_level[src_nodes, edge_pos] = graph.level
        for s_idx, slot in enumerate(SLOTS):
            node_edge_time[s_idx, src_nodes, edge_pos] = graph.time[slot].astype(np.float32)

        finite_w = np.isfinite(node_edge_width_m)
        node_edge_len_km = np.minimum(node_edge_len_m / 1000.0, 5.0).astype(np.float32)
        node_edge_width_norm = np.where(
            finite_w,
            np.clip(node_edge_width_m / MAX_WIDTH_NORM_M, 0.0, 1.0),
            DEFAULT_WIDTH_M / MAX_WIDTH_NORM_M,
        ).astype(np.float32)
        node_edge_width_unk = (~finite_w).astype(np.float32)

        # Slot lookup table by minute of day (0..1439).
        slot_by_minute = np.array(
            [SLOT_TO_IDX[slot_of(m)] for m in range(1440)], dtype=np.int64
        )

        # Unique POI tables + node -> unique-POI index (padded with U for non-POI nodes).
        U = self.n_unique_poi
        node_u_idx = np.full(self.n, U, dtype=np.int64)
        u_poi_members = np.zeros((U + 1, self.n_poi), dtype=np.bool_)
        poi_to_u_one = np.zeros((self.n_poi, U), dtype=np.float32)
        poi_to_u_score = np.zeros((self.n_poi, U), dtype=np.float32)
        for u_idx, node in enumerate(graph._unique_poi_nodes):
            node_int = int(node)
            node_u_idx[node_int] = u_idx
            for p_idx in graph.pois_at.get(node_int, ()):
                u_poi_members[u_idx, p_idx] = True
                poi_to_u_one[p_idx, u_idx] = 1.0
                poi_to_u_score[p_idx, u_idx] = float(graph.poi_score[p_idx])

        # Precompute POI distance tables across all 5 slots: [S, N, U].
        poi_dist = np.empty((self.n_slots, self.n, U), dtype=np.float32)
        for s_idx, slot in enumerate(SLOTS):
            poi_dist[s_idx] = graph.poi_distance_table(slot).astype(np.float32)

        # Precompute target distance tables for ALL configured points (POIs + hubs).
        # Map node_idx -> column index in target_dist [S, N, T].
        all_target_nodes = sorted({int(node) for node, _ in graph.point_by_id.values()})
        self.target_node_to_col: dict[int, int] = {
            node: col for col, node in enumerate(all_target_nodes)
        }
        # Reuse poi_dist columns where available; run Dijkstra only for extra hub nodes.
        poi_node_to_u = {int(node): u for u, node in enumerate(graph._unique_poi_nodes)}
        target_dist = np.empty((self.n_slots, self.n, len(all_target_nodes)), dtype=np.float32)
        for col, node in enumerate(all_target_nodes):
            if node in poi_node_to_u:
                target_dist[:, :, col] = poi_dist[:, :, poi_node_to_u[node]]
            else:
                for s_idx, slot in enumerate(SLOTS):
                    target_dist[s_idx, :, col] = graph.to_target(slot, node).astype(np.float32)

        # Transfer static tensors to device.
        self.node_deg = torch.as_tensor(deg, dtype=torch.long, device=device)
        self.node_edge_valid = torch.as_tensor(node_edge_valid, dtype=torch.bool, device=device)
        self.node_edge_idx = torch.as_tensor(node_edge_idx, dtype=torch.long, device=device)
        self.node_dst = torch.as_tensor(node_dst, dtype=torch.long, device=device)
        self.node_edge_len_m = torch.as_tensor(node_edge_len_m, dtype=torch.float32, device=device)
        self.node_edge_len_km = torch.as_tensor(node_edge_len_km, dtype=torch.float32, device=device)
        self.node_edge_narrow = torch.as_tensor(node_edge_narrow, dtype=torch.float32, device=device)
        self.node_edge_width_m = torch.as_tensor(
            node_edge_width_m, dtype=torch.float32, device=device
        )
        self.node_edge_width_norm = torch.as_tensor(
            node_edge_width_norm, dtype=torch.float32, device=device
        )
        self.node_edge_width_unk = torch.as_tensor(
            node_edge_width_unk, dtype=torch.float32, device=device
        )
        self.node_edge_time = torch.as_tensor(node_edge_time, dtype=torch.float32, device=device)
        self.node_edge_level = torch.as_tensor(node_edge_level, dtype=torch.long, device=device)
        self.has_levels = bool(getattr(graph, "has_levels", False))
        self.slot_by_minute = torch.as_tensor(slot_by_minute, dtype=torch.long, device=device)
        self.mins_to_change = torch.as_tensor(MINS_TO_SLOT_CHANGE, dtype=torch.float32, device=device)
        self.next_slot = torch.as_tensor(
            [SLOT_TO_IDX[name] for name in NEXT_SLOT], dtype=torch.long, device=device
        )
        self.poi_scores = torch.as_tensor(
            graph.poi_score.astype(np.float32), dtype=torch.float32, device=device
        )
        self.node_u_idx = torch.as_tensor(node_u_idx, dtype=torch.long, device=device)
        self.u_poi_members = torch.as_tensor(u_poi_members, dtype=torch.bool, device=device)
        self.poi_to_u_one = torch.as_tensor(poi_to_u_one, dtype=torch.float32, device=device)
        self.poi_to_u_score = torch.as_tensor(poi_to_u_score, dtype=torch.float32, device=device)
        self.poi_dist = torch.as_tensor(poi_dist, dtype=torch.float32, device=device)
        self.target_dist = torch.as_tensor(target_dist, dtype=torch.float32, device=device)

    def width_reward_table(
        self,
        narrow_penalty: float,
        unknown_width_penalty: float,
        level_reward_per_km: dict[str, float] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Bảng reward độ rộng ``[N, K]``: (phần luôn tính, phần thưởng chỉ tính lần đầu đi cạnh)."""
        len_km = self.node_edge_len_m / 1000.0
        valid_f = self.node_edge_valid.to(torch.float32)
        if self.has_levels:
            coef_map = {**DEFAULT_LEVEL_REWARD_PER_KM, **(level_reward_per_km or {})}
            coef = torch.tensor(
                [coef_map[name] for name in SIZE_LEVELS] + [0.0],
                dtype=torch.float32,
                device=self.device,
            )
            lvl = torch.where(
                self.node_edge_level >= 0,
                self.node_edge_level,
                torch.full_like(self.node_edge_level, len(SIZE_LEVELS)),
            )
            rew = coef[lvl] * len_km * valid_f
            # Đường to: chỉ thưởng lần đầu đi cạnh để tránh chạy vòng kiếm điểm.
            return rew.clamp(max=0.0), rew.clamp(min=0.0)
        w = self.node_edge_width_m
        finite = torch.isfinite(w)
        narrow = finite & (w < NARROW_WIDTH_M)
        safe_w = torch.where(finite, w, torch.full_like(w, NARROW_WIDTH_M))
        narrow_rew = -narrow_penalty * len_km * (1.0 + (NARROW_WIDTH_M - safe_w) / NARROW_WIDTH_M)
        unk_rew = -unknown_width_penalty * len_km
        rew = torch.where(narrow, narrow_rew, torch.zeros_like(len_km))
        rew = torch.where(finite, rew, unk_rew)
        return rew * valid_f, torch.zeros_like(len_km)


class BatchedBusRouteEnv:
    """Vectorized GPU implementation of ``BusRouteEnv`` stepping ``B`` episodes in lockstep."""

    def __init__(
        self,
        gpu_graph: GPUGraphData,
        batch_size: int,
        *,
        max_episode_steps: int = PAIR_MAX_STEPS,
        safety_margin: float = 1.05,
        time_penalty: float = 0.01,
        revisit_penalty: float = 0.05,
        u_turn_penalty: float = 0.15,
        progress_coef: float = 0.02,
        narrow_penalty: float = 1.0,
        unknown_width_penalty: float = 0.05,
        success_bonus: float = 1.0,
        fail_penalty: float = 5.0,
        gamma: float = 0.995,
        level_reward_per_km: dict[str, float] | None = None,
    ) -> None:
        self.g = gpu_graph
        self.B = int(batch_size)
        self.K = gpu_graph.K
        self.dev = gpu_graph.device
        self.max_steps = int(max_episode_steps)
        self.margin = float(safety_margin)
        self.time_penalty = float(time_penalty)
        self.revisit_penalty = float(revisit_penalty)
        self.u_turn_penalty = float(u_turn_penalty)
        self.progress_coef = float(progress_coef)
        self.success_bonus = float(success_bonus)
        self.fail_penalty = float(fail_penalty)
        self.obs_dim = self.K * EDGE_FEATURES + GLOBAL_FEATURES

        self.gamma = float(gamma)
        self.width_rew_table, self.width_bonus_table = gpu_graph.width_reward_table(
            narrow_penalty, unknown_width_penalty, level_reward_per_km
        )
        self._env_idx = torch.arange(self.B, dtype=torch.long, device=self.dev)
        self._u_arange = torch.arange(gpu_graph.n_unique_poi, dtype=torch.long, device=self.dev)

        # Allocate reusable episode-state tensors once.
        self.origin = torch.zeros(self.B, dtype=torch.long, device=self.dev)
        self.target = torch.zeros(self.B, dtype=torch.long, device=self.dev)
        self.target_col = torch.zeros(self.B, dtype=torch.long, device=self.dev)
        self.target_u = torch.full((self.B,), gpu_graph.n_unique_poi, dtype=torch.long, device=self.dev)
        self.start_minute = torch.zeros(self.B, dtype=torch.long, device=self.dev)
        self.slot0 = torch.zeros(self.B, dtype=torch.long, device=self.dev)
        self.budget = torch.zeros(self.B, dtype=torch.float32, device=self.dev)

        self.cur = torch.zeros(self.B, dtype=torch.long, device=self.dev)
        self.prev_node = torch.full((self.B,), -1, dtype=torch.long, device=self.dev)
        self.just_collected = torch.zeros(self.B, dtype=torch.bool, device=self.dev)
        self.elapsed = torch.zeros(self.B, dtype=torch.float32, device=self.dev)
        self.steps = torch.zeros(self.B, dtype=torch.long, device=self.dev)
        self.score = torch.zeros(self.B, dtype=torch.float32, device=self.dev)
        self.forced_steps = torch.zeros(self.B, dtype=torch.long, device=self.dev)
        self._forced = torch.zeros(self.B, dtype=torch.bool, device=self.dev)
        self._phi = torch.zeros(self.B, dtype=torch.float32, device=self.dev)
        self.collected = torch.zeros((self.B, gpu_graph.n_poi), dtype=torch.bool, device=self.dev)
        self.visited = torch.zeros((self.B, gpu_graph.n), dtype=torch.bool, device=self.dev)
        self.edge_visits = torch.zeros((self.B, gpu_graph.n_edges), dtype=torch.uint8, device=self.dev)

        # Cached observation intermediates reused by step().
        self._cand_edges = torch.zeros((self.B, self.K), dtype=torch.long, device=self.dev)
        self._cand_t = torch.zeros((self.B, self.K), dtype=torch.float32, device=self.dev)
        self._cand_to = torch.zeros((self.B, self.K), dtype=torch.long, device=self.dev)
        self._here_poi = torch.zeros(self.B, dtype=torch.float32, device=self.dev)
        self._poi_to = torch.zeros((self.B, self.K), dtype=torch.float32, device=self.dev)
        self._mask = torch.zeros((self.B, self.K), dtype=torch.bool, device=self.dev)

    def reset(
        self,
        start_nodes: torch.Tensor,
        end_nodes: torch.Tensor,
        target_cols: torch.Tensor,
        start_minutes: torch.Tensor,
        budget_s: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reset all ``B`` environments to their assigned ``(start, end, start_minute, budget)``."""
        self.origin.copy_(start_nodes)
        self.target.copy_(end_nodes)
        self.target_col.copy_(target_cols)
        self.target_u.copy_(self.g.node_u_idx[end_nodes])
        self.start_minute.copy_(start_minutes)
        self.slot0.copy_(self.g.slot_by_minute[start_minutes % 1440])
        self.budget.copy_(budget_s)

        self.cur.copy_(start_nodes)
        self.prev_node.fill_(-1)
        self.just_collected.zero_()
        self.elapsed.zero_()
        self.steps.zero_()
        self.score.zero_()
        self.forced_steps.zero_()
        self.collected.zero_()
        self.visited.zero_()
        self.edge_visits.zero_()

        self.visited[self._env_idx, start_nodes] = True
        # Mark starting POI(s) collected (no step-0 reward, same as BusRouteEnv.reset).
        gained = self._collect_here(start_nodes)
        self.score.add_(gained)
        return self._observe()

    def _collect_here(self, nodes: torch.Tensor) -> torch.Tensor:
        u_idx = self.g.node_u_idx[nodes]  # [B]
        pois_here = self.g.u_poi_members[u_idx]  # [B, P]
        newly = pois_here & (~self.collected)
        self.collected |= newly
        return (newly.to(torch.float32) * self.g.poi_scores).sum(dim=-1)

    def _observe(self) -> tuple[torch.Tensor, torch.Tensor]:
        g = self.g
        cur = self.cur  # [B]
        slot = g.slot_by_minute[(self.start_minute + (self.elapsed // 60.0).to(torch.long)) % 1440]

        edge_exists = g.node_edge_valid[cur]  # [B, K]
        edges = g.node_edge_idx[cur]  # [B, K]
        to = g.node_dst[cur]  # [B, K]
        t = g.node_edge_time[slot, cur]  # [B, K]

        tcol = self.target_col  # [B]
        here_back = g.target_dist[slot, cur, tcol]  # [B]
        back = g.target_dist[slot.unsqueeze(1), to, tcol.unsqueeze(1)]  # [B, K]

        # Action mask + fallback to fastest-to-target edge if no edge satisfies slack >= 0.
        # Đổi khung giờ sắp tới (vd. vào giờ cấm): nếu (đi cạnh + về B) vượt qua lúc đổi thì dùng
        # max với thời gian về B ở khung giờ kế tiếp (khớp back_with_ban của BusRouteEnv).
        clock = (self.start_minute + (self.elapsed // 60.0).to(torch.long)) % 1440
        secs_to_change = g.mins_to_change[clock] * 60.0 - (
            self.elapsed - 60.0 * torch.floor(self.elapsed / 60.0)
        )
        cross = t + back * self.margin > secs_to_change.unsqueeze(1)
        back_next = g.target_dist[g.next_slot[clock].unsqueeze(1), to, tcol.unsqueeze(1)]
        back_mask = torch.where(cross, torch.maximum(back, back_next), back)
        slack = self.budget.unsqueeze(1) - self.elapsed.unsqueeze(1) - t - back_mask * self.margin
        valid = edge_exists & (slack >= 0.0)
        any_valid = valid.any(dim=-1)
        has_edges = g.node_deg[cur] > 0
        need_fallback = (~any_valid) & has_edges
        self._forced = need_fallback
        if need_fallback.any():
            score_fb = torch.where(
                edge_exists,
                t + back_mask,
                torch.full_like(t, float("inf")),
            )
            best_k = score_fb.argmin(dim=-1)  # [B]
            fb_mask = F.one_hot(best_k, num_classes=self.K).to(torch.bool)
            valid = torch.where(need_fallback.unsqueeze(1), fb_mask, valid)

        remain = (self.budget - self.elapsed).clamp(min=0.0)  # [B]

        # Active intermediate POI rows and scores: [B, U].
        uncollected_f = (~self.collected).to(torch.float32)  # [B, P]
        not_target_u = self._u_arange.unsqueeze(0) != self.target_u.unsqueeze(1)  # [B, U]
        active_mask = ((uncollected_f @ g.poi_to_u_one) > 0.5) & not_target_u  # [B, U]
        active_scores = (uncollected_f @ g.poi_to_u_score) * not_target_u.to(torch.float32)  # [B, U]

        if g.n_unique_poi > 0:
            slot0 = slot  # khung giờ HIỆN TẠI (khớp BusRouteEnv)
            here_dists = g.poi_dist[slot0, cur]  # [B, U]
            here_dists_m = here_dists.masked_fill(~active_mask, float("inf"))
            here_poi = here_dists_m.min(dim=-1).values  # [B]

            to_dists = g.poi_dist[slot0.unsqueeze(1), to]  # [B, K, U]
            to_dists_m = to_dists.masked_fill(~active_mask.unsqueeze(1), float("inf"))
            poi_to_min = to_dists_m.min(dim=-1)
            poi_to = poi_to_min.values  # [B, K]
            nearest_to_idx = poi_to_min.indices  # [B, K]
            # Nhiều POI cách đều: lấy điểm cao nhất (tất định, khớp BusRouteEnv).
            tie = to_dists_m == poi_to.unsqueeze(-1)
            tie_score = torch.where(
                tie, active_scores.unsqueeze(1).expand_as(tie), torch.full_like(to_dists_m, -1.0)
            ).amax(dim=-1)
            nearest_poi_score_to = torch.where(
                torch.isfinite(poi_to), tie_score, torch.zeros_like(poi_to)
            )

            score_scale = (active_scores / 5.0).clamp(min=0.25)  # [B, U]
            here_cluster_pot = (here_dists_m / score_scale).min(dim=-1).values  # [B]
            cluster_pot_to = (to_dists_m / score_scale.unsqueeze(1)).min(dim=-1).values  # [B, K]
        else:
            here_poi = torch.full((self.B,), float("inf"), dtype=torch.float32, device=self.dev)
            poi_to = torch.full((self.B, self.K), float("inf"), dtype=torch.float32, device=self.dev)
            nearest_poi_score_to = torch.zeros((self.B, self.K), dtype=torch.float32, device=self.dev)
            here_cluster_pot = here_poi
            cluster_pot_to = poi_to

        denom_t = t.clamp(min=1e-6)
        here_poi_fin = torch.isfinite(here_poi).unsqueeze(1)
        both_poi = here_poi_fin & torch.isfinite(poi_to)
        safe_here_poi = torch.where(here_poi_fin, here_poi.unsqueeze(1), torch.zeros_like(poi_to))
        safe_poi_to = torch.where(both_poi, poi_to, torch.zeros_like(poi_to))
        gain = torch.where(both_poi, (safe_here_poi - safe_poi_to) / denom_t, torch.zeros_like(poi_to))

        here_cl_fin = torch.isfinite(here_cluster_pot).unsqueeze(1)
        both_cl = here_cl_fin & torch.isfinite(cluster_pot_to)
        safe_here_cl = torch.where(
            here_cl_fin, here_cluster_pot.unsqueeze(1), torch.zeros_like(cluster_pot_to)
        )
        safe_cl_to = torch.where(both_cl, cluster_pot_to, torch.zeros_like(cluster_pot_to))
        cluster_gain = torch.where(
            both_cl, (safe_here_cl - safe_cl_to) / denom_t, torch.zeros_like(cluster_pot_to)
        )

        # Feature 5: uncollected POI score immediately at `to` / 5.0.
        to_u = g.node_u_idx[to]  # [B, K]
        to_pois = g.u_poi_members[to_u]  # [B, K, P]
        uncoll_at_to = to_pois & (~self.collected.unsqueeze(1))
        feat5 = (uncoll_at_to.to(torch.float32) * g.poi_scores).sum(dim=-1) / 5.0  # [B, K]

        # Feature 6: visited flag for `to`.
        env_col = self._env_idx.unsqueeze(1)
        feat6 = self.visited[env_col, to].to(torch.float32)

        # Feature 13: immediate U-turn flag; Feature 14: edge visit count / 3.0.
        feat13 = (to == self.prev_node.unsqueeze(1)).to(torch.float32)
        feat14 = (self.edge_visits[env_col, edges].to(torch.float32) / 3.0).clamp(max=1.0)

        # Feature 3: tỉ lệ tiến về B; inf - inf (không về được B) phải ra số hữu hạn, không NaN.
        hb = here_back.unsqueeze(1).expand_as(back)
        both_back = torch.isfinite(hb) & torch.isfinite(back)
        feat3 = torch.where(
            both_back,
            (torch.where(both_back, hb - back, torch.zeros_like(back)) / denom_t).clamp(-1.0, 1.0),
            torch.where(torch.isfinite(back), torch.ones_like(back), -torch.ones_like(back)),
        )

        budget_safe = self.budget.clamp(min=1e-6).unsqueeze(1)
        feat = torch.stack(
            [
                valid.to(torch.float32),
                g.node_edge_len_km[cur],
                (t / 600.0).clamp(max=5.0),
                feat3,
                gain.clamp(-1.0, 1.0),
                feat5,
                feat6,
                g.node_edge_narrow[cur],
                g.node_edge_width_norm[cur],
                g.node_edge_width_unk[cur],
                ((remain.unsqueeze(1) - t - back * self.margin) / budget_safe).clamp(-1.0, 1.0),
                (nearest_poi_score_to / 5.0).clamp(0.0, 2.0),
                cluster_gain.clamp(-1.0, 1.0),
                feat13,
                feat14,
            ],
            dim=-1,
        )  # [B, K, 15]
        feat = feat * edge_exists.unsqueeze(-1).to(torch.float32)

        tod = (2.0 * math.pi) * torch.remainder(
            self.start_minute.to(torch.float32) + self.elapsed / 60.0, 1440.0
        ) / 1440.0
        glob = torch.stack(
            [
                remain / self.budget,
                ((remain - here_back) / self.budget).clamp(0.0, 1.0),
                (here_back / self.budget).clamp(0.0, 1.0),
                torch.sin(tod),
                torch.cos(tod),
                torch.where(
                    torch.isfinite(here_poi),
                    (here_poi / self.budget).clamp(0.0, 1.0),
                    torch.ones_like(here_poi),
                ),
                self.collected.to(torch.float32).mean(dim=-1),
                self.steps.to(torch.float32) / float(self.max_steps),
            ],
            dim=-1,
        )  # [B, 8]

        obs = torch.cat([feat.reshape(self.B, self.K * EDGE_FEATURES), glob], dim=-1)

        self._cand_edges = edges
        self._cand_t = t
        self._cand_to = to
        self._here_poi = here_poi
        self._poi_to = poi_to
        self._mask = valid
        # Thế năng shaping Phi(s) = -c * min(d_POI, budget) / 60; không còn POI trung gian -> 0.
        any_active = active_mask.any(dim=-1)
        d = torch.where(torch.isfinite(here_poi), here_poi, self.budget).minimum(self.budget)
        self._phi = torch.where(
            any_active, -self.progress_coef * d / 60.0, torch.zeros_like(d)
        )
        return obs, valid

    def step(
        self, actions: torch.Tensor, alive: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance all ``alive`` environments by one edge; frozen envs remain unchanged."""
        env_idx = self._env_idx
        prev = self.cur.clone()
        edge_idx = self._cand_edges[env_idx, actions]
        dt = self._cand_t[env_idx, actions]
        nxt = self._cand_to[env_idx, actions]

        phi_old = self._phi
        self.forced_steps = self.forced_steps + (self._forced & alive).to(torch.long)

        first_visit = self.edge_visits[env_idx, edge_idx] == 0
        width_rew = self.width_rew_table[prev, actions] + torch.where(
            first_visit, self.width_bonus_table[prev, actions], torch.zeros_like(dt)
        )
        revisit = self.visited[env_idx, nxt]
        uturn = (~self.just_collected) & (self.prev_node >= 0) & (nxt == self.prev_node)

        reward = -self.time_penalty * (dt / 60.0) + width_rew
        reward = reward - revisit.to(torch.float32) * self.revisit_penalty
        reward = reward - uturn.to(torch.float32) * self.u_turn_penalty

        # Update state ONLY for alive environments.
        alive_f = alive.to(torch.float32)
        cur_ev = self.edge_visits[env_idx, edge_idx]
        new_ev = torch.where(alive, (cur_ev + 1).clamp(max=3), cur_ev)
        self.edge_visits[env_idx, edge_idx] = new_ev
        self.visited[env_idx, nxt] = self.visited[env_idx, nxt] | alive
        self.elapsed = self.elapsed + dt * alive_f
        self.steps = self.steps + alive.to(torch.long)
        self.cur = torch.where(alive, nxt, self.cur)

        # Collect POIs only for alive environments.
        u_idx = self.g.node_u_idx[nxt]
        pois_here = self.g.u_poi_members[u_idx]
        newly = pois_here & (~self.collected) & alive.unsqueeze(1)
        self.collected |= newly
        gained = (newly.to(torch.float32) * self.g.poi_scores).sum(dim=-1)
        self.score = self.score + gained

        self.prev_node = torch.where(alive, prev, self.prev_node)
        self.just_collected = torch.where(alive, gained > 0.0, self.just_collected)
        reward = reward + gained

        arrived = (nxt == self.target) & alive
        late = (self.elapsed > self.budget + 1e-6) & alive
        terminated = arrived | late
        truncated = (~terminated) & (self.steps >= self.max_steps) & alive
        success = arrived & (~late)
        failed = (terminated | truncated) & (~success)

        reward = reward + success.to(torch.float32) * self.success_bonus
        reward = reward - failed.to(torch.float32) * self.fail_penalty

        obs, mask = self._observe()
        # Shaping chuẩn: gamma * Phi(s') - Phi(s), Phi(trạng thái kết thúc) = 0.
        phi_new = torch.where(terminated, torch.zeros_like(self._phi), self._phi)
        reward = (reward + self.gamma * phi_new - phi_old) * alive_f
        return obs, mask, reward, terminated, truncated, success


class BatchedLinear(nn.Module):
    """``M`` independent linear layers computed in parallel via ``torch.bmm``."""

    def __init__(self, num_models: int, in_features: int, out_features: int) -> None:
        super().__init__()
        self.num_models = num_models
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(num_models, out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(num_models, out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [M, ..., in_features]
        orig_shape = x.shape[:-1]
        x2d = x.reshape(self.num_models, -1, self.in_features)
        out = torch.bmm(x2d, self.weight.transpose(1, 2)) + self.bias.unsqueeze(1)
        return out.reshape(*orig_shape, self.out_features)


class BatchedLayerNorm(nn.Module):
    """``M`` independent LayerNorms over the trailing feature dimension."""

    def __init__(self, num_models: int, normalized_shape: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.num_models = num_models
        self.dim = normalized_shape
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_models, normalized_shape))
        self.bias = nn.Parameter(torch.zeros(num_models, normalized_shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = F.layer_norm(x, (self.dim,), eps=self.eps)
        view_shape = (self.num_models,) + (1,) * (x.ndim - 2) + (self.dim,)
        return normed * self.weight.view(view_shape) + self.bias.view(view_shape)


def _batched_masked_mean_max(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Masked mean + max pooling over edge dim ``-2`` for ``h: [M, B, K, H]``."""
    any_valid = mask.any(dim=-1, keepdim=True)  # [M, B, 1]
    weights = mask.unsqueeze(-1).to(h.dtype)  # [M, B, K, 1]
    mean_pool = (h * weights).sum(dim=-2) / weights.sum(dim=-2).clamp(min=1.0)
    neg_inf = torch.finfo(h.dtype).min
    max_pool = h.masked_fill(~mask.unsqueeze(-1), neg_inf).max(dim=-2).values
    max_pool = torch.where(any_valid, max_pool, torch.zeros_like(max_pool))
    return torch.cat([mean_pool, max_pool], dim=-1)


class BatchedStreetEdgePolicy(nn.Module):
    """``M`` independent ``StreetEdgePolicy`` networks evaluated in parallel on GPU."""

    def __init__(
        self,
        num_models: int,
        num_edges: int,
        *,
        edge_features: int = EDGE_FEATURES,
        global_features: int = GLOBAL_FEATURES,
        hidden_dim: int = 128,
        seeds: Sequence[int] | None = None,
    ) -> None:
        super().__init__()
        self.num_models = int(num_models)
        self.num_edges = int(num_edges)
        self.edge_features = int(edge_features)
        self.global_features = int(global_features)
        self.hidden_dim = int(hidden_dim)

        in_dim = edge_features + global_features
        self.a_lin1 = BatchedLinear(num_models, in_dim, hidden_dim)
        self.a_ln1 = BatchedLayerNorm(num_models, hidden_dim)
        self.a_lin2 = BatchedLinear(num_models, hidden_dim, hidden_dim)
        self.a_ln2 = BatchedLayerNorm(num_models, hidden_dim)
        self.a_head1 = BatchedLinear(num_models, 3 * hidden_dim, hidden_dim)
        self.a_head2 = BatchedLinear(num_models, hidden_dim, 1)

        self.c_lin1 = BatchedLinear(num_models, in_dim, hidden_dim)
        self.c_ln1 = BatchedLayerNorm(num_models, hidden_dim)
        self.c_head1 = BatchedLinear(num_models, 2 * hidden_dim + global_features, hidden_dim)
        self.c_head2 = BatchedLinear(num_models, hidden_dim, hidden_dim)
        self.v_net = BatchedLinear(num_models, hidden_dim, 1)

        self._ortho_init(seeds)

    def _ortho_init(self, seeds: Sequence[int] | None) -> None:
        sqrt2 = math.sqrt(2.0)
        specs = [
            (self.a_lin1, sqrt2),
            (self.a_lin2, sqrt2),
            (self.a_head1, sqrt2),
            (self.a_head2, 0.01),
            (self.c_lin1, sqrt2),
            (self.c_head1, sqrt2),
            (self.c_head2, sqrt2),
            (self.v_net, 1.0),
        ]
        with torch.no_grad():
            for m in range(self.num_models):
                gen = torch.Generator()
                if seeds is not None:
                    gen.manual_seed(int(seeds[m]))
                else:
                    gen.manual_seed(m)
                for layer, gain in specs:
                    w = torch.empty(layer.out_features, layer.in_features)
                    nn.init.orthogonal_(w, gain=gain, generator=gen)
                    layer.weight[m].copy_(w)
                    layer.bias[m].zero_()

    def actor_parameters(self) -> list[nn.Parameter]:
        return [
            *self.a_lin1.parameters(),
            *self.a_ln1.parameters(),
            *self.a_lin2.parameters(),
            *self.a_ln2.parameters(),
            *self.a_head1.parameters(),
            *self.a_head2.parameters(),
        ]

    def critic_parameters(self) -> list[nn.Parameter]:
        return [
            *self.c_lin1.parameters(),
            *self.c_ln1.parameters(),
            *self.c_head1.parameters(),
            *self.c_head2.parameters(),
            *self.v_net.parameters(),
        ]

    def _split(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # obs: [M, B, obs_dim]
        M, B, _ = obs.shape
        edge_flat = self.num_edges * self.edge_features
        edge_feats = obs[:, :, :edge_flat].reshape(M, B, self.num_edges, self.edge_features)
        global_feats = obs[:, :, edge_flat : edge_flat + self.global_features]
        valid_mask = edge_feats[:, :, :, 0] > 0.5
        return edge_feats, global_feats, valid_mask

    def forward_actor(self, obs: torch.Tensor) -> torch.Tensor:
        edge_feats, global_feats, valid_mask = self._split(obs)
        g_exp = global_feats.unsqueeze(2).expand(-1, -1, self.num_edges, -1)
        x = torch.cat([edge_feats, g_exp], dim=-1)
        h = torch.tanh(self.a_ln1(self.a_lin1(x)))
        h = torch.tanh(self.a_ln2(self.a_lin2(h)))
        ctx = _batched_masked_mean_max(h, valid_mask).unsqueeze(2).expand(-1, -1, self.num_edges, -1)
        logits = self.a_head2(torch.tanh(self.a_head1(torch.cat([h, ctx], dim=-1)))).squeeze(-1)
        return logits  # [M, B, K]

    def forward_critic(self, obs: torch.Tensor) -> torch.Tensor:
        edge_feats, global_feats, valid_mask = self._split(obs)
        g_exp = global_feats.unsqueeze(2).expand(-1, -1, self.num_edges, -1)
        h = torch.tanh(self.c_ln1(self.c_lin1(torch.cat([edge_feats, g_exp], dim=-1))))
        pooled = _batched_masked_mean_max(h, valid_mask)
        v_lat = torch.tanh(self.c_head2(torch.tanh(self.c_head1(torch.cat([pooled, global_feats], dim=-1)))))
        return self.v_net(v_lat).squeeze(-1)  # [M, B]

    @staticmethod
    def _masked_log_probs(logits: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        neg_inf = torch.finfo(logits.dtype).min
        masked_logits = logits.masked_fill(~mask, neg_inf)
        log_probs = F.log_softmax(masked_logits, dim=-1)
        probs = torch.softmax(masked_logits, dim=-1)
        probs = probs.masked_fill(~mask, 0.0)
        return log_probs, probs

    @torch.no_grad()
    def act_and_value(
        self, obs: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.forward_actor(obs)  # [M, E, K]
        values = self.forward_critic(obs)  # [M, E]
        log_probs, probs = self._masked_log_probs(logits, mask)
        # Safe multinomial sampling even if an env has all-False mask (frozen/done).
        has_valid = mask.any(dim=-1, keepdim=True)
        safe_probs = torch.where(has_valid, probs, torch.ones_like(probs) / self.num_edges)
        flat_probs = safe_probs.reshape(-1, self.num_edges)
        actions = torch.multinomial(flat_probs, num_samples=1).reshape(obs.shape[0], obs.shape[1])
        logp = log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        return actions, logp, values

    def evaluate_actions(
        self, obs: torch.Tensor, actions: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.forward_actor(obs)
        values = self.forward_critic(obs)
        log_probs, probs = self._masked_log_probs(logits, mask)
        logp = log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        p_log_p = torch.where(mask, probs * log_probs, torch.zeros_like(probs))
        entropy = -p_log_p.sum(dim=-1)
        return values, logp, entropy

    def _sb3_layer_pairs(self, sb3_policy: Any) -> list[tuple[Any, Any]]:
        ext = sb3_policy.mlp_extractor
        return [
            (self.a_lin1, ext.actor_edge_enc[0]),
            (self.a_ln1, ext.actor_edge_enc[1]),
            (self.a_lin2, ext.actor_edge_enc[3]),
            (self.a_ln2, ext.actor_edge_enc[4]),
            (self.a_head1, ext.actor_head[0]),
            (self.a_head2, ext.actor_head[2]),
            (self.c_lin1, ext.critic_edge_enc[0]),
            (self.c_ln1, ext.critic_edge_enc[1]),
            (self.c_head1, ext.critic_head[0]),
            (self.c_head2, ext.critic_head[2]),
            (self.v_net, sb3_policy.value_net),
        ]

    @torch.no_grad()
    def load_from_sb3(self, sb3_policy: Any) -> None:
        """Copy weights from a single ``StreetEdgePolicy`` into all ``M`` slots."""
        for b_layer, s_layer in self._sb3_layer_pairs(sb3_policy):
            w = s_layer.weight.detach().to(b_layer.weight.device, dtype=b_layer.weight.dtype)
            b = s_layer.bias.detach().to(b_layer.bias.device, dtype=b_layer.bias.dtype)
            b_layer.weight.copy_(w.unsqueeze(0).expand_as(b_layer.weight))
            b_layer.bias.copy_(b.unsqueeze(0).expand_as(b_layer.bias))

    @torch.no_grad()
    def export_to_sb3(self, slot_idx: int, sb3_policy: Any) -> None:
        """Copy slot ``slot_idx`` weights back into a standard ``StreetEdgePolicy``."""
        for b_layer, s_layer in self._sb3_layer_pairs(sb3_policy):
            s_layer.weight.copy_(b_layer.weight[slot_idx].detach().to(s_layer.weight.device))
            s_layer.bias.copy_(b_layer.bias[slot_idx].detach().to(s_layer.bias.device))

    @torch.no_grad()
    def slot_state_dict(self, slot_idx: int) -> dict[str, torch.Tensor]:
        """Extract slot ``slot_idx`` weights as CPU ``float32`` tensors keyed like ``StreetEdgePolicy``."""
        layer_map = [
            ("mlp_extractor.actor_edge_enc.0", self.a_lin1),
            ("mlp_extractor.actor_edge_enc.1", self.a_ln1),
            ("mlp_extractor.actor_edge_enc.3", self.a_lin2),
            ("mlp_extractor.actor_edge_enc.4", self.a_ln2),
            ("mlp_extractor.actor_head.0", self.a_head1),
            ("mlp_extractor.actor_head.2", self.a_head2),
            ("mlp_extractor.critic_edge_enc.0", self.c_lin1),
            ("mlp_extractor.critic_edge_enc.1", self.c_ln1),
            ("mlp_extractor.critic_head.0", self.c_head1),
            ("mlp_extractor.critic_head.2", self.c_head2),
            ("value_net", self.v_net),
        ]
        state: dict[str, torch.Tensor] = {}
        for prefix, layer in layer_map:
            state[f"{prefix}.weight"] = (
                layer.weight[slot_idx].detach().to(device="cpu", dtype=torch.float32).contiguous()
            )
            state[f"{prefix}.bias"] = (
                layer.bias[slot_idx].detach().to(device="cpu", dtype=torch.float32).contiguous()
            )
        return state


def save_street_policy_safetensors(
    state_dict: dict[str, torch.Tensor],
    path: str | Path,
    *,
    num_edges: int,
    edge_features: int = EDGE_FEATURES,
    global_features: int = GLOBAL_FEATURES,
    hidden_dim: int = 128,
    extra_metadata: dict[str, str] | None = None,
) -> Path:
    """Save ``StreetEdgePolicy`` weights + architecture metadata atomically as ``.safetensors``."""
    from safetensors.torch import save_file

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tensors = {
        k: v.detach().to(device="cpu", dtype=torch.float32).contiguous()
        for k, v in state_dict.items()
    }
    metadata: dict[str, str] = {
        "format": "cos40005_street_edge_ppo_v1",
        "num_edges": str(int(num_edges)),
        "edge_features": str(int(edge_features)),
        "global_features": str(int(global_features)),
        "hidden_dim": str(int(hidden_dim)),
    }
    if extra_metadata:
        for k, v in extra_metadata.items():
            metadata[str(k)] = str(v)
    tmp = target.with_name(target.name + ".tmp")
    save_file(tensors, str(tmp), metadata=metadata)
    tmp.replace(target)
    return target


def load_street_policy_safetensors(
    path: str | Path, *, device: str | torch.device = "cpu"
) -> Any:
    """Load a ``.safetensors`` ``StreetEdgePolicy`` into a ``MaskablePPO`` shell (zero pickle)."""
    import gymnasium as gym
    from gymnasium import spaces
    from safetensors import safe_open
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.vec_env import DummyVecEnv

    from busroute.routing.ppo_policies import StreetEdgePolicy

    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(path), framework="pt", device=str(device)) as fh:
        meta = fh.metadata() or {}
        for k in fh.keys():
            tensors[k] = fh.get_tensor(k)

    num_edges = int(meta.get("num_edges", 5))
    edge_features = int(meta.get("edge_features", EDGE_FEATURES))
    global_features = int(meta.get("global_features", GLOBAL_FEATURES))
    hidden_dim = int(meta.get("hidden_dim", 128))
    obs_dim = num_edges * edge_features + global_features

    class _DummyEnv(gym.Env):
        def __init__(self) -> None:
            self.observation_space = spaces.Box(
                low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
            )
            self.action_space = spaces.Discrete(num_edges)

        def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
            return np.zeros(obs_dim, dtype=np.float32), {}

        def step(self, action: int):
            return np.zeros(obs_dim, dtype=np.float32), 0.0, True, False, {}

    model = MaskablePPO(
        StreetEdgePolicy,
        DummyVecEnv([_DummyEnv]),
        policy_kwargs={
            "hidden_dim": hidden_dim,
            "edge_features": edge_features,
            "global_features": global_features,
            "ortho_init": False,
        },
        device=device,
        verbose=0,
    )
    model.policy.load_state_dict(tensors, strict=True)
    return model


def load_street_checkpoint(path: str | Path, *, device: str | torch.device = "cpu") -> Any:
    """Load a ``.safetensors`` ``StreetEdgePolicy`` checkpoint."""
    p = Path(path)
    if p.suffix.lower() != ".safetensors":
        raise ValueError(f"Expected a .safetensors checkpoint, got: {p}")
    return load_street_policy_safetensors(p, device=device)


class MaskedBatchedAdam:
    """Per-model Adam (``eps=1e-5``, matching SB3) that freezes early-stopped models cleanly."""

    def __init__(
        self,
        params: list[nn.Parameter],
        num_models: int,
        lr: float,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-5,
    ) -> None:
        self.params = params
        self.num_models = num_models
        self.lr = float(lr)
        self.beta1, self.beta2 = betas
        self.eps = float(eps)
        dev = params[0].device
        self.steps = torch.zeros(num_models, dtype=torch.float32, device=dev)
        self.m = [torch.zeros_like(p) for p in params]
        self.v = [torch.zeros_like(p) for p in params]

    @torch.no_grad()
    def step(self, active_models: torch.Tensor) -> None:
        self.steps = self.steps + active_models.to(torch.float32)
        safe_steps = self.steps.clamp(min=1.0)
        bc1 = 1.0 - self.beta1 ** safe_steps
        bc2 = 1.0 - self.beta2 ** safe_steps
        step_size = (self.lr / bc1) * active_models.to(torch.float32)
        inv_sqrt_bc2 = bc2.rsqrt()

        for p, m_buf, v_buf in zip(self.params, self.m, self.v):
            g = p.grad
            if g is None:
                continue
            view = (self.num_models,) + (1,) * (p.ndim - 1)
            act = active_models.view(view)
            m_new = self.beta1 * m_buf + (1.0 - self.beta1) * g
            v_new = self.beta2 * v_buf + (1.0 - self.beta2) * (g * g)
            m_buf.copy_(torch.where(act, m_new, m_buf))
            v_buf.copy_(torch.where(act, v_new, v_buf))
            denom = v_buf.sqrt() * inv_sqrt_bc2.view(view) + self.eps
            p.sub_(step_size.view(view) * (m_buf / denom))


@torch.no_grad()
def _clip_grad_norm_per_model(
    params: list[nn.Parameter], num_models: int, max_grad_norm: float
) -> None:
    if not params:
        return
    dev = params[0].device
    norm_sq = torch.zeros(num_models, dtype=torch.float32, device=dev)
    for p in params:
        if p.grad is not None:
            norm_sq.add_(p.grad.reshape(num_models, -1).pow(2).sum(dim=1))
    scale = (max_grad_norm / (norm_sq.sqrt() + 1e-6)).clamp(max=1.0)
    for p in params:
        if p.grad is not None:
            view = (num_models,) + (1,) * (p.ndim - 1)
            p.grad.mul_(scale.view(view))


@torch.no_grad()
def greedy_rollout_gpu(
    policy: BatchedStreetEdgePolicy,
    env: BatchedBusRouteEnv,
    M: int,
    E_max: int,
    sn_exp: torch.Tensor,
    en_exp: torch.Tensor,
    tc_exp: torch.Tensor,
    mn_exp: torch.Tensor,
    bud_exp: torch.Tensor,
    max_steps: int,
) -> dict[str, Any]:
    """Chạy 1 episode greedy (argmax có mask) cho mỗi job; trả kết quả và chuỗi nút đã đi."""
    obs_flat, mask_flat = env.reset(sn_exp, en_exp, tc_exp, mn_exp, bud_exp)
    obs = obs_flat.reshape(M, E_max, -1)
    mask = mask_flat.reshape(M, E_max, -1)
    alive = torch.zeros((M, E_max), dtype=torch.bool, device=env.dev)
    alive[:, 0] = True
    success = torch.zeros(M, dtype=torch.bool, device=env.dev)
    path = [env.cur.reshape(M, E_max)[:, 0].clone()]
    for _ in range(max_steps):
        logits = policy.forward_actor(obs)
        logits = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
        act = logits.argmax(dim=-1)
        nobs, nmask, _, term, trunc, succ = env.step(act.reshape(-1), alive.reshape(-1))
        success |= succ.reshape(M, E_max)[:, 0]
        path.append(env.cur.reshape(M, E_max)[:, 0].clone())
        alive = alive & ~(term | trunc).reshape(M, E_max)
        obs, mask = nobs.reshape(M, E_max, -1), nmask.reshape(M, E_max, -1)
        if not alive.any():
            break
    col0 = torch.arange(M, device=env.dev) * E_max
    path_np = torch.stack(path, dim=1).cpu().numpy()  # [M, T+1]
    graph = env.g.graph
    pois: list[list[str]] = []
    paths: list[list[int]] = []
    for m in range(M):
        # Cắt đoạn đứng yên sau khi episode kết thúc (env đóng băng nút cuối).
        nodes = path_np[m].tolist()
        last = len(nodes)
        while last > 1 and nodes[last - 1] == nodes[last - 2]:
            last -= 1
        nodes = nodes[:last]
        seen: list[str] = []
        for node in nodes:
            for p_idx in graph.pois_at.get(int(node), ()):
                pid = graph.poi_ids[p_idx]
                if pid not in seen:
                    seen.append(pid)
        pois.append(seen)
        paths.append(nodes)
    return {
        "success": success.cpu().numpy(),
        "score": env.score[col0].cpu().numpy(),
        "elapsed_min": (env.elapsed[col0] / 60.0).cpu().numpy(),
        "forced_steps": env.forced_steps[col0].cpu().numpy(),
        "pois": pois,
        "path": paths,
    }


def train_pairs_gpu(
    gpu_graph: GPUGraphData,
    jobs: Sequence[tuple[str, str, str]],
    *,
    episodes: int = PAIR_EPISODES,
    episodes_per_update: int = 16,
    budget_s: float = PAIR_BUDGET_S,
    max_steps: int = PAIR_MAX_STEPS,
    update_passes: int = 6,
    batch_size: int = 256,
    learning_rate: float = 3e-4,
    gamma: float = 0.995,
    gae_lambda: float = 0.95,
    clip_range: float = 0.2,
    clip_range_vf: float = 0.2,
    ent_coef: float = 0.02,
    min_ent_coef: float = 0.008,
    vf_coef: float = 0.5,
    max_grad_norm: float = 0.5,
    target_kl: float | None = 0.03,
    hidden: int = 128,
    base_seed: int = 0,
    init_checkpoint: str | Path | None = None,
    save_checkpoints_dir: str | Path | None = None,
    save_checkpoint_paths: Sequence[Path] | None = None,
    save_times: bool = False,
    save_routes: bool = False,
    cancelled: Callable[[], bool] | None = None,
) -> list[dict[str, Any]]:
    """Train ``M = len(jobs)`` independent pairwise PPO specialists in parallel on GPU.

    Sau khi train xong, mỗi job được ĐÁNH GIÁ bằng 1 episode greedy (luôn chọn hành động có
    xác suất cao nhất, môi trường tất định) -> ``greedy_*`` là kết quả chính của model.
    ``best_*`` là episode tốt nhất (theo điểm POI) gặp trong lúc train; ``min/max/mean_min``
    giữ lại để tương thích, đó là thống kê các episode lúc train (có cả lúc còn ngẫu nhiên).
    """
    M = len(jobs)
    if M == 0:
        return []
    t_batch_start = time.perf_counter()
    dev = gpu_graph.device
    graph = gpu_graph.graph

    start_nodes_l: list[int] = []
    end_nodes_l: list[int] = []
    target_cols_l: list[int] = []
    minutes_l: list[int] = []
    seeds_l: list[int] = []
    for start_id, end_id, hhmm in jobs:
        sn = graph.point_by_id[start_id][0]
        en = graph.point_by_id[end_id][0]
        minute = to_minutes(hhmm)
        start_nodes_l.append(sn)
        end_nodes_l.append(en)
        target_cols_l.append(gpu_graph.target_node_to_col[en])
        minutes_l.append(minute)
        seeds_l.append(pair_seed(base_seed, start_id, end_id, minute))

    policy = BatchedStreetEdgePolicy(
        M,
        gpu_graph.K,
        edge_features=EDGE_FEATURES,
        global_features=GLOBAL_FEATURES,
        hidden_dim=hidden,
        seeds=seeds_l,
    ).to(dev)
    if init_checkpoint is not None:
        init_model = load_street_checkpoint(init_checkpoint, device="cpu")
        policy.load_from_sb3(init_model.policy)

    actor_params = policy.actor_parameters()
    critic_params = policy.critic_parameters()
    optimizer = MaskedBatchedAdam(list(policy.parameters()), M, lr=learning_rate, eps=1e-5)

    E_max = min(episodes_per_update, episodes)
    env = BatchedBusRouteEnv(
        gpu_graph,
        M * E_max,
        max_episode_steps=max_steps,
        revisit_penalty=0.05,
        u_turn_penalty=0.15,
        gamma=gamma,
    )

    # Pre-allocate rollout buffers [max_steps, M, E_max, ...].
    obs_dim = env.obs_dim
    K = gpu_graph.K
    obs_buf = torch.empty((max_steps, M, E_max, obs_dim), dtype=torch.float32, device=dev)
    act_buf = torch.empty((max_steps, M, E_max), dtype=torch.long, device=dev)
    mask_buf = torch.empty((max_steps, M, E_max, K), dtype=torch.bool, device=dev)
    logp_buf = torch.empty((max_steps, M, E_max), dtype=torch.float32, device=dev)
    val_buf = torch.empty((max_steps, M, E_max), dtype=torch.float32, device=dev)
    rew_buf = torch.empty((max_steps, M, E_max), dtype=torch.float32, device=dev)
    alive_buf = torch.empty((max_steps, M, E_max), dtype=torch.bool, device=dev)

    # Per-job episode stats accumulators on CPU (appended once per update).
    travel_per_job: list[list[float]] = [[] for _ in range(M)]
    scores_per_job: list[list[float]] = [[] for _ in range(M)]
    best_per_job: list[tuple[float, float] | None] = [None for _ in range(M)]
    forced_eps_per_job = [0 for _ in range(M)]

    sn_base = torch.as_tensor(start_nodes_l, dtype=torch.long, device=dev)
    en_base = torch.as_tensor(end_nodes_l, dtype=torch.long, device=dev)
    tc_base = torch.as_tensor(target_cols_l, dtype=torch.long, device=dev)
    mn_base = torch.as_tensor(minutes_l, dtype=torch.long, device=dev)
    bud_base = torch.full((M,), float(budget_s), dtype=torch.float32, device=dev)

    sn_exp = sn_base.repeat_interleave(E_max)
    en_exp = en_base.repeat_interleave(E_max)
    tc_exp = tc_base.repeat_interleave(E_max)
    mn_exp = mn_base.repeat_interleave(E_max)
    bud_exp = bud_base.repeat_interleave(E_max)

    n_updates = math.ceil(episodes / episodes_per_update)
    ent_floor = min(float(min_ent_coef), float(ent_coef))
    done_eps = 0

    for u in range(n_updates):
        if cancelled is not None and cancelled():
            raise InterruptedError("Pairwise PPO training cancelled")
        progress = u / max(n_updates, 1)
        optimizer.lr = learning_rate * (1.0 - 0.9 * progress)
        ent_now = ent_coef + (ent_floor - ent_coef) * progress
        cur_E = min(episodes_per_update, episodes - done_eps)

        # ---- Phase 1: Vectorized GPU rollout ----
        obs_flat, mask_flat = env.reset(sn_exp, en_exp, tc_exp, mn_exp, bud_exp)
        obs = obs_flat.reshape(M, E_max, obs_dim)
        mask = mask_flat.reshape(M, E_max, K)

        alive = torch.zeros((M, E_max), dtype=torch.bool, device=dev)
        alive[:, :cur_E] = True
        last_val = torch.zeros((M, E_max), dtype=torch.float32, device=dev)
        ep_success = torch.zeros((M, E_max), dtype=torch.bool, device=dev)
        ep_elapsed_min = torch.zeros((M, E_max), dtype=torch.float32, device=dev)
        ep_score = torch.zeros((M, E_max), dtype=torch.float32, device=dev)
        ep_forced = torch.zeros((M, E_max), dtype=torch.long, device=dev)

        steps_used = max_steps
        for t in range(max_steps):
            alive_buf[t] = alive
            obs_buf[t] = obs
            mask_buf[t] = mask

            act, logp, val = policy.act_and_value(obs, mask)
            act_buf[t] = act
            logp_buf[t] = logp
            val_buf[t] = val

            next_obs_f, next_mask_f, rew_f, term_f, trunc_f, succ_f = env.step(
                act.reshape(-1), alive.reshape(-1)
            )
            rew = rew_f.reshape(M, E_max)
            term = term_f.reshape(M, E_max)
            trunc = trunc_f.reshape(M, E_max)
            succ = succ_f.reshape(M, E_max)
            rew_buf[t] = rew

            finished_now = term | trunc
            if finished_now.any():
                cur_elapsed_min = (env.elapsed / 60.0).reshape(M, E_max)
                cur_score = env.score.reshape(M, E_max)
                ep_success |= succ
                ep_elapsed_min = torch.where(finished_now, cur_elapsed_min, ep_elapsed_min)
                ep_score = torch.where(finished_now, cur_score, ep_score)
                ep_forced = torch.where(
                    finished_now, env.forced_steps.reshape(M, E_max), ep_forced
                )

            next_obs = next_obs_f.reshape(M, E_max, obs_dim)
            next_mask = next_mask_f.reshape(M, E_max, K)
            if trunc.any():
                with torch.no_grad():
                    boot_v = policy.forward_critic(next_obs)
                last_val = torch.where(trunc, boot_v, last_val)

            alive = alive & (~finished_now)
            obs, mask = next_obs, next_mask
            if (t & 7) == 7 or t == max_steps - 1:
                if not alive.any():
                    steps_used = t + 1
                    break

        done_eps += cur_E

        # Record episode outcomes once per update (tiny M x cur_E copy to CPU).
        succ_cpu = ep_success[:, :cur_E].cpu().numpy()
        elap_cpu = ep_elapsed_min[:, :cur_E].cpu().numpy()
        score_cpu = ep_score[:, :cur_E].cpu().numpy()
        forced_cpu = ep_forced[:, :cur_E].cpu().numpy()
        for m in range(M):
            scores_per_job[m].extend(score_cpu[m].tolist())
            forced_eps_per_job[m] += int((forced_cpu[m] > 0).sum())
            for e in range(cur_E):
                if succ_cpu[m, e]:
                    travel_per_job[m].append(float(elap_cpu[m, e]))
                    best = best_per_job[m]
                    if best is None or float(score_cpu[m, e]) > best[0]:
                        best_per_job[m] = (float(score_cpu[m, e]), float(elap_cpu[m, e]))

        # ---- Phase 2: Vectorized per-episode GAE on GPU ----
        T = steps_used
        adv_t = torch.zeros((T, M, E_max), dtype=torch.float32, device=dev)
        next_value = last_val.clone()
        next_adv = torch.zeros((M, E_max), dtype=torch.float32, device=dev)
        for t in range(T - 1, -1, -1):
            a_t = alive_buf[t]
            v_t = val_buf[t]
            delta = rew_buf[t] + gamma * next_value - v_t
            cur_adv = delta + gamma * gae_lambda * next_adv
            adv_t[t] = torch.where(a_t, cur_adv, torch.zeros_like(cur_adv))
            next_adv = torch.where(a_t, cur_adv, next_adv)
            next_value = torch.where(a_t, v_t, next_value)
        ret_t = adv_t + val_buf[:T]

        # ---- Phase 3: Compact per-job batches & PPO-clip update on GPU ----
        # Reshape [T, M, E] -> [M, T*E] and pack valid steps to the left per job.
        N_tot = T * E_max
        valid_flat = alive_buf[:T].permute(1, 0, 2).reshape(M, N_tot)  # [M, N_tot]
        counts = valid_flat.sum(dim=1)  # [M]
        L_max = int(counts.max().item())
        if L_max == 0:
            continue

        # Sort valid steps to the front per job via argsort on valid_flat (descending).
        order = torch.argsort(valid_flat.to(torch.int8), dim=1, descending=True)[:, :L_max]
        step_valid = torch.arange(L_max, device=dev).unsqueeze(0) < counts.unsqueeze(1)  # [M, L_max]
        step_valid_f = step_valid.to(torch.float32)

        def _pack(buf: torch.Tensor) -> torch.Tensor:
            # buf: [T, M, E, ...] -> [M, L_max, ...]
            rest = buf.shape[3:]
            flat = buf[:T].permute(1, 0, 2, *range(3, buf.ndim)).reshape(M, N_tot, *rest)
            idx = order
            for _ in rest:
                idx = idx.unsqueeze(-1)
            return flat.gather(1, idx.expand(M, L_max, *rest))

        b_obs = _pack(obs_buf)
        b_act = _pack(act_buf)
        b_mask = _pack(mask_buf)
        b_old_logp = _pack(logp_buf)
        b_old_val = _pack(val_buf)
        b_adv = _pack(adv_t)
        b_ret = _pack(ret_t)

        # Per-job advantage normalization and return-std critic scaling (exact match to update_policy).
        denom_cnt = counts.to(torch.float32).clamp(min=1.0).unsqueeze(1)
        adv_mean = (b_adv * step_valid_f).sum(dim=1, keepdim=True) / denom_cnt
        adv_var = (((b_adv - adv_mean) * step_valid_f) ** 2).sum(dim=1, keepdim=True) / (
            (counts.to(torch.float32) - 1.0).clamp(min=1.0).unsqueeze(1)
        )
        b_adv = ((b_adv - adv_mean) / (adv_var.sqrt() + 1e-8)) * step_valid_f

        ret_mean = (b_ret * step_valid_f).sum(dim=1, keepdim=True) / denom_cnt
        ret_var = (((b_ret - ret_mean) * step_valid_f) ** 2).sum(dim=1, keepdim=True) / (
            (counts.to(torch.float32) - 1.0).clamp(min=1.0).unsqueeze(1)
        )
        ret_scale = ret_var.sqrt().squeeze(1).clamp(min=1.0)  # [M]

        job_active = counts > 0  # [M] bool (tracks per-job target_kl early stopping)

        for _ in range(update_passes):
            if not job_active.any():
                break
            # Generate independent per-job random permutation over [0..counts[m]-1], padding at tail.
            rand_keys = torch.rand((M, L_max), device=dev)
            rand_keys = rand_keys.masked_fill(~step_valid, 2.0)
            perm = torch.argsort(rand_keys, dim=1)

            for start_i in range(0, L_max, batch_size):
                if not job_active.any():
                    break
                mb_idx = perm[:, start_i : start_i + batch_size]  # [M, mb]
                mb_len = mb_idx.shape[1]
                mb_valid = (
                    torch.arange(start_i, start_i + mb_len, device=dev).unsqueeze(0)
                    < counts.unsqueeze(1)
                )  # [M, mb]
                mb_has_data = mb_valid.any(dim=1) & job_active  # [M]
                if not mb_has_data.any():
                    break

                mb_obs = b_obs.gather(1, mb_idx.unsqueeze(-1).expand(M, mb_len, obs_dim))
                mb_act = b_act.gather(1, mb_idx)
                mb_mask = b_mask.gather(1, mb_idx.unsqueeze(-1).expand(M, mb_len, K))
                mb_old_logp = b_old_logp.gather(1, mb_idx)
                mb_old_val = b_old_val.gather(1, mb_idx)
                mb_adv = b_adv.gather(1, mb_idx)
                mb_ret = b_ret.gather(1, mb_idx)

                v_pred, logp, entropy = policy.evaluate_actions(mb_obs, mb_act, mb_mask)
                log_ratio = logp - mb_old_logp
                ratio = torch.exp(log_ratio)
                surr1 = mb_adv * ratio
                surr2 = mb_adv * torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range)
                mb_vf = mb_valid.to(torch.float32)
                mb_cnt = mb_vf.sum(dim=1).clamp(min=1.0)  # [M]

                policy_loss_m = -(torch.min(surr1, surr2) * mb_vf).sum(dim=1) / mb_cnt

                rs = ret_scale.unsqueeze(1)
                v_clipped = mb_old_val + torch.clamp(
                    v_pred - mb_old_val, -clip_range_vf * rs, clip_range_vf * rs
                )
                vf_unclipped = (v_pred - mb_ret) ** 2
                vf_clipped = (v_clipped - mb_ret) ** 2
                value_loss_m = (
                    0.5 * (torch.max(vf_unclipped, vf_clipped) * mb_vf).sum(dim=1) / mb_cnt
                ) / (ret_scale ** 2)

                ent_m = (entropy * mb_vf).sum(dim=1) / mb_cnt
                loss_m = (policy_loss_m + vf_coef * value_loss_m - ent_coef_val(ent_now) * ent_m)
                total_loss = (loss_m * mb_has_data.to(torch.float32)).sum()

                for p in policy.parameters():
                    p.grad = None
                total_loss.backward()
                _clip_grad_norm_per_model(actor_params, M, max_grad_norm)
                _clip_grad_norm_per_model(critic_params, M, max_grad_norm)
                optimizer.step(mb_has_data)

                if target_kl is not None:
                    with torch.no_grad():
                        kl_m = (((ratio - 1.0) - log_ratio) * mb_vf).sum(dim=1) / mb_cnt
                        job_active = job_active & (~(mb_has_data & (kl_m > 1.5 * target_kl)))

    # ---- Đánh giá greedy: 1 episode tất định cho mỗi job bằng policy đã train ----
    greedy = greedy_rollout_gpu(policy, env, M, E_max, sn_exp, en_exp, tc_exp, mn_exp, bud_exp, max_steps)

    elapsed_batch = time.perf_counter() - t_batch_start
    elapsed_per_job = elapsed_batch / M

    # Optional checkpoint export in pure .safetensors format (zero pickle / zero zip).
    if save_checkpoints_dir is not None or save_checkpoint_paths is not None:
        for m, (start_id, end_id, hhmm) in enumerate(jobs):
            if save_checkpoint_paths is not None:
                target_path = Path(save_checkpoint_paths[m])
            else:
                assert save_checkpoints_dir is not None
                target_path = (
                    Path(save_checkpoints_dir)
                    / (
                        f"{start_id}_{end_id}_{hhmm.replace(':', '')}"
                        + (f"_s{base_seed}" if base_seed else "")
                        + ".safetensors"
                    )
                )
            save_street_policy_safetensors(
                policy.slot_state_dict(m),
                target_path,
                num_edges=gpu_graph.K,
                edge_features=EDGE_FEATURES,
                global_features=GLOBAL_FEATURES,
                hidden_dim=hidden,
                extra_metadata={
                    "start": start_id,
                    "end": end_id,
                    "time": hhmm,
                    "slot": slot_of(minutes_l[m]),
                    "episodes": str(done_eps),
                    "budget_min": f"{budget_s / 60.0:.2f}",
                    "seed": str(base_seed),
                    # Đồ thị đã dùng để train: web phải suy luận trên CÙNG đồ thị này.
                    "dataset": "final" if gpu_graph.has_levels else "stage1_reduced",
                },
            )

    rows: list[dict[str, Any]] = []
    for m, (start_id, end_id, hhmm) in enumerate(jobs):
        minute = minutes_l[m]
        travel = travel_per_job[m]
        scores = scores_per_job[m]
        row: dict[str, Any] = {
            "status": "ok" if travel else "no_success",
            "start": start_id,
            "end": end_id,
            "start_minute": int(minute),
            "slot": slot_of(minute),
            "budget_min": budget_s / 60.0,
            "max_steps": max_steps,
            "direct_min": pair_direct_minutes(graph, start_id, end_id, minute),
            "n_episodes": done_eps,
            "n_success": len(travel),
            "min_min": min(travel) if travel else None,
            "max_min": max(travel) if travel else None,
            "mean_min": float(np.mean(travel)) if travel else None,
            "mean_score": float(np.mean(scores)) if scores else 0.0,
            "elapsed_s": elapsed_per_job,
            "time": hhmm,
            "seed": int(base_seed),
            # Kết quả chính: policy đã train chạy greedy.
            "greedy_success": bool(greedy["success"][m]),
            "greedy_score": float(greedy["score"][m]),
            "greedy_min": float(greedy["elapsed_min"][m]),
            "greedy_n_pois": len(greedy["pois"][m]),
            "greedy_pois": greedy["pois"][m],
            "greedy_forced_steps": int(greedy["forced_steps"][m]),
            # Episode tốt nhất (điểm POI cao nhất, tới B đúng hạn) gặp lúc train.
            "best_score": best_per_job[m][0] if best_per_job[m] else None,
            "best_min": best_per_job[m][1] if best_per_job[m] else None,
            "n_forced_episodes": forced_eps_per_job[m],
        }
        if save_routes:
            row["greedy_route"] = [int(graph.orig_node_idx[n]) for n in greedy["path"][m]]
        if save_times:
            row["travel_times_min"] = travel
        rows.append(row)
    return rows


def ent_coef_val(ent_now: float) -> float:
    return float(ent_now)


def _load_pairwise_index(
    jsonl_path: str | Path = PAIRWISE_JSONL_PATH,
) -> dict[tuple[str, str, str], dict[str, Any]]:
    path = Path(jsonl_path)
    if not path.is_file():
        return {}
    stat = path.stat()
    resolved = str(path.resolve())
    cached = _PAIRWISE_INDEX_CACHE.get(resolved)
    if cached is not None and cached[0] == stat.st_mtime_ns and cached[1] == stat.st_size:
        return cached[2]
    index: dict[tuple[str, str, str], dict[str, Any]] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            start = row.get("start")
            end = row.get("end")
            slot = row.get("slot")
            if not (isinstance(start, str) and isinstance(end, str) and isinstance(slot, str)):
                continue
            key = (start, end, slot)
            if key not in index or (index[key].get("status") != "ok" and row.get("status") == "ok"):
                index[key] = row
    _PAIRWISE_INDEX_CACHE[resolved] = (stat.st_mtime_ns, stat.st_size, index)
    return index


def lookup_pairwise_stats(
    start: str,
    end: str,
    start_minute: int,
    *,
    jsonl_path: str | Path = PAIRWISE_JSONL_PATH,
    fallback_jsonl_path: str | Path | None = PAIRWISE_CKPTS_JSONL_PATH,
) -> dict[str, Any] | None:
    """Look up precomputed Option C pairwise metrics for ``(start, end, slot)``."""
    slot = slot_of(int(start_minute) % 1440)
    row = _load_pairwise_index(jsonl_path).get((start, end, slot))
    if row is None and fallback_jsonl_path is not None:
        row = _load_pairwise_index(fallback_jsonl_path).get((start, end, slot))
    if row is None:
        return None
    return {
        "status": row.get("status"),
        "start": row.get("start"),
        "end": row.get("end"),
        "slot": row.get("slot"),
        "time": row.get("time"),
        "direct_min": row.get("direct_min"),
        "min_min": row.get("min_min"),
        "max_min": row.get("max_min"),
        "mean_min": row.get("mean_min"),
        "mean_score": row.get("mean_score"),
        "n_success": row.get("n_success"),
        "n_episodes": row.get("n_episodes"),
        "greedy_success": row.get("greedy_success"),
        "greedy_score": row.get("greedy_score"),
        "greedy_min": row.get("greedy_min"),
        "greedy_n_pois": row.get("greedy_n_pois"),
        "greedy_forced_steps": row.get("greedy_forced_steps"),
        "best_score": row.get("best_score"),
    }


_FINAL_GRAPH: GraphData | None = None


def final_graph() -> GraphData:
    """Đồ thị data/final dùng chung (nạp một lần) cho suy luận pairwise trên web."""
    global _FINAL_GRAPH
    if _FINAL_GRAPH is None:
        _FINAL_GRAPH = GraphData.load()
    return _FINAL_GRAPH


def checkpoint_dataset(path: str | Path) -> str:
    """Đọc tên đồ thị đã train từ metadata ``.safetensors`` (file cũ không có -> stage1_reduced)."""
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as fh:
        return (fh.metadata() or {}).get("dataset", "stage1_reduced")


class PairwisePPOSolver:
    """Pre-generated Pairwise PPO solver (CPU-only inference from ``.safetensors`` checkpoints)."""

    def __init__(
        self,
        *,
        cache_dir: str | Path = PAIRWISE_CACHE_DIR,
        jsonl_path: str | Path = PAIRWISE_JSONL_PATH,
        allow_train: bool = False,
        episodes: int = 64,
        episodes_per_update: int = 16,
        max_steps: int = PAIR_MAX_STEPS,
        hidden: int = 128,
        num_rollouts: int = 4,
        device: str = "cpu",
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.jsonl_path = Path(jsonl_path)
        self.allow_train = bool(allow_train)
        self.episodes = int(episodes)
        self.episodes_per_update = int(episodes_per_update)
        self.max_steps = int(max_steps)
        self.hidden = int(hidden)
        self.num_rollouts = int(num_rollouts)
        self.device = device

    def _resolve_checkpoint_paths(
        self, start: str, end: str, start_minute: int, budget_min: float
    ) -> tuple[str, Path, Path, list[Path]]:
        slot = slot_of(int(start_minute) % 1440)
        hhmm = SLOT_REP_TIME[slot]
        tag = hhmm.replace(":", "")
        std_st = self.cache_dir / f"{start}_{end}_{tag}.safetensors"
        budget_tag = f"{int(round(budget_min))}m"
        budget_st = self.cache_dir / f"{start}_{end}_{tag}_{budget_tag}.safetensors"
        candidates = [std_st, budget_st]
        return slot, std_st, budget_st, candidates

    def solve_snapshot(
        self,
        request: Any,
        *,
        data: Any,
    ) -> dict[str, Any]:
        """Resolve a pre-generated ``.safetensors`` Pairwise PPO checkpoint and route."""
        from busroute.routing.edge_metaheuristics import StreetBaseSolver, StreetContext
        from busroute.routing.road_graph import NoRoadRouteError

        request.check_cancelled()
        slot0, std0, budget0, cands0 = self._resolve_checkpoint_paths(
            request.start, request.end, request.start_minute, float(request.budget_min)
        )
        found = next((p for p in cands0 if p.is_file()), None)
        if (found is None and self.allow_train) or (
            found is not None and checkpoint_dataset(found) == "final"
        ):
            # Model train trên data/final -> suy luận trên đúng đồ thị đó (không vẽ đường cong
            # stage1 vì số hiệu nút khác nhau).
            context = StreetContext(graph=final_graph(), orig_coords=None, edge_geometries=None)
        else:
            base_parser = StreetPPOSolver(self.cache_dir / "_placeholder.safetensors")
            context = StreetBaseSolver.parse_data(base_parser, data, request)
        graph = context.graph

        budget_s = float(request.budget_min) * 60.0
        if not pair_feasible(graph, request.start, request.end, request.start_minute, budget_s):
            raise NoRoadRouteError(
                f"No feasible road route from {request.start} to {request.end} "
                f"within {request.budget_min:.1f} min"
            )

        slot, std_path, budget_path, candidates = self._resolve_checkpoint_paths(
            request.start, request.end, request.start_minute, float(request.budget_min)
        )
        train_seconds = 0.0
        existing = next((p for p in candidates if p.is_file()), None)
        if existing is not None:
            ckpt_path = existing
            source = "cached"
        elif not self.allow_train:
            row = lookup_pairwise_stats(
                request.start, request.end, request.start_minute, jsonl_path=self.jsonl_path
            )
            stats_note = ""
            if row and row.get("greedy_score") is not None:
                stats_note = (
                    f" Precomputed dataset ({slot}): greedy score {row['greedy_score']:.1f} "
                    f"({row.get('greedy_n_pois', 0)} POIs, {row['greedy_min']:.1f} min)."
                )
            elif row and row.get("status") == "ok":
                stats_note = (
                    f" Precomputed dataset ({slot}): direct {row['direct_min']:.1f} min, "
                    f"min–max {row['min_min']:.1f}–{row['max_min']:.1f} min, "
                    f"avg score {row['mean_score']:.1f}."
                )
            hhmm_rep = SLOT_REP_TIME[slot]
            raise ValueError(
                f"No pre-generated Pairwise PPO checkpoint found at {std_path.name} "
                f"(on-demand GPU training is disabled).{stats_note} "
                f"Generate it offline with: python scripts/ppo_pairwise_gpu_train.py "
                f"--pairs {request.start}:{request.end} --times {hhmm_rep} "
                f"--save-checkpoints checkpoints/pairwise"
            )
        else:
            ckpt_path = std_path if abs(float(request.budget_min) - 120.0) < 1e-6 else budget_path
            source = "trained_on_demand"
            dev = resolve_device(self.device)
            if dev.type == "cuda":
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
            t0 = time.perf_counter()
            gpu_graph = GPUGraphData(graph, dev)
            hhmm = f"{(int(request.start_minute) // 60) % 24:02d}:{int(request.start_minute) % 60:02d}"
            train_pairs_gpu(
                gpu_graph,
                [(request.start, request.end, hhmm)],
                episodes=self.episodes,
                episodes_per_update=self.episodes_per_update,
                budget_s=budget_s,
                max_steps=self.max_steps,
                hidden=self.hidden,
                base_seed=int(request.seed),
                save_checkpoint_paths=[ckpt_path],
                cancelled=request.cancelled,
            )
            train_seconds = round(time.perf_counter() - t0, 2)

        request.check_cancelled()
        loaded_model = load_street_checkpoint(ckpt_path, device="cpu")
        snap = StreetPPOSolver(
            ckpt_path,
            model=loaded_model,
            num_rollouts=self.num_rollouts,
        ).solve_snapshot(request, context=context)

        try:
            rel_ckpt = str(ckpt_path.resolve().relative_to(_REPO_ROOT.resolve())).replace("\\", "/")
        except ValueError:
            rel_ckpt = str(ckpt_path)

        snap["pairwise_stats"] = {
            "slot": slot,
            "source": source,
            "checkpoint": rel_ckpt,
            "train_seconds": train_seconds,
            "episodes": self.episodes if source == "trained_on_demand" else None,
            "jsonl_row": lookup_pairwise_stats(
                request.start, request.end, request.start_minute, jsonl_path=self.jsonl_path
            ),
        }
        return snap
