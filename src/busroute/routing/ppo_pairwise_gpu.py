"""Môi trường, policy và optimizer PPO chạy song song trên GPU (dùng cho ``ppo_gpu_train``).

Toàn bộ đồ thị và ``B`` chuyến chạy song song nằm trong tensor GPU; ``BatchedBusRouteEnv``
cho kết quả y hệt ``BusRouteEnv`` (CPU) từng bước (có test so sánh).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from busroute.graph.ab_estimator import SLOTS
from busroute.routing.ppo_env import (
    DEFAULT_LEVEL_REWARD_PER_KM,
    DEFAULT_WIDTH_M,
    EDGE_FEATURES,
    GLOBAL_FEATURES,
    MAX_WIDTH_NORM_M,
    MINS_TO_SLOT_CHANGE,
    NARROW_WIDTH_M,
    NEXT_SLOT,
    SIZE_LEVELS,
    GraphData,
)
from busroute.routing.ppo_train import PAIR_MAX_STEPS, StreetPPOSolver
from busroute.utils.timeslots import slot_of

SLOT_TO_IDX: dict[str, int] = {s: i for i, s in enumerate(SLOTS)}
_REPO_ROOT = Path(__file__).resolve().parents[3]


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
        # 5 cờ one-hot khung giờ hiện tại (khớp BusRouteEnv).
        glob = torch.cat([glob, F.one_hot(slot, num_classes=g.n_slots).to(torch.float32)], dim=-1)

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


# Số lượt chạy model mỗi yêu cầu trên web: lượt 1 greedy, 15 lượt lấy mẫu, giữ tuyến tốt nhất.
WEB_PPO_ROLLOUTS = 16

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


def solve_with_trained_ppo(
    request: Any,
    *,
    data: Any,
    checkpoint: str | Path | None = None,
    num_rollouts: int = WEB_PPO_ROLLOUTS,
) -> dict[str, Any]:
    """Backend: giải một yêu cầu bằng MỘT model đã train (mặc định ``ppo_training.safetensors``).

    Chạy ``num_rollouts`` lượt (lượt đầu greedy, các lượt sau lấy mẫu theo xác suất của model)
    và trả tuyến có tổng reward cao nhất.

    Model train trên data/final thì suy luận trên data/final (cùng đồ thị lúc train).
    """
    from busroute.routing.edge_metaheuristics import StreetBaseSolver, StreetContext
    from busroute.routing.ppo_gpu_train import TRAINING_CHECKPOINT

    ckpt = Path(checkpoint) if checkpoint else TRAINING_CHECKPOINT
    if not ckpt.is_absolute():
        ckpt = _REPO_ROOT / ckpt
    if not ckpt.is_file():
        raise FileNotFoundError(
            f"PPO model not found: {ckpt}. Train it with: python scripts/ppo_gpu_train.py"
        )
    request.check_cancelled()
    if ckpt.suffix.lower() == ".safetensors" and checkpoint_dataset(ckpt) == "final":
        from busroute.graph.edge_geometry import FINAL_GEOMETRY_FILE, load_edge_geometries

        final_geoms = load_edge_geometries(FINAL_GEOMETRY_FILE) if FINAL_GEOMETRY_FILE.is_file() else None
        context = StreetContext(graph=final_graph(), orig_coords=None, edge_geometries=final_geoms)
    else:
        context = StreetBaseSolver.parse_data(StreetPPOSolver(ckpt), data, request)
    model = load_street_checkpoint(ckpt, device="cpu") if ckpt.suffix.lower() == ".safetensors" else None
    return StreetPPOSolver(ckpt, model=model, num_rollouts=num_rollouts).solve_snapshot(
        request, context=context
    )
