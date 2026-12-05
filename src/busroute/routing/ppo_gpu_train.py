"""Huấn luyện MỘT model PPO chung trên GPU cho mọi (điểm đi, điểm đến, giờ đi, ngân sách).

Khái niệm:
  * EPOCH = chạy song song ``envs`` chuyến trên GPU (mỗi chuyến lấy ngẫu nhiên cặp POI,
    khung giờ, phút trong khung và ngân sách), rồi cập nhật PPO một lần.
  * Model không gắn với cặp điểm nào: quan sát chỉ gồm đặc trưng tương đối (tiến về B,
    tiến về POI, cấp đường, thời gian dư, khung giờ) nên một model dùng được cho mọi cặp.
  * 10% cặp POI được giữ riêng làm tập kiểm tra; cứ ``eval_every`` epoch chạy greedy trên
    tập này, model có điểm kiểm tra tốt nhất được lưu ra ``ppo_training.safetensors``.

Kết quả: một file ``checkpoints/ppo_training.safetensors`` mà backend gọi trực tiếp.
"""

from __future__ import annotations

import csv
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from busroute.graph.ab_estimator import SLOTS
from busroute.routing.ppo_env import (
    EDGE_FEATURES,
    GLOBAL_FEATURES,
    MINS_TO_SLOT_CHANGE,
    NEXT_SLOT,
)
from busroute.routing.ppo_pairwise_gpu import (
    BatchedBusRouteEnv,
    BatchedStreetEdgePolicy,
    GPUGraphData,
    MaskedBatchedAdam,
    _clip_grad_norm_per_model,
    load_street_checkpoint,
    save_street_policy_safetensors,
)
from busroute.utils.timeslots import TIME_SLOTS, to_minutes

_REPO_ROOT = Path(__file__).resolve().parents[3]
TRAINING_CHECKPOINT = _REPO_ROOT / "checkpoints" / "ppo_training.safetensors"
TRAINING_LAST_CHECKPOINT = _REPO_ROOT / "checkpoints" / "ppo_training_last.safetensors"
TRAINING_LOG = _REPO_ROOT / "results" / "ppo_training_log.csv"

# Giờ đại diện của 5 khung giờ, dùng cho tập kiểm tra cố định.
EVAL_TIMES = ("08:00", "11:15", "14:30", "17:45", "20:30")
SAFETY_MARGIN = 1.05


@dataclass
class EpisodeBatch:
    """Các chuyến (đã lọc khả thi) để reset môi trường GPU."""

    start_nodes: np.ndarray
    end_nodes: np.ndarray
    target_cols: np.ndarray
    minutes: np.ndarray
    budgets_s: np.ndarray

    def __len__(self) -> int:
        return len(self.start_nodes)

    def tensors(self, dev: torch.device) -> tuple[torch.Tensor, ...]:
        return (
            torch.as_tensor(self.start_nodes, dtype=torch.long, device=dev),
            torch.as_tensor(self.end_nodes, dtype=torch.long, device=dev),
            torch.as_tensor(self.target_cols, dtype=torch.long, device=dev),
            torch.as_tensor(self.minutes, dtype=torch.long, device=dev),
            torch.as_tensor(self.budgets_s, dtype=torch.float32, device=dev),
        )


class EpisodeSampler:
    """Lấy mẫu chuyến ngẫu nhiên: chia đều 5 khung giờ, phút ngẫu nhiên trong khung, ngân sách ngẫu nhiên."""

    def __init__(self, gpu_graph: GPUGraphData, *, val_frac: float = 0.1, split_seed: int = 12345) -> None:
        g = gpu_graph.graph
        self.gpu_graph = gpu_graph
        self.poi_ids = list(g.poi_ids)
        self.poi_node = g.poi_node.astype(np.int64)
        P = len(self.poi_ids)
        # Ma trận thời gian đi thẳng POI -> POI (giây) theo từng khung giờ.
        u_col = {int(node): i for i, node in enumerate(g._unique_poi_nodes)}
        cols = np.array([u_col[int(n)] for n in self.poi_node], dtype=np.int64)
        self.direct = {
            slot: g.poi_distance_table(slot)[self.poi_node][:, cols].astype(np.float64)
            for slot in SLOTS
        }
        self.target_cols = np.array(
            [gpu_graph.target_node_to_col[int(n)] for n in self.poi_node], dtype=np.int64
        )
        # Chia cặp có hướng (a, b) thành train / kiểm tra cố định.
        pairs = np.array([(a, b) for a in range(P) for b in range(P) if a != b], dtype=np.int64)
        rng = np.random.default_rng(split_seed)
        perm = rng.permutation(len(pairs))
        n_val = int(round(len(pairs) * val_frac))
        self.val_pairs = pairs[perm[:n_val]]
        self.train_pairs = pairs[perm[n_val:]]
        self.slot_windows = []
        for name, (start, end) in TIME_SLOTS.items():
            lo, hi = to_minutes(start), to_minutes(end)
            self.slot_windows.append((name, lo, hi))

    def _direct_eff(self, a: np.ndarray, b: np.ndarray, minutes: np.ndarray) -> np.ndarray:
        """Thời gian đi thẳng có tính lần đổi khung giờ kế tiếp (khớp pair_feasible)."""
        from busroute.utils.timeslots import slot_of

        out = np.empty(len(a), dtype=np.float64)
        for i, (ai, bi, m) in enumerate(zip(a, b, minutes)):
            m = int(m) % 1440
            d = self.direct[slot_of(m)][ai, bi]
            if math.isfinite(d) and SAFETY_MARGIN * d > MINS_TO_SLOT_CHANGE[m] * 60.0:
                d = max(d, self.direct[NEXT_SLOT[m]][ai, bi])
            out[i] = d
        return out

    def _batch(self, a: np.ndarray, b: np.ndarray, minutes: np.ndarray, budgets: np.ndarray) -> EpisodeBatch:
        return EpisodeBatch(
            start_nodes=self.poi_node[a],
            end_nodes=self.poi_node[b],
            target_cols=self.target_cols[b],
            minutes=minutes.astype(np.int64),
            budgets_s=budgets.astype(np.float64),
        )

    def sample(
        self, n: int, rng: np.random.Generator, budget_min: tuple[float, float]
    ) -> EpisodeBatch:
        """Lấy ``n`` chuyến khả thi từ các cặp train."""
        lo_b, hi_b = budget_min
        got_a, got_b, got_m, got_bud = [], [], [], []
        need = n
        while need > 0:
            k = max(need * 2, 64)
            pick = self.train_pairs[rng.integers(len(self.train_pairs), size=k)]
            slot_idx = rng.integers(len(self.slot_windows), size=k)
            minutes = np.array(
                [rng.integers(self.slot_windows[s][1], self.slot_windows[s][2]) for s in slot_idx],
                dtype=np.int64,
            )
            budget = rng.uniform(lo_b, hi_b, size=k) * 60.0
            d = self._direct_eff(pick[:, 0], pick[:, 1], minutes)
            # Ngân sách tối thiểu đủ để đi thẳng (có hệ số an toàn); không vượt trần hi_b.
            need_s = d * SAFETY_MARGIN * 1.1
            budget = np.maximum(budget, need_s)
            ok = np.isfinite(d) & (budget <= hi_b * 60.0 + 1e-6)
            idx = np.flatnonzero(ok)[:need]
            got_a.append(pick[idx, 0])
            got_b.append(pick[idx, 1])
            got_m.append(minutes[idx])
            got_bud.append(budget[idx])
            need -= len(idx)
        return self._batch(
            np.concatenate(got_a), np.concatenate(got_b), np.concatenate(got_m), np.concatenate(got_bud)
        )

    def validation(self, budget_min: float = 120.0) -> EpisodeBatch:
        """Tập kiểm tra cố định: cặp giữ riêng × 5 giờ đại diện × ngân sách 120 phút."""
        a_l, b_l, m_l = [], [], []
        for t in EVAL_TIMES:
            m = to_minutes(t)
            for a, b in self.val_pairs:
                a_l.append(a)
                b_l.append(b)
                m_l.append(m)
        a = np.array(a_l, dtype=np.int64)
        b = np.array(b_l, dtype=np.int64)
        m = np.array(m_l, dtype=np.int64)
        d = self._direct_eff(a, b, m)
        ok = np.isfinite(d) & (SAFETY_MARGIN * d <= budget_min * 60.0)
        return self._batch(a[ok], b[ok], m[ok], np.full(int(ok.sum()), budget_min * 60.0))


@torch.no_grad()
def greedy_evaluate(
    policy: BatchedStreetEdgePolicy,
    env: BatchedBusRouteEnv,
    batch: EpisodeBatch,
    max_steps: int,
) -> dict[str, float]:
    """Chạy greedy (argmax có mask) cho cả tập; điểm thất bại tính 0."""
    dev = env.dev
    obs, mask = env.reset(*batch.tensors(dev))
    n = len(batch)
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    success = torch.zeros(n, dtype=torch.bool, device=dev)
    for _ in range(max_steps):
        logits = policy.forward_actor(obs.unsqueeze(0)).squeeze(0)
        act = logits.masked_fill(~mask, torch.finfo(logits.dtype).min).argmax(dim=-1)
        obs, mask, _, term, trunc, succ = env.step(act, alive)
        success |= succ
        alive = alive & ~(term | trunc)
        if not alive.any():
            break
    clean = success & (env.forced_steps == 0)
    score = torch.where(success, env.score, torch.zeros_like(env.score))
    return {
        "val_score": float(score.mean().item()),
        "val_success": float(success.float().mean().item()),
        "val_clean_success": float(clean.float().mean().item()),
        "val_pois": float(env.collected.sum(dim=-1).float().mean().item()),
        "val_minutes": float((env.elapsed[success] / 60.0).mean().item()) if success.any() else 0.0,
    }


def _save(policy: BatchedStreetEdgePolicy, path: Path, gpu_graph: GPUGraphData, hidden: int, meta: dict[str, Any]) -> None:
    save_street_policy_safetensors(
        policy.slot_state_dict(0),
        path,
        num_edges=gpu_graph.K,
        edge_features=EDGE_FEATURES,
        global_features=GLOBAL_FEATURES,
        hidden_dim=hidden,
        extra_metadata={
            "mode": "generalist",
            "dataset": "final" if gpu_graph.has_levels else "stage1_reduced",
            **{k: str(v) for k, v in meta.items()},
        },
    )


def _read_meta(path: Path) -> dict[str, str]:
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as fh:
        return dict(fh.metadata() or {})


def train_general_gpu(
    gpu_graph: GPUGraphData,
    *,
    epochs: int = 1024,
    envs: int = 512,
    max_steps: int = 1024,
    budget_min: tuple[float, float] = (30.0, 240.0),
    curriculum_epochs: int = 200,
    curriculum_budget_min: tuple[float, float] = (30.0, 90.0),
    update_passes: int = 6,
    minibatch: int = 4096,
    learning_rate: float = 3e-4,
    min_learning_rate: float = 3e-5,
    gamma: float = 0.998,
    gae_lambda: float = 0.95,
    clip_range: float = 0.2,
    clip_range_vf: float = 0.2,
    ent_coef: float = 0.02,
    min_ent_coef: float = 0.005,
    vf_coef: float = 0.5,
    max_grad_norm: float = 0.5,
    target_kl: float | None = 0.03,
    hidden: int = 256,
    seed: int = 0,
    eval_every: int = 32,
    patience_evals: int = 10,
    checkpoint: Path = TRAINING_CHECKPOINT,
    last_checkpoint: Path = TRAINING_LAST_CHECKPOINT,
    log_path: Path = TRAINING_LOG,
    resume: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Train một model PPO chung trên GPU; lưu model tốt nhất (theo tập kiểm tra) ra ``checkpoint``."""
    dev = gpu_graph.device
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    sampler = EpisodeSampler(gpu_graph)
    val_batch = sampler.validation()
    log(
        f"train pairs={len(sampler.train_pairs)} val pairs={len(sampler.val_pairs)} "
        f"val episodes={len(val_batch)} device={dev}"
    )

    policy = BatchedStreetEdgePolicy(
        1, gpu_graph.K, edge_features=EDGE_FEATURES, global_features=GLOBAL_FEATURES,
        hidden_dim=hidden, seeds=[seed],
    ).to(dev)
    start_epoch = 1
    best_val = -math.inf
    evals_since_best = 0
    if resume and Path(last_checkpoint).is_file():
        meta = _read_meta(Path(last_checkpoint))
        policy.load_from_sb3(load_street_checkpoint(last_checkpoint, device="cpu").policy)
        start_epoch = int(meta.get("epoch", "0")) + 1
        best_val = float(meta.get("best_val_score", "-inf"))
        log(f"resume from {last_checkpoint} at epoch {start_epoch} (best val {best_val:.2f})")

    actor_params = policy.actor_parameters()
    critic_params = policy.critic_parameters()
    optimizer = MaskedBatchedAdam(list(policy.parameters()), 1, lr=learning_rate, eps=1e-5)
    env = BatchedBusRouteEnv(
        gpu_graph, envs, max_episode_steps=max_steps, revisit_penalty=0.05, u_turn_penalty=0.15, gamma=gamma,
    )
    val_env = BatchedBusRouteEnv(
        gpu_graph, len(val_batch), max_episode_steps=max_steps, revisit_penalty=0.05, u_turn_penalty=0.15, gamma=gamma,
    )

    obs_dim, K = env.obs_dim, gpu_graph.K
    obs_buf = torch.empty((max_steps, envs, obs_dim), dtype=torch.float32, device=dev)
    act_buf = torch.empty((max_steps, envs), dtype=torch.long, device=dev)
    mask_buf = torch.empty((max_steps, envs, K), dtype=torch.bool, device=dev)
    logp_buf = torch.empty((max_steps, envs), dtype=torch.float32, device=dev)
    val_buf = torch.empty((max_steps, envs), dtype=torch.float32, device=dev)
    rew_buf = torch.empty((max_steps, envs), dtype=torch.float32, device=dev)
    alive_buf = torch.empty((max_steps, envs), dtype=torch.bool, device=dev)

    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    new_log = not (resume and log_path.exists())
    log_fh = log_path.open("w" if new_log else "a", newline="", encoding="utf-8")
    writer = csv.writer(log_fh)
    if new_log:
        writer.writerow(
            ["epoch", "steps", "mean_return", "mean_score", "success", "forced_eps", "entropy",
             "approx_kl", "lr", "val_score", "val_success", "val_clean_success", "val_pois", "seconds"]
        )
    t_start = time.perf_counter()
    total_steps = 0
    result: dict[str, Any] = {}

    def lerp(a: float, b: float, epoch: int) -> float:
        return a + (b - a) * (epoch - 1) / max(epochs - 1, 1)

    for epoch in range(start_epoch, epochs + 1):
        t_ep = time.perf_counter()
        lr_now = lerp(learning_rate, min_learning_rate, epoch)
        optimizer.lr = lr_now
        ent_now = lerp(ent_coef, min_ent_coef, epoch)
        b_range = curriculum_budget_min if epoch <= curriculum_epochs else budget_min
        batch = sampler.sample(envs, rng, b_range)

        # ---- Rollout: envs chuyến song song ----
        obs, mask = env.reset(*batch.tensors(dev))
        alive = torch.ones(envs, dtype=torch.bool, device=dev)
        last_val = torch.zeros(envs, dtype=torch.float32, device=dev)
        ep_ret = torch.zeros(envs, dtype=torch.float32, device=dev)
        ep_succ = torch.zeros(envs, dtype=torch.bool, device=dev)
        steps_used = max_steps
        for t in range(max_steps):
            alive_buf[t] = alive
            obs_buf[t] = obs
            mask_buf[t] = mask
            act, logp, val = policy.act_and_value(obs.unsqueeze(0), mask.unsqueeze(0))
            act, logp, val = act.squeeze(0), logp.squeeze(0), val.squeeze(0)
            act_buf[t] = act
            logp_buf[t] = logp
            val_buf[t] = val
            obs, mask, rew, term, trunc, succ = env.step(act, alive)
            rew_buf[t] = rew
            ep_ret += rew
            ep_succ |= succ
            if trunc.any():
                with torch.no_grad():
                    boot_v = policy.forward_critic(obs.unsqueeze(0)).squeeze(0)
                last_val = torch.where(trunc, boot_v, last_val)
            alive = alive & ~(term | trunc)
            if (t & 7) == 7 and not alive.any():
                steps_used = t + 1
                break

        # ---- GAE ----
        T = steps_used
        adv = torch.zeros((T, envs), dtype=torch.float32, device=dev)
        next_value = last_val.clone()
        next_adv = torch.zeros(envs, dtype=torch.float32, device=dev)
        for t in range(T - 1, -1, -1):
            a_t = alive_buf[t]
            v_t = val_buf[t]
            delta = rew_buf[t] + gamma * next_value - v_t
            cur_adv = delta + gamma * gae_lambda * next_adv
            adv[t] = torch.where(a_t, cur_adv, torch.zeros_like(cur_adv))
            next_adv = torch.where(a_t, cur_adv, next_adv)
            next_value = torch.where(a_t, v_t, next_value)
        ret = adv + val_buf[:T]

        valid = alive_buf[:T].reshape(-1)
        b_obs = obs_buf[:T].reshape(-1, obs_dim)[valid]
        b_act = act_buf[:T].reshape(-1)[valid]
        b_mask = mask_buf[:T].reshape(-1, K)[valid]
        b_logp = logp_buf[:T].reshape(-1)[valid]
        b_val = val_buf[:T].reshape(-1)[valid]
        b_adv = adv.reshape(-1)[valid]
        b_ret = ret.reshape(-1)[valid]
        n = int(b_adv.numel())
        total_steps += n
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        ret_scale = float(b_ret.std().clamp(min=1.0).item())

        # ---- PPO-clip ----
        approx_kl = 0.0
        ent_sum, ent_cnt = 0.0, 0
        stop = False
        for _ in range(update_passes):
            perm = torch.randperm(n, device=dev)
            for i in range(0, n, minibatch):
                idx = perm[i : i + minibatch]
                v_pred, logp, entropy = policy.evaluate_actions(
                    b_obs[idx].unsqueeze(0), b_act[idx].unsqueeze(0), b_mask[idx].unsqueeze(0)
                )
                v_pred, logp, entropy = v_pred.squeeze(0), logp.squeeze(0), entropy.squeeze(0)
                log_ratio = logp - b_logp[idx]
                ratio = torch.exp(log_ratio)
                mb_adv = b_adv[idx]
                pi_loss = -torch.min(
                    mb_adv * ratio, mb_adv * torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range)
                ).mean()
                old_v = b_val[idx]
                v_clip = old_v + torch.clamp(v_pred - old_v, -clip_range_vf * ret_scale, clip_range_vf * ret_scale)
                v_loss = 0.5 * torch.max((v_pred - b_ret[idx]) ** 2, (v_clip - b_ret[idx]) ** 2).mean()
                v_loss = v_loss / (ret_scale**2)
                ent = entropy.mean()
                loss = pi_loss + vf_coef * v_loss - ent_now * ent
                for p in policy.parameters():
                    p.grad = None
                loss.backward()
                _clip_grad_norm_per_model(actor_params, 1, max_grad_norm)
                _clip_grad_norm_per_model(critic_params, 1, max_grad_norm)
                optimizer.step(torch.ones(1, dtype=torch.bool, device=dev))
                with torch.no_grad():
                    approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                ent_sum += float(ent.item())
                ent_cnt += 1
                if target_kl is not None and approx_kl > 1.5 * target_kl:
                    stop = True
                    break
            if stop:
                break

        # ---- Đánh giá và lưu ----
        val_metrics: dict[str, float] = {}
        if epoch % eval_every == 0 or epoch == epochs:
            val_metrics = greedy_evaluate(policy, val_env, val_batch, max_steps)
            improved = val_metrics["val_score"] > best_val
            if improved:
                best_val = val_metrics["val_score"]
                evals_since_best = 0
                _save(policy, Path(checkpoint), gpu_graph, hidden,
                      {"epoch": epoch, "best_val_score": f"{best_val:.4f}", **val_metrics})
            else:
                evals_since_best += 1
            _save(policy, Path(last_checkpoint), gpu_graph, hidden,
                  {"epoch": epoch, "best_val_score": f"{best_val:.4f}"})

        sec = time.perf_counter() - t_ep
        mean_score = float(env.score.mean().item())
        forced_eps = float((env.forced_steps > 0).float().mean().item())
        writer.writerow(
            [epoch, n, f"{float(ep_ret.mean().item()):.4f}", f"{mean_score:.4f}",
             f"{float(ep_succ.float().mean().item()):.4f}", f"{forced_eps:.4f}",
             f"{ent_sum / max(ent_cnt, 1):.4f}", f"{approx_kl:.5f}", f"{lr_now:.2e}",
             *(f"{val_metrics[k]:.4f}" if val_metrics else "" for k in
               ("val_score", "val_success", "val_clean_success", "val_pois")),
             f"{sec:.2f}"]
        )
        log_fh.flush()
        elapsed_h = (time.perf_counter() - t_start) / 3600.0
        eta_h = elapsed_h / max(epoch - start_epoch + 1, 1) * (epochs - epoch)
        msg = (
            f"epoch {epoch}/{epochs} steps={n} score={mean_score:.1f} "
            f"success={float(ep_succ.float().mean().item()):.2f} kl={approx_kl:.4f} "
            f"{sec:.1f}s/epoch ETA {eta_h:.2f}h"
        )
        if val_metrics:
            msg += (
                f" | VAL score={val_metrics['val_score']:.1f} success={val_metrics['val_success']:.2f} "
                f"clean={val_metrics['val_clean_success']:.2f} best={best_val:.1f}"
            )
        log(msg)
        result = {"epoch": epoch, "best_val_score": best_val, **val_metrics}
        if patience_evals and evals_since_best >= patience_evals:
            log(f"early stop: {patience_evals} evaluations without improvement")
            break

    log_fh.close()
    result["total_steps"] = total_steps
    result["checkpoint"] = str(checkpoint)
    return result
