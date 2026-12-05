"""Huấn luyện PPO THEO EPISODE (thu cả lô episode rồi mới học một lượt) + đánh giá.

Phân cấp (từ lớn tới nhỏ):  EPOCH  >  EPISODE  >  STEP.

  * STEP    : một quyết định chọn cạnh (đơn vị nhỏ nhất, có reward).
  * EPISODE : một chuyến POI A -> POI B trọn vẹn, gồm nhiều step.
  * EPOCH   : một vòng huấn luyện, gồm nhiều episode; cuối epoch mạng được học một lượt.

Mỗi EPOCH gồm đúng ba pha:

  1. THU THẬP: cho agent chạy ``episodes_per_epoch`` episode TRỌN VẸN (mỗi episode là
     một chuyến A -> B gồm nhiều step). Trong pha này mạng KHÔNG được cập nhật; chính
     sách giữ nguyên để dữ liệu nhất quán. Mỗi step lưu: quan sát, hành động, mask,
     log-xác-suất lúc chọn, value dự đoán, phần thưởng.
  2. TÍNH LỢI THẾ: với từng episode, đi NGƯỢC từ step cuối về step đầu để tính return
     và lợi thế GAE. Nhờ vậy điểm POI nhận ở cuối chuyến được "chia công" cho các
     quyết định trước đó.
  3. HỌC MỘT LƯỢT: gộp toàn bộ step của cả lô, xáo trộn, chia minibatch và tối ưu
     ``update_passes`` lượt duyệt qua lô theo hàm mục tiêu PPO-clip (không cho chính sách
     đổi quá xa chính sách đã dùng để thu dữ liệu). Xong thì bỏ lô, quay lại pha 1.

Mạng chính sách/giá trị là của sb3-contrib (``MaskablePPO.policy``) nên vẫn lưu/nạp và
``predict`` như SB3; phần vòng lặp thu-thập/GAE/cập nhật được viết tường minh ở đây.
"""

from __future__ import annotations

import json
import math
import time
import zlib
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import DummyVecEnv

from busroute.graph.ab_estimator import PARAMS_FILE, SLOTS
from busroute.routing.base import RoadDatasetSpec, RouteRequest, format_minute_hhmm
from busroute.routing.edge_metaheuristics import (
    EdgeWalk,
    StreetACOSolver,
    StreetBaseSolver,
    StreetContext,
)
from busroute.routing.ppo_env import (
    GLOBAL_FEATURES,
    REDUCED_DIR,
    BusRouteEnv,
    GraphData,
    infer_edge_features,
)
from busroute.routing.ppo_policies import StreetEdgePolicy, sample_masked_action
from busroute.routing.road_dijkstra import road_widths
from busroute.routing.road_graph import NoRoadRouteError
from busroute.utils.timeslots import slot_of

CHECKPOINT = Path(__file__).resolve().parents[3] / "checkpoints" / "ppo_reduced.zip"
CHECKPOINT_FULL = Path(__file__).resolve().parents[3] / "checkpoints" / "ppo_full.zip"


def run_episode(
    env: BusRouteEnv,
    policy: Any,
    seed: int | None = None,
    verbose: bool = False,
    log: Callable[[str], None] = print,
    options: dict[str, Any] | None = None,
    deterministic: bool = False,
) -> dict[str, Any]:
    """Chạy MỘT episode trọn vẹn với chính sách hiện tại và trả về toàn bộ quỹ đạo.

    Không cập nhật mạng ở đây. Kết thúc episode có hai loại:
      * ``terminated``: tới B (hoặc quá hạn) -> không còn tương lai, value kế tiếp = 0;
      * ``truncated``: hết số step tối đa -> episode bị cắt giữa chừng, nên khi tính
        return phải "mồi" (bootstrap) bằng value của trạng thái cuối.

    Args:
        env: Môi trường ``BusRouteEnv`` để chạy chuyến xe.
        policy: Chính sách actor-critic (``MaskablePPO.policy``) có ``forward`` và
            ``predict_values``.
        seed: Seed tùy chọn cho ``env.reset()`` để tái lập kịch bản A -> B.
        verbose: Nếu ``True``, in từng step (nút, tên đường, bề rộng, phần thưởng).
        log: Hàm ghi log nhận một chuỗi (mặc định ``print``).
        options: Tùy chọn ghi đè cho ``env.reset`` (``start``, ``end``, ``start_minute``,
            ``budget_s``) để cố định kịch bản, dùng cho huấn luyện theo từng cặp.

    Returns:
        Dictionary chứa danh sách ``obs``, ``act``, ``mask``, ``logp``, ``value``,
        ``reward``, cùng ``last_value`` (giá trị mồi) và ``info`` tổng kết episode.
    """
    obs, reset_info = env.reset(seed=seed, options=options)
    if verbose:
        log(
            f"  [start] {reset_info['start_name']} -> {reset_info['end_name']} "
            f"(budget={reset_info['budget_min']:.1f} min)"
        )
    traj: dict[str, Any] = {k: [] for k in ("obs", "act", "mask", "logp", "value", "reward")}
    done = truncated = False
    info: dict[str, Any] = {}
    while not done:
        mask = env.action_masks()
        with torch.no_grad():
            tensor = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            action, value, logp = policy(
                tensor, deterministic=deterministic, action_masks=mask[None]
            )
        a = int(action.item())
        next_obs, reward, terminated, truncated, info = env.step(a)
        if verbose:
            w_str = (
                f"{info['width_m']:.1f}m{' [NARROW]' if info['narrow'] else ''}"
                if info["width_m"] is not None
                else "unknown"
            )
            log(
                f"    step {info['step']:4d}: {info['from_label']} -> {info['to_label']} | "
                f"road={info['road_name']} ({info['length_m']:.0f}m, w={w_str}) | "
                f"dt={info['dt_s']:.1f}s | r={reward:+.3f} "
                f"(poi={info['gained_score']:+.2f}, width={info['width_reward']:+.3f}) | "
                f"{info['elapsed_min']:.1f}/{info['budget_min']:.1f}m | "
                f"act={a} ({info['valid_actions']}/{info['degree']} valid)"
            )
        for k, v in zip(traj, (obs, a, mask, logp.item(), value.item(), reward)):
            traj[k].append(v)
        obs, done = next_obs, terminated or truncated
    # Giá trị mồi: chỉ khác 0 khi episode bị cắt (truncated), không phải kết thúc thật.
    last_value = 0.0
    if truncated:
        with torch.no_grad():
            last_value = policy.predict_values(
                torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            ).item()
    traj["last_value"] = last_value
    traj["info"] = {**info, "steps": len(traj["reward"]), "return": float(sum(traj["reward"]))}
    return traj


def compute_gae(
    rewards: Sequence[float],
    values: Sequence[float],
    last_value: float,
    gamma: float,
    lam: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Tính lợi thế GAE và return mục tiêu cho MỘT episode, duyệt ngược từ step cuối.

    Công thức:
      ``delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)``
      ``A_t     = delta_t + gamma * lam * A_{t+1}``
      ``return_t = A_t + V(s_t)``

    Args:
        rewards: Chuỗi phần thưởng tại từng step của episode.
        values: Chuỗi giá trị dự đoán ``V(s_t)`` tại từng step.
        last_value: Giá trị mồi ``V(s_T)`` nếu bị cắt, hoặc ``0.0`` nếu kết thúc thật.
        gamma: Hệ số chiết khấu tương lai trong khoảng ``[0, 1]``.
        lam: Tham số GAE lambda điều chỉnh cân bằng bias/variance.

    Returns:
        Bộ ``(advantages, returns)`` đều là mảng ``float32`` cùng độ dài ``rewards``.
    """
    n = len(rewards)
    adv = np.zeros(n, dtype=np.float32)
    next_value, next_adv = last_value, 0.0
    for t in reversed(range(n)):
        delta = rewards[t] + gamma * next_value - values[t]
        next_adv = delta + gamma * lam * next_adv
        adv[t] = next_adv
        next_value = values[t]
    return adv, adv + np.asarray(values, dtype=np.float32)


def update_policy(
    model: MaskablePPO,
    batch: dict[str, np.ndarray],
    update_passes: int,
    batch_size: int,
    clip_range: float,
    ent_coef: float,
    vf_coef: float,
    max_grad_norm: float,
    *,
    clip_range_vf: float = 0.2,
    target_kl: float | None = 0.03,
) -> dict[str, float]:
    """Pha 3: học MỘT LƯỢT trên toàn bộ lô episode bằng hàm mục tiêu PPO-clip.

    Tách riêng cắt chuẩn gradient cho actor và critic, đồng thời chuẩn hóa loss critic
    theo phương sai return để tránh gradient critic lớn làm nghẹt cập nhật policy.
    """
    policy = model.policy
    dev = next(policy.parameters()).device  # lô dữ liệu theo thiết bị của mạng (CPU hoặc CUDA)
    obs = torch.as_tensor(batch["obs"], dtype=torch.float32, device=dev)
    act = torch.as_tensor(batch["act"], dtype=torch.long, device=dev)
    masks = torch.as_tensor(batch["mask"], dtype=torch.bool, device=dev)
    old_logp = torch.as_tensor(batch["logp"], dtype=torch.float32, device=dev)
    adv = torch.as_tensor(batch["adv"], dtype=torch.float32, device=dev)
    ret = torch.as_tensor(batch["ret"], dtype=torch.float32, device=dev)
    old_val = (
        torch.as_tensor(batch["val"], dtype=torch.float32, device=dev)
        if "val" in batch
        else None
    )
    # Chuẩn hoá lợi thế trên cả lô để thang đo ổn định.
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    ret_scale = max(float(ret.std().item()), 1.0)

    if hasattr(policy, "actor_parameters") and hasattr(policy, "critic_parameters"):
        actor_params = [p for p in policy.actor_parameters() if p.requires_grad]
        critic_params = [p for p in policy.critic_parameters() if p.requires_grad]
    else:
        actor_params = [
            p
            for name, p in policy.named_parameters()
            if p.requires_grad and ("policy" in name or "action" in name)
        ]
        critic_params = [
            p
            for name, p in policy.named_parameters()
            if p.requires_grad and ("value" in name)
        ]
    seen_ids = {id(p) for p in (*actor_params, *critic_params)}
    other_params = [
        p for p in policy.parameters() if p.requires_grad and id(p) not in seen_ids
    ]

    n = len(act)
    stats: dict[str, float] = {
        "policy_loss": 0.0,
        "value_loss": 0.0,
        "approx_kl": 0.0,
        "entropy": 0.0,
    }
    stop_early = False
    for _ in range(update_passes):
        if stop_early:
            break
        for idx in torch.randperm(n, device=dev).split(batch_size):
            value, logp, entropy = policy.evaluate_actions(
                obs[idx], act[idx], action_masks=masks[idx]
            )
            log_ratio = logp - old_logp[idx]
            ratio = torch.exp(log_ratio)
            surrogate = torch.min(
                adv[idx] * ratio,
                adv[idx] * torch.clamp(ratio, 1 - clip_range, 1 + clip_range),
            )
            policy_loss = -surrogate.mean()

            v_flat = value.flatten()
            if old_val is not None:
                v_clipped = old_val[idx] + torch.clamp(
                    v_flat - old_val[idx],
                    -clip_range_vf * ret_scale,
                    clip_range_vf * ret_scale,
                )
                vf_unclipped = (v_flat - ret[idx]) ** 2
                vf_clipped_sq = (v_clipped - ret[idx]) ** 2
                value_loss = (
                    0.5 * torch.max(vf_unclipped, vf_clipped_sq).mean() / (ret_scale**2)
                )
            else:
                value_loss = 0.5 * ((v_flat - ret[idx]) ** 2).mean() / (ret_scale**2)

            ent_mean = entropy.mean()
            loss = policy_loss + vf_coef * value_loss - ent_coef * ent_mean
            policy.optimizer.zero_grad()
            loss.backward()
            if actor_params:
                torch.nn.utils.clip_grad_norm_(actor_params, max_grad_norm)
            if critic_params:
                torch.nn.utils.clip_grad_norm_(critic_params, max_grad_norm)
            if other_params:
                torch.nn.utils.clip_grad_norm_(other_params, max_grad_norm)
            policy.optimizer.step()

            with torch.no_grad():
                approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
            stats = {
                "policy_loss": float(policy_loss.item()),
                "value_loss": float(value_loss.item()),
                "approx_kl": approx_kl,
                "entropy": float(ent_mean.item()),
            }
            if target_kl is not None and approx_kl > 1.5 * target_kl:
                stop_early = True
                break
    return stats


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    """Chọn thiết bị học: ``auto`` = CUDA nếu có, ngược lại CPU.

    Chỉ pha cập nhật PPO chạy trên thiết bị này; pha thu thập episode luôn ở CPU
    (môi trường bị giới hạn bởi CPU và suy luận từng step với batch 1 chậm hơn trên GPU).
    """
    if isinstance(device, torch.device):
        return device
    name = str(device).lower()
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(name)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda được yêu cầu nhưng torch.cuda.is_available() là False")
    return dev


def _build_model(
    graph: GraphData,
    env: BusRouteEnv,
    env_kwargs: dict[str, Any],
    *,
    hidden: int,
    learning_rate: float,
    seed: int,
    device: torch.device,
) -> MaskablePPO:
    """Tạo ``MaskablePPO`` với ``StreetEdgePolicy`` bất biến hoán vị trên ``device``."""
    return MaskablePPO(
        StreetEdgePolicy,
        DummyVecEnv([lambda: BusRouteEnv(graph, **env_kwargs)]),
        learning_rate=learning_rate,
        policy_kwargs={
            "hidden_dim": hidden,
            "edge_features": env.edge_features,
            "global_features": GLOBAL_FEATURES,
        },
        seed=seed,
        device=device,
    )


def _rollout_policy_for(
    model: MaskablePPO,
    graph: GraphData,
    env: BusRouteEnv,
    env_kwargs: dict[str, Any],
    *,
    hidden: int,
    learning_rate: float,
    seed: int,
) -> Any:
    """Bản sao CPU của chính sách để thu thập episode; trên CPU dùng luôn ``model.policy``."""
    if next(model.policy.parameters()).device.type == "cpu":
        return model.policy
    cpu_model = _build_model(
        graph,
        env,
        env_kwargs,
        hidden=hidden,
        learning_rate=learning_rate,
        seed=seed,
        device=torch.device("cpu"),
    )
    cpu_model.policy.load_state_dict(model.policy.state_dict())
    return cpu_model.policy


def _sync_rollout_policy(model: MaskablePPO, rollout_policy: Any) -> None:
    """Chép trọng số vừa học (GPU) sang bản CPU dùng để thu thập; no-op khi cùng một mạng."""
    if rollout_policy is not model.policy:
        rollout_policy.load_state_dict(model.policy.state_dict())


def _episodes_to_batch(
    episodes: Sequence[dict[str, Any]], gamma: float, gae_lambda: float
) -> dict[str, np.ndarray]:
    """Pha 2: GAE cho từng episode rồi gộp cả lô thành một dict mảng."""
    parts: dict[str, list[np.ndarray]] = {
        k: [] for k in ("obs", "act", "mask", "logp", "adv", "ret", "val")
    }
    for ep in episodes:
        adv, ret = compute_gae(ep["reward"], ep["value"], ep["last_value"], gamma, gae_lambda)
        for k, v in (
            ("obs", ep["obs"]),
            ("act", ep["act"]),
            ("mask", ep["mask"]),
            ("logp", ep["logp"]),
            ("adv", adv),
            ("ret", ret),
            ("val", ep["value"]),
        ):
            parts[k].append(np.asarray(v))
    return {k: np.concatenate(v) for k, v in parts.items()}


def train(
    graph: GraphData,
    epochs: int = 100,
    episodes_per_epoch: int = 16,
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
    seed: int = 0,
    checkpoint: Path | None = CHECKPOINT,
    verbose: bool = False,
    log: Callable[[str], None] = print,
    device: str | torch.device = "auto",
    **env_kwargs: Any,
) -> MaskablePPO:
    """Huấn luyện PPO theo phân cấp epoch > episode > step với kiến trúc bất biến hoán vị.

    ``device`` chỉ áp dụng cho pha cập nhật (xem ``resolve_device``); episode luôn chạy trên CPU.
    """
    for slot in SLOTS:
        graph.poi_distance_table(slot)
    dev = resolve_device(device)
    train_env_kwargs = dict(env_kwargs)
    train_env_kwargs.setdefault("revisit_penalty", 0.05)
    train_env_kwargs.setdefault("u_turn_penalty", 0.15)
    env = BusRouteEnv(graph, **train_env_kwargs)
    # MaskablePPO dùng kiến trúc StreetEdgePolicy bất biến thứ tự cạnh.
    model = _build_model(
        graph,
        env,
        train_env_kwargs,
        hidden=hidden,
        learning_rate=learning_rate,
        seed=seed,
        device=dev,
    )
    rollout_policy = _rollout_policy_for(
        model, graph, env, train_env_kwargs, hidden=hidden, learning_rate=learning_rate, seed=seed
    )
    rng = np.random.default_rng(seed)
    total_steps = 0
    ent_floor = min(float(min_ent_coef), float(ent_coef))
    for epoch in range(1, epochs + 1):
        log(f"=== EPOCH {epoch}/{epochs} ===")
        progress = (epoch - 1) / max(epochs, 1)
        lr_now = learning_rate * (1.0 - 0.9 * progress)
        ent_now = ent_coef + (ent_floor - ent_coef) * progress
        for group in model.policy.optimizer.param_groups:
            group["lr"] = lr_now

        # ---- Pha 1: thu thập các episode trọn vẹn (mạng đứng yên) ----
        episodes = []
        for k in range(1, episodes_per_epoch + 1):
            ep = run_episode(
                env,
                rollout_policy,
                seed=int(rng.integers(2**31)),
                verbose=verbose,
                log=log,
            )
            episodes.append(ep)
            i = ep["info"]
            log(
                f"  episode {k}/{episodes_per_epoch}: {i['start_name']} -> {i['end_name']}  "
                f"steps={i['steps']}  return={i['return']:+.2f}  poi_score={i['score']:.2f} "
                f"({i['pois']} POIs)  narrow={i['narrow_m']:.0f}m  "
                f"{i['elapsed_min']:.0f}/{i['budget_min']:.0f} min  "
                f"{'reached B' if i['success'] else 'FAILED'}"
            )
        # ---- Pha 2: GAE cho từng episode rồi gộp thành một lô ----
        batch = _episodes_to_batch(episodes, gamma, gae_lambda)
        total_steps += len(batch["act"])
        # ---- Pha 3: học một lượt trên cả lô ----
        stats = update_policy(
            model,
            batch,
            update_passes,
            batch_size,
            clip_range,
            ent_now,
            vf_coef,
            max_grad_norm,
            clip_range_vf=clip_range_vf,
            target_kl=target_kl,
        )
        _sync_rollout_policy(model, rollout_policy)
        log(
            f"  -> learn: {len(episodes)} episodes, {len(batch['act'])} steps (total {total_steps}) | "
            f"mean poi_score={np.mean([e['info']['score'] for e in episodes]):.2f} "
            f"success={np.mean([e['info']['success'] for e in episodes]):.2f} "
            f"pi_loss={stats['policy_loss']:.3f} value_loss={stats['value_loss']:.3f} "
            f"kl={stats['approx_kl']:.4f} ent={stats['entropy']:.3f}"
        )
    if dev.type != "cpu":
        model.policy.to("cpu")  # checkpoint luôn nạp được bằng device="cpu"
    if checkpoint is not None:
        ckpt_p = Path(checkpoint)
        ckpt_p.parent.mkdir(parents=True, exist_ok=True)
        if ckpt_p.suffix.lower() == ".safetensors":
            from busroute.routing.ppo_env import EDGE_FEATURES
            from busroute.routing.ppo_pairwise_gpu import save_street_policy_safetensors

            save_street_policy_safetensors(
                model.policy.state_dict(),
                ckpt_p,
                num_edges=graph.max_degree,
                edge_features=getattr(model.policy, "edge_features", EDGE_FEATURES),
                global_features=getattr(model.policy, "global_features", GLOBAL_FEATURES),
                hidden_dim=getattr(model.policy, "hidden_dim", hidden),
                extra_metadata={
                    "start": start,
                    "end": end,
                    "slot": slot_of(start_minute),
                    "episodes": str(done_eps),
                },
            )
        else:
            model.save(ckpt_p)
    return model


PAIR_BUDGET_S = 7200.0  # ngân sách cố định 2 giờ cho huấn luyện theo cặp
PAIR_EPISODES = 1024
PAIR_MAX_STEPS = 512


def pair_direct_minutes(graph: GraphData, start: str, end: str, start_minute: int) -> float:
    """Thời gian đi thẳng ngắn nhất (phút) A -> B theo khung giờ xuất phát; ``inf`` nếu không tới."""
    a, b = graph.point_by_id[start][0], graph.point_by_id[end][0]
    if a == b:
        return math.inf
    return float(graph.to_target(slot_of(start_minute), b)[a]) / 60.0


def pair_feasible(
    graph: GraphData,
    start: str,
    end: str,
    start_minute: int,
    budget_s: float = PAIR_BUDGET_S,
    margin: float = 1.05,
) -> bool:
    """Cặp (A, B) khả thi nếu đường thẳng nhân hệ số an toàn của env vẫn nằm trong ngân sách."""
    direct = pair_direct_minutes(graph, start, end, start_minute) * 60.0
    if not math.isfinite(direct):
        return False
    # Nếu đường thẳng kéo dài sang khung giờ kế tiếp (vd. giờ cấm) thì phải còn đi được ở đó.
    from busroute.routing.ppo_env import MINS_TO_SLOT_CHANGE, NEXT_SLOT

    clock = int(start_minute) % 1440
    if margin * direct > MINS_TO_SLOT_CHANGE[clock] * 60.0:
        a, b = graph.point_by_id[start][0], graph.point_by_id[end][0]
        direct = max(direct, float(graph.to_target(NEXT_SLOT[clock], b)[a]))
    return math.isfinite(direct) and margin * direct <= budget_s


def train_pair(
    graph: GraphData,
    start: str,
    end: str,
    start_minute: int,
    *,
    episodes: int = PAIR_EPISODES,
    budget_s: float = PAIR_BUDGET_S,
    max_steps: int = PAIR_MAX_STEPS,
    episodes_per_update: int = 16,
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
    seed: int = 0,
    init_checkpoint: str | Path | None = None,
    checkpoint: Path | None = None,
    device: str | torch.device = "cpu",
    log: Callable[[str], None] = lambda *_: None,
    **env_kwargs: Any,
) -> dict[str, Any]:
    """Huấn luyện PPO cho MỘT cặp cố định (start, end, giờ xuất phát, ngân sách).

    Mỗi episode khởi động lại từ ``start`` với cùng ngân sách và kết thúc khi (1) tới ``end``
    hoặc (2) hết ``max_steps`` (hoặc quá ngân sách). Chạy đúng ``episodes`` episode, cứ
    ``episodes_per_update`` episode thì học một lượt. Thời gian di chuyển của mọi episode tới
    được đích được thu thập để trả về min/max.

    Returns:
        Dict gồm ``min_min``/``max_min``/``mean_min`` (phút, ``None`` nếu không episode nào tới
        đích), ``n_success``, ``n_episodes``, ``travel_times_min``, ``direct_min``, ``status``.
    """
    if episodes < 1 or episodes_per_update < 1:
        raise ValueError("episodes and episodes_per_update must be positive")
    t0 = time.perf_counter()
    for slot in SLOTS:
        graph.poi_distance_table(slot)
    dev = resolve_device(device)
    train_env_kwargs = dict(env_kwargs)
    train_env_kwargs.setdefault("revisit_penalty", 0.05)
    train_env_kwargs.setdefault("u_turn_penalty", 0.15)
    train_env_kwargs.setdefault("gamma", gamma)
    train_env_kwargs["max_episode_steps"] = max_steps
    env = BusRouteEnv(graph, **train_env_kwargs)
    if init_checkpoint is not None:
        from busroute.routing.ppo_pairwise_gpu import load_street_checkpoint

        model = load_street_checkpoint(init_checkpoint, device=dev)
        for group in model.policy.optimizer.param_groups:
            group["lr"] = learning_rate
    else:
        model = _build_model(
            graph,
            env,
            train_env_kwargs,
            hidden=hidden,
            learning_rate=learning_rate,
            seed=seed,
            device=dev,
        )
    rollout_policy = _rollout_policy_for(
        model, graph, env, train_env_kwargs, hidden=hidden, learning_rate=learning_rate, seed=seed
    )
    options = {"start": start, "end": end, "start_minute": int(start_minute), "budget_s": budget_s}
    rng = np.random.default_rng(seed)
    n_updates = math.ceil(episodes / episodes_per_update)
    ent_floor = min(float(min_ent_coef), float(ent_coef))
    travel: list[float] = []
    scores: list[float] = []
    best: tuple[float, float] | None = None
    forced_eps = 0
    done_eps = 0
    for u in range(n_updates):
        progress = u / max(n_updates, 1)
        for group in model.policy.optimizer.param_groups:
            group["lr"] = learning_rate * (1.0 - 0.9 * progress)
        ent_now = ent_coef + (ent_floor - ent_coef) * progress
        batch_eps: list[dict[str, Any]] = []
        for _ in range(min(episodes_per_update, episodes - done_eps)):
            ep = run_episode(
                env, rollout_policy, seed=int(rng.integers(2**31)), options=options
            )
            batch_eps.append(ep)
            info = ep["info"]
            scores.append(float(info["score"]))
            forced_eps += int(info.get("forced_steps", 0) > 0)
            if info["success"]:
                travel.append(float(info["elapsed_min"]))
                if best is None or float(info["score"]) > best[0]:
                    best = (float(info["score"]), float(info["elapsed_min"]))
        done_eps += len(batch_eps)
        batch = _episodes_to_batch(batch_eps, gamma, gae_lambda)
        stats = update_policy(
            model,
            batch,
            update_passes,
            batch_size,
            clip_range,
            ent_now,
            vf_coef,
            max_grad_norm,
            clip_range_vf=clip_range_vf,
            target_kl=target_kl,
        )
        _sync_rollout_policy(model, rollout_policy)
        log(
            f"  {start}->{end} @{format_minute_hhmm(int(start_minute))} update {u + 1}/{n_updates} "
            f"episodes={done_eps} success={len(travel)} ent={stats['entropy']:.3f}"
        )
    # Đánh giá greedy (tất định) bằng policy đã train: đây là kết quả chính của job.
    g_ep = run_episode(env, rollout_policy, seed=seed, options=options, deterministic=True)
    g_info = g_ep["info"]
    if dev.type != "cpu":
        model.policy.to("cpu")
    if checkpoint is not None:
        ckpt_p = Path(checkpoint)
        ckpt_p.parent.mkdir(parents=True, exist_ok=True)
        if ckpt_p.suffix.lower() == ".safetensors":
            from busroute.routing.ppo_env import EDGE_FEATURES
            from busroute.routing.ppo_pairwise_gpu import save_street_policy_safetensors

            save_street_policy_safetensors(
                model.policy.state_dict(),
                ckpt_p,
                num_edges=graph.max_degree,
                edge_features=getattr(model.policy, "edge_features", EDGE_FEATURES),
                global_features=getattr(model.policy, "global_features", GLOBAL_FEATURES),
                hidden_dim=getattr(model.policy, "hidden_dim", hidden),
                extra_metadata={
                    "start": start,
                    "end": end,
                    "slot": slot_of(start_minute),
                    "episodes": str(done_eps),
                },
            )
        else:
            model.save(ckpt_p)
    return {
        "status": "ok" if travel else "no_success",
        "start": start,
        "end": end,
        "start_minute": int(start_minute),
        "slot": slot_of(start_minute),
        "budget_min": budget_s / 60.0,
        "max_steps": max_steps,
        "direct_min": pair_direct_minutes(graph, start, end, start_minute),
        "n_episodes": done_eps,
        "n_success": len(travel),
        "min_min": min(travel) if travel else None,
        "max_min": max(travel) if travel else None,
        "mean_min": float(np.mean(travel)) if travel else None,
        "mean_score": float(np.mean(scores)) if scores else 0.0,
        "travel_times_min": travel,
        "elapsed_s": time.perf_counter() - t0,
        "seed": int(seed),
        "greedy_success": bool(g_info["success"]),
        "greedy_score": float(g_info["score"]),
        "greedy_min": float(g_info["elapsed_min"]),
        "greedy_n_pois": int(g_info["pois"]),
        "greedy_forced_steps": int(g_info.get("forced_steps", 0)),
        "best_score": best[0] if best else None,
        "best_min": best[1] if best else None,
        "n_forced_episodes": forced_eps,
    }


def pair_seed(base_seed: int, start: str, end: str, start_minute: int) -> int:
    """Seed ổn định cho một (cặp, giờ) để chạy lại cho cùng kết quả bất kể thứ tự/số worker."""
    return (base_seed + zlib.crc32(f"{start}|{end}|{start_minute}".encode())) % (2**31)


def _pick_random(
    obs: np.ndarray, mask: np.ndarray, rng: np.random.Generator, _model: Any
) -> int:
    """Chọn ngẫu nhiên một cạnh hợp lệ.

    Args:
        obs: Vector quan sát hiện tại (không dùng).
        mask: Mảng boolean action mask.
        rng: Bộ sinh số ngẫu nhiên NumPy.
        _model: Mô hình PPO (không dùng).

    Returns:
        Chỉ số hành động được chọn.
    """
    return int(rng.choice(np.flatnonzero(mask)))


def _pick_shortest(
    obs: np.ndarray, mask: np.ndarray, rng: np.random.Generator, _model: Any
) -> int:
    """Đi thẳng về B theo đường ngắn nhất (không gom POI): cận dưới về điểm.

    Args:
        obs: Vector quan sát hiện tại.
        mask: Mảng boolean action mask.
        rng: Bộ sinh số ngẫu nhiên NumPy (không dùng).
        _model: Mô hình PPO (không dùng).

    Returns:
        Chỉ số hành động có tỉ lệ tiến tới đích B lớn nhất.
    """
    ef = (len(obs) - GLOBAL_FEATURES) // len(mask)
    progress = obs[: len(mask) * ef].reshape(len(mask), ef)[:, 3]
    return int(np.argmax(np.where(mask, progress, -np.inf)))


def _pick_greedy(
    obs: np.ndarray, mask: np.ndarray, rng: np.random.Generator, _model: Any
) -> int:
    """Tham lam: ưu tiên POI trước mặt, tiến gần POI trung gian, né đường hẹp và lặp nút.

    Args:
        obs: Vector quan sát hiện tại.
        mask: Mảng boolean action mask.
        rng: Bộ sinh số ngẫu nhiên NumPy (không dùng).
        _model: Mô hình PPO (không dùng).

    Returns:
        Chỉ số hành động đạt điểm heuristic cao nhất trong các cạnh hợp lệ.
    """
    ef = (len(obs) - GLOBAL_FEATURES) // len(mask)
    f = obs[: len(mask) * ef].reshape(len(mask), ef)
    value = f[:, 5] * 10 + f[:, 4] + 0.01 * f[:, 3] - 0.1 * f[:, 6] - 0.2 * f[:, 7]
    return int(np.argmax(np.where(mask, value, -np.inf)))


def _pick_ppo(
    obs: np.ndarray, mask: np.ndarray, rng: np.random.Generator, model: MaskablePPO
) -> int:
    """Suy luận tất định (deterministic) từ mô hình PPO đã huấn luyện.

    Args:
        obs: Vector quan sát hiện tại.
        mask: Mảng boolean action mask.
        rng: Bộ sinh số ngẫu nhiên NumPy (không dùng).
        model: Mô hình ``MaskablePPO``.

    Returns:
        Chỉ số hành động có xác suất cao nhất theo policy.
    """
    action, _ = model.predict(obs, action_masks=mask, deterministic=True)
    return int(action)


POLICIES = {
    "random": _pick_random,
    "shortest": _pick_shortest,
    "greedy": _pick_greedy,
    "ppo": _pick_ppo,
}


def evaluate(
    graph: GraphData,
    policy: str,
    model: MaskablePPO | None = None,
    episodes: int = 30,
    seed: int = 1000,
    *,
    num_rollouts: int = 1,
    anti_loop: bool = True,
    temperature: float = 1.35,
    **env_kwargs: Any,
) -> dict[str, Any]:
    """Chạy ``episodes`` kịch bản cố định để so sánh các chính sách trên cùng tập POI A -> B."""
    if isinstance(num_rollouts, bool) or not isinstance(num_rollouts, int) or num_rollouts < 1:
        raise ValueError("num_rollouts must be a positive integer")
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    resolved_env_kwargs = dict(env_kwargs)
    if policy == "ppo" and model is not None and "edge_features" not in resolved_env_kwargs:
        resolved_env_kwargs["edge_features"] = infer_edge_features(model, graph.max_degree)
    pick, env = POLICIES[policy], BusRouteEnv(graph, **resolved_env_kwargs)
    rng = np.random.default_rng(seed)
    scores, wins, pois, narrows = [], [], [], []
    for ep in range(episodes):
        if policy == "ppo":
            assert model is not None
            best_info: dict[str, Any] | None = None
            best_ret = -float("inf")
            for k in range(num_rollouts):
                obs, _ = env.reset(seed=seed + ep)
                done, info, ep_ret = False, {}, 0.0
                deterministic = k == 0
                r_rng = None if deterministic else np.random.default_rng(seed + ep * 1009 + k)
                temp = (
                    1.0
                    if (deterministic or num_rollouts <= 2)
                    else 1.0 + (temperature - 1.0) * (k - 1) / (num_rollouts - 2)
                )
                prev_node: int | None = None
                since_poi_edges: set[int] = set()
                block_u_turn = not deterministic
                while not done:
                    mask = env.action_masks()
                    if anti_loop:
                        mask = StreetPPOSolver._refine_anti_loop_mask(
                            env,
                            mask,
                            prev_node,
                            since_poi_edges,
                            block_u_turn=block_u_turn,
                        )
                    if deterministic:
                        act = _pick_ppo(obs, mask, rng, model)
                    else:
                        assert r_rng is not None
                        act = sample_masked_action(model, obs, mask, r_rng, temperature=temp)
                    old_cur = env.cur
                    obs, r, term, trunc, info = env.step(act)
                    ep_ret += r
                    if anti_loop:
                        if info["gained_score"] > 0.0:
                            since_poi_edges.clear()
                            prev_node = None
                        else:
                            since_poi_edges.add(int(info["edge_idx"]))
                            prev_node = old_cur
                    done = term or trunc
                if best_info is None or (info["success"], ep_ret) > (best_info["success"], best_ret):
                    best_info, best_ret = info, ep_ret
            assert best_info is not None
            info = best_info
        else:
            obs, _ = env.reset(seed=seed + ep)
            done, info = False, {}
            while not done:
                obs, _, term, trunc, info = env.step(pick(obs, env.action_masks(), rng, model))
                done = term or trunc
        scores.append(info["score"])
        wins.append(info["success"])
        pois.append(info["pois"])
        narrows.append(info["narrow_m"])
    return {
        "policy": policy,
        "mean_score": float(np.mean(scores)),
        "mean_pois": float(np.mean(pois)),
        "mean_narrow_m": float(np.mean(narrows)),
        "success_rate": float(np.mean(wins)),
    }


class StreetPPOSolver(StreetBaseSolver):
    """Bộ giải ``MaskablePPO`` ở mức cạnh kế thừa ``StreetBaseSolver``."""

    name = "ppo"

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        model: MaskablePPO | None = None,
        max_steps: int = 1000,
        num_rollouts: int = 1,
        prune_cycles: bool = True,
        anti_loop: bool = True,
        temperature: float = 1.35,
    ) -> None:
        super().__init__(max_steps=max_steps)
        if isinstance(num_rollouts, bool) or not isinstance(num_rollouts, int) or num_rollouts < 1:
            raise ValueError("num_rollouts must be a positive integer")
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        self.checkpoint = Path(checkpoint)
        self.model = model
        self.num_rollouts = num_rollouts
        self.prune_cycles = prune_cycles
        self.anti_loop = anti_loop
        self.temperature = float(temperature)

    @staticmethod
    def _refine_anti_loop_mask(
        env: BusRouteEnv,
        mask: np.ndarray,
        prev_node: int | None,
        since_poi_edges: set[int],
        *,
        block_u_turn: bool = False,
    ) -> np.ndarray:
        """Lọc cạnh lặp kể từ POI gần nhất (và quay đầu tức thời nếu bật) khi còn đường khác."""
        valid = np.flatnonzero(mask)
        if len(valid) <= 1:
            return mask
        edges, _, to = env._cand
        if block_u_turn and prev_node is not None:
            no_u_turn = mask.copy()
            for a in valid:
                if int(edges[a]) in since_poi_edges or int(to[a]) == prev_node:
                    no_u_turn[a] = False
            if no_u_turn.any():
                return no_u_turn
        no_repeat = mask.copy()
        for a in valid:
            if int(edges[a]) in since_poi_edges:
                no_repeat[a] = False
        return no_repeat if no_repeat.any() else mask

    def _rollout_once(
        self,
        env: BusRouteEnv,
        model: MaskablePPO,
        request: RouteRequest,
        start_node: int,
        end_node: int,
        *,
        deterministic: bool,
        rng: np.random.Generator | None,
        temperature: float = 1.0,
        block_u_turn: bool = False,
    ) -> EdgeWalk | None:
        obs, _ = env.reset(
            seed=0,
            options={
                "start": request.start,
                "end": request.end,
                "start_minute": request.start_minute,
                "budget_s": request.budget_s,
            },
        )
        edges_taken: list[int] = []
        prev_node: int | None = None
        since_poi_edges: set[int] = set()
        done = False
        info: dict[str, Any] = {}
        while not done:
            request.check_cancelled()
            mask = env.action_masks()
            if self.anti_loop:
                mask = self._refine_anti_loop_mask(
                    env, mask, prev_node, since_poi_edges, block_u_turn=block_u_turn
                )
            if deterministic:
                action_arr, _ = model.predict(obs, action_masks=mask, deterministic=True)
                action = int(action_arr)
            else:
                assert rng is not None
                action = sample_masked_action(
                    model, obs, mask, rng, temperature=temperature
                )
            old_cur = env.cur
            obs, _, terminated, truncated, info = env.step(action)
            edge_idx = int(info["edge_idx"])
            edges_taken.append(edge_idx)
            if self.anti_loop:
                if info["gained_score"] > 0.0:
                    since_poi_edges.clear()
                    prev_node = None
                else:
                    since_poi_edges.add(edge_idx)
                    prev_node = old_cur
            done = terminated or truncated

        if not info.get("success"):
            return None
        return self._evaluate_walk(
            env.g,
            start_node,
            end_node,
            edges_taken,
            request.start_minute,
            request.budget_s,
        )

    def solve(self, context: StreetContext, request: RouteRequest) -> EdgeWalk:
        graph = context.graph
        if request.start not in graph.point_by_id or request.end not in graph.point_by_id:
            raise ValueError("Start and end must be available road points within 300 m")

        start_node, _ = graph.point_by_id[request.start]
        end_node, _ = graph.point_by_id[request.end]
        direct = float(graph.to_target(slot_of(request.start_minute), end_node)[start_node])
        if not math.isfinite(direct) or direct > request.budget_s + 1e-6:
            raise NoRoadRouteError("No directed route found within the time budget")

        model = self.model
        if model is None:
            if not self.checkpoint.is_file():
                raise FileNotFoundError(f"PPO checkpoint not found: {self.checkpoint}")
            if self.checkpoint.suffix.lower() == ".safetensors":
                from busroute.routing.ppo_pairwise_gpu import load_street_policy_safetensors

                model = load_street_policy_safetensors(self.checkpoint, device="cpu")
            else:
                model = MaskablePPO.load(self.checkpoint, device="cpu")
        ckpt_edge_features = infer_edge_features(model, graph.max_degree)

        env = BusRouteEnv(
            graph, max_episode_steps=self.max_steps, edge_features=ckpt_edge_features
        )
        rank = lambda w: StreetACOSolver._walk_key(graph, w, request.start_minute)
        best_walk: EdgeWalk | None = None
        best_key: Any = None

        for rollout_idx in range(self.num_rollouts):
            deterministic = rollout_idx == 0
            rng = None if deterministic else np.random.default_rng(request.seed + rollout_idx)
            temp = (
                1.0
                if (deterministic or self.num_rollouts <= 2)
                else 1.0 + (self.temperature - 1.0) * (rollout_idx - 1) / (self.num_rollouts - 2)
            )
            walk = self._rollout_once(
                env,
                model,
                request,
                start_node,
                end_node,
                deterministic=deterministic,
                rng=rng,
                temperature=temp,
                block_u_turn=not deterministic,
            )
            if walk is None:
                continue
            if self.prune_cycles:
                walk, cand_key = self._prune_zero_poi_cycles(
                    graph,
                    walk,
                    request.start_minute,
                    request.budget_s,
                    rank_fn=rank,
                )
            else:
                cand_key = rank(walk)
            if best_walk is None or cand_key > best_key:
                best_walk, best_key = walk, cand_key

        if best_walk is None:
            raise ValueError("PPO route did not reach the destination within the time budget")
        return best_walk


def infer_route(
    nodes_path: str | Path,
    edges_path: str | Path,
    widths_path: str | Path,
    points: Sequence[dict[str, Any]],
    start: str,
    end: str,
    checkpoint: str | Path,
    *,
    budget_min: float = 240.0,
    start_minute: int = 480,
    seed: int = 0,
    num_rollouts: int = 1,
    prune_cycles: bool = True,
    anti_loop: bool = True,
    temperature: float = 1.35,
    cancelled: Callable[[], bool] = lambda: False,
    reduced_dir: Path = REDUCED_DIR,
    use_reduced: bool = True,
    graph: GraphData | None = None,
    model: MaskablePPO | None = None,
    orig_coords: np.ndarray | None = None,
) -> dict[str, Any]:
    """Suy luận lộ trình bằng checkpoint PPO (hỗ trợ Best-of-N và tỉa chu trình) và trả về ``RouteSnapshot``."""
    request = RouteRequest(
        start=start,
        end=end,
        budget_min=budget_min,
        start_minute=start_minute,
        seed=seed,
        cancelled=cancelled,
    )
    solver = StreetPPOSolver(
        checkpoint,
        model=model,
        num_rollouts=num_rollouts,
        prune_cycles=prune_cycles,
        anti_loop=anti_loop,
        temperature=temperature,
    )
    context = (
        StreetContext(graph=graph, orig_coords=orig_coords)
        if graph is not None
        else None
    )
    data = (
        None
        if context is not None
        else RoadDatasetSpec.from_raw(
            nodes_path,
            edges_path,
            widths_path,
            points,
            reduced_dir=reduced_dir,
            use_reduced=use_reduced,
        )
    )
    return solver.solve_snapshot(request, data=data, context=context)
