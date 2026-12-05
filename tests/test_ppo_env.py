"""Kiểm thử môi trường PPO và một vòng huấn luyện nhỏ trên đồ thị đã rút gọn."""

import numpy as np
import pytest

from busroute.routing.ppo_env import (
    NARROW_WIDTH_M,
    REDUCED_DIR,
    SIZE_LEVELS,
    BusRouteEnv,
    GraphData,
)

pytestmark = pytest.mark.skipif(
    not (REDUCED_DIR / "nodes_reduced.parquet").exists(),
    reason="chạy scripts/reduce_graph.py trước",
)


@pytest.fixture(scope="module")
def graph():
    """Nạp một lần ``GraphData`` cho toàn bộ module kiểm thử."""
    return GraphData.load()


def test_episode_always_ends_at_target_in_budget(graph):
    """Mọi episode đều phải tới đích B trong ngân sách nhờ action mask."""
    env = BusRouteEnv(graph)
    rng = np.random.default_rng(0)
    for seed in range(3):
        env.reset(seed=seed)
        done, info = False, {}
        while not done:
            mask = env.action_masks()
            assert mask.any()  # mask không bao giờ rỗng
            _, _, term, trunc, info = env.step(int(rng.choice(np.flatnonzero(mask))))
            done = term or trunc
        assert info["success"] == 1.0  # che cạnh không kịp -> luôn về được B đúng hạn
        assert env.elapsed <= env.budget + 1e-6


def test_invalid_action_rejected(graph):
    """Chọn cạnh bị che trong action mask phải ném ValueError."""
    env = BusRouteEnv(graph)
    env.reset(seed=0)
    bad = int(np.flatnonzero(~env.action_masks())[0]) if (~env.action_masks()).any() else env.K
    with pytest.raises(ValueError):
        env.step(bad)


def test_poi_to_poi_names_in_info(graph):
    """Mặc định lấy mẫu điểm đầu/cuối phân biệt (hub hoặc POI) với ngân sách mở rộng tới 240 phút."""
    env = BusRouteEnv(graph)
    valid_names = set(graph.poi_names) | set(graph.hub_names.values())
    _, reset_info = env.reset(seed=42)
    assert reset_info["start"] != reset_info["end"]
    assert reset_info["start_name"] in valid_names
    assert reset_info["end_name"] in valid_names
    assert 15.0 - 1e-6 <= reset_info["budget_min"] <= 240.0 + 1e-6

    _, named = env.reset(seed=0, options={"start": "P001", "end": "P003"})
    assert named["start_name"] == graph.poi_names[graph.poi_by_id["P001"]]
    assert named["end_name"] == graph.poi_names[graph.poi_by_id["P003"]]


def test_street_edge_policy_permutation_equivariance_and_save_load(graph, tmp_path):
    """Hoán vị các khe cạnh phải hoán vị đúng logits của ``StreetEdgePolicy`` và lưu/nạp nguyên vẹn."""
    import torch
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.vec_env import DummyVecEnv

    from busroute.routing.ppo_env import EDGE_FEATURES, GLOBAL_FEATURES
    from busroute.routing.ppo_policies import StreetEdgePolicy

    env = BusRouteEnv(graph)
    obs, _ = env.reset(seed=0)
    model = MaskablePPO(
        StreetEdgePolicy,
        DummyVecEnv([lambda: BusRouteEnv(graph)]),
        policy_kwargs={"hidden_dim": 16, "edge_features": EDGE_FEATURES, "global_features": GLOBAL_FEATURES},
        seed=0,
        device="cpu",
    )
    k = graph.max_degree
    perm = list(reversed(range(k)))
    obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
    edge_block = obs_t[:, : k * EDGE_FEATURES].reshape(1, k, EDGE_FEATURES)
    glob_block = obs_t[:, k * EDGE_FEATURES :]
    perm_obs = torch.cat([edge_block[:, perm, :].reshape(1, -1), glob_block], dim=-1)

    with torch.no_grad():
        logits_orig = model.policy.mlp_extractor.forward_actor(obs_t)[0]
        logits_perm = model.policy.mlp_extractor.forward_actor(perm_obs)[0]
        val_orig = model.policy.predict_values(obs_t)
        val_perm = model.policy.predict_values(perm_obs)
    assert torch.allclose(logits_perm, logits_orig[perm], atol=1e-5)
    assert torch.allclose(val_perm, val_orig, atol=1e-5)

    ckpt = tmp_path / "street_equiv.zip"
    model.save(ckpt)
    reloaded = MaskablePPO.load(ckpt, device="cpu")
    with torch.no_grad():
        assert torch.allclose(
            reloaded.policy.mlp_extractor.forward_actor(obs_t),
            logits_orig.unsqueeze(0),
            atol=1e-6,
        )


def test_update_policy_decoupled_actor_critic_grad_clipping(graph):
    """Cắt gradient tách biệt giúp return lớn của critic không làm nghẹt gradient actor."""
    import torch
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.vec_env import DummyVecEnv

    from busroute.routing.ppo_env import EDGE_FEATURES, GLOBAL_FEATURES
    from busroute.routing.ppo_policies import StreetEdgePolicy
    from busroute.routing.ppo_train import compute_gae, run_episode, update_policy

    env = BusRouteEnv(graph, max_episode_steps=20)
    model = MaskablePPO(
        StreetEdgePolicy,
        DummyVecEnv([lambda: BusRouteEnv(graph, max_episode_steps=20)]),
        policy_kwargs={"hidden_dim": 16, "edge_features": EDGE_FEATURES, "global_features": GLOBAL_FEATURES},
        seed=0,
        device="cpu",
    )
    ep = run_episode(env, model.policy, seed=0)
    adv, ret = compute_gae(ep["reward"], ep["value"], ep["last_value"], 0.995, 0.95)
    # Phóng đại thang đo return lên +1000 để mô phỏng lỗi critic ban đầu lớn.
    scaled_ret = ret + 1000.0
    batch = {
        "obs": np.asarray(ep["obs"]),
        "act": np.asarray(ep["act"]),
        "mask": np.asarray(ep["mask"]),
        "logp": np.asarray(ep["logp"]),
        "adv": adv,
        "ret": scaled_ret,
        "val": np.asarray(ep["value"]),
    }
    before = [p.detach().clone() for p in model.policy.actor_parameters()]
    stats = update_policy(
        model,
        batch,
        update_passes=2,
        batch_size=max(4, len(ep["act"])),
        clip_range=0.2,
        ent_coef=0.02,
        vf_coef=0.5,
        max_grad_norm=0.5,
        target_kl=None,
    )
    after = [p.detach().clone() for p in model.policy.actor_parameters()]
    actor_delta = sum(float((a - b).abs().sum().item()) for a, b in zip(after, before))
    assert actor_delta > 1e-4
    assert np.isfinite(stats["value_loss"]) and np.isfinite(stats["policy_loss"])


@pytest.fixture(scope="module")
def legacy_graph():
    """Đồ thị parquet rút gọn cũ (bề rộng theo mét)."""
    return GraphData.load(REDUCED_DIR)


def test_road_width_reward_penalizes_narrow_and_unknown(legacy_graph):
    """Đường >= 5.5 m không bị phạt; đường chưa rõ bị phạt nhẹ; đường hẹp bị phạt nặng."""
    graph = legacy_graph
    env = BusRouteEnv(graph)
    narrow_idx = int(np.flatnonzero(graph.narrow)[0])
    wide_idx = int(np.flatnonzero(np.isfinite(graph.width) & (~graph.narrow))[0])
    unknown_idx = int(np.flatnonzero(~np.isfinite(graph.width))[0])

    assert env._width_reward(wide_idx) == 0.0
    assert env._width_reward(unknown_idx) < 0.0
    assert env._width_reward(narrow_idx) < 0.0

    # So sánh mức phạt trên mỗi km: đường hẹp phải nặng hơn đường chưa rõ bề rộng.
    narrow_per_km = env._width_reward(narrow_idx) / (graph.length[narrow_idx] / 1000.0)
    unknown_per_km = env._width_reward(unknown_idx) / (graph.length[unknown_idx] / 1000.0)
    assert narrow_per_km < unknown_per_km <= -env.unknown_width_penalty + 1e-9
    assert graph.width[narrow_idx] < NARROW_WIDTH_M


def test_size_level_reward_on_final_dataset(graph):
    """data/final: đường to cộng (chỉ lần đầu), đường bé trừ nặng hơn đường nhỏ."""
    assert graph.has_levels
    env = BusRouteEnv(graph)
    idx = {lv: int(np.flatnonzero(graph.level == i)[0]) for i, lv in enumerate(SIZE_LEVELS)}
    per_km = {
        lv: env._width_reward(e) / (graph.length[e] / 1000.0) for lv, e in idx.items()
    }
    assert per_km["big"] > 0.0 == per_km["medium"]
    assert per_km["local"] < per_km["small"] < 0.0
    assert env._width_reward(idx["big"], first_visit=False) == 0.0
    assert env._width_reward(idx["local"], first_visit=False) < 0.0


def test_ring_deep_banned_in_ban_slots(graph):
    """Cạnh ring_deep bị chặn (thời gian rất lớn) trong giờ cấm, đi bình thường ngoài giờ cấm."""
    import pandas as pd

    from busroute.routing.ppo_env import BANNED_TIME_S, FINAL_DIR

    deep = pd.read_csv(FINAL_DIR / "road_edges.csv", usecols=["ring_deep"]).ring_deep.sum()
    assert (graph.time["ban_noon"] >= BANNED_TIME_S).sum() == deep
    assert (graph.time["morning"] < BANNED_TIME_S).all()


def test_ppo_smoke(graph, tmp_path):
    """Chạy thử 2 epoch nhỏ để kiểm tra toàn bộ chu trình train + evaluate."""
    from busroute.routing.ppo_train import evaluate, train

    model = train(
        graph,
        epochs=2,
        episodes_per_epoch=2,
        batch_size=64,
        update_passes=1,
        hidden=16,
        checkpoint=tmp_path / "m.zip",
        log=lambda *_: None,
    )
    row = evaluate(graph, "ppo", model, episodes=2)
    assert 0.0 <= row["success_rate"] <= 1.0


def test_verbose_logs_every_step(graph, tmp_path):
    """Cờ verbose phải ghi log đúng từng step và hiển thị tên POI đầu/cuối."""
    from busroute.routing.ppo_train import run_episode, train

    model = train(
        graph,
        epochs=1,
        episodes_per_epoch=1,
        batch_size=16,
        update_passes=1,
        hidden=8,
        max_episode_steps=15,
        checkpoint=tmp_path / "v.zip",
        log=lambda *_: None,
    )
    lines: list[str] = []
    env = BusRouteEnv(graph, max_episode_steps=15)
    ep = run_episode(env, model.policy, seed=0, verbose=True, log=lines.append)

    step_lines = [line for line in lines if line.startswith("    step ")]
    assert lines[0].startswith("  [start] ")
    assert "node " not in lines[0]
    assert len(step_lines) == ep["info"]["steps"]


def test_gae_matches_hand_computation():
    """Kiểm tra công thức GAE bằng tính tay trên 2 step."""
    from busroute.routing.ppo_train import compute_gae

    # 2 step, gamma=1, lam=1: A_1 = r_1 - V_1 ; A_0 = r_0 + V_1 - V_0 + A_1
    adv, ret = compute_gae([1.0, 2.0], [0.5, 1.0], 0.0, 1.0, 1.0)
    assert np.allclose(adv, [2.5, 1.0])
    assert np.allclose(ret, [3.0, 2.0])


def test_anti_loop_features_u_turn_penalty_and_legacy_13_features(graph, tmp_path):
    """Kiểm tra đặc trưng 13-14 (quay đầu & số lần qua cạnh), phạt U-turn và tải checkpoint 13 đặc trưng."""
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.vec_env import DummyVecEnv

    from busroute.routing.edge_metaheuristics import StreetContext
    from busroute.routing.base import RouteRequest
    from busroute.routing.ppo_env import EDGE_FEATURES, GLOBAL_FEATURES, LEGACY_EDGE_FEATURES
    from busroute.routing.ppo_policies import StreetEdgePolicy, sample_masked_action
    from busroute.routing.ppo_train import StreetPPOSolver, infer_edge_features, train

    assert EDGE_FEATURES == 15
    assert LEGACY_EDGE_FEATURES == 13

    env13 = BusRouteEnv(graph, edge_features=LEGACY_EDGE_FEATURES)
    obs13, _ = env13.reset(seed=0, options={"start": "H01", "end": "H04", "budget_s": 5400.0})
    assert obs13.shape == (graph.max_degree * LEGACY_EDGE_FEATURES + GLOBAL_FEATURES,)

    # Tìm một cặp nút (u, v) có cạnh 2 chiều, nằm trong tầm tới H04 và v không chứa POI.
    end_idx = graph.point_by_id["H04"][0]
    to_end = graph.to_target("morning", end_idx)
    origin = next_node = None
    for e_idx in range(len(graph.dst)):
        u = int(graph.src[e_idx])
        v = int(graph.dst[e_idx])
        if u == v or u == end_idx or v == end_idx:
            continue
        if v in graph.pois_at or not np.isfinite(to_end[v]) or float(to_end[v]) > 1800.0:
            continue
        lo_v, hi_v = int(graph.indptr[v]), int(graph.indptr[v + 1])
        if u in graph.dst[lo_v:hi_v]:
            origin, next_node = u, v
            break
    assert origin is not None and next_node is not None

    env = BusRouteEnv(graph, u_turn_penalty=0.15, revisit_penalty=0.05)
    env_zero = BusRouteEnv(graph, u_turn_penalty=0.0, revisit_penalty=0.05)
    opts = {"start": origin, "end": "H04", "start_minute": 480, "budget_s": 5400.0}
    obs0, _ = env.reset(seed=0, options=opts)
    env_zero.reset(seed=0, options=opts)
    k = graph.max_degree
    f0 = obs0[: k * EDGE_FEATURES].reshape(k, EDGE_FEATURES)
    assert np.allclose(f0[:, 13], 0.0)
    assert np.allclose(f0[:, 14], 0.0)

    chosen_action = int(np.flatnonzero(env._cand[2] == next_node)[0])
    chosen_edge = int(env._cand[0][chosen_action])
    assert env.action_masks()[chosen_action]

    obs1, _, term, trunc, _ = env.step(chosen_action)
    env_zero.step(chosen_action)
    assert not (term or trunc)
    f1 = obs1[: k * EDGE_FEATURES].reshape(k, EDGE_FEATURES)
    u_turn_slot = int(np.flatnonzero(env._cand[2] == origin)[0])
    assert f1[u_turn_slot, 13] == pytest.approx(1.0)
    assert env._edge_visits.get(chosen_edge, 0) == 1
    assert env._just_collected_poi is False

    # Quay đầu không mới gom POI phải chịu thêm u_turn_penalty vào reward và làm tăng col 14 cho cạnh u->v.
    obs2, r_pen, term2, trunc2, _ = env.step(u_turn_slot)
    _, r_zero, _, _, _ = env_zero.step(u_turn_slot)
    assert not (term2 or trunc2)
    assert r_pen == pytest.approx(r_zero - 0.15)
    f2 = obs2[: k * EDGE_FEATURES].reshape(k, EDGE_FEATURES)
    back_uv_slot = int(np.flatnonzero(env._cand[0] == chosen_edge)[0])
    assert f2[back_uv_slot, 14] == pytest.approx(1.0 / 3.0)

    # Nhiệt độ mẫu hành động: hợp lệ khi T=1.5 và lỗi khi T <= 0.
    model = MaskablePPO(
        StreetEdgePolicy,
        DummyVecEnv([lambda: BusRouteEnv(graph, edge_features=LEGACY_EDGE_FEATURES)]),
        policy_kwargs={"hidden_dim": 16, "edge_features": LEGACY_EDGE_FEATURES, "global_features": GLOBAL_FEATURES},
        seed=0,
        device="cpu",
    )
    rng = np.random.default_rng(7)
    sampled = sample_masked_action(model, obs13, env13.action_masks(), rng, temperature=1.5)
    assert env13.action_masks()[sampled]
    with pytest.raises(ValueError):
        sample_masked_action(model, obs13, env13.action_masks(), rng, temperature=0.0)

    # Checkpoint legacy 13 đặc trưng nạp được qua StreetPPOSolver và kích hoạt anti-loop mask.
    legacy_ckpt = tmp_path / "legacy13.zip"
    train(
        graph,
        epochs=1,
        episodes_per_epoch=2,
        batch_size=16,
        update_passes=1,
        hidden=8,
        edge_features=LEGACY_EDGE_FEATURES,
        max_episode_steps=300,
        checkpoint=legacy_ckpt,
        log=lambda *_: None,
    )
    loaded = MaskablePPO.load(legacy_ckpt, device="cpu")
    assert infer_edge_features(loaded, graph.max_degree) == LEGACY_EDGE_FEATURES

    # Kiểm tra _refine_anti_loop_mask loại bỏ cạnh đã đi khi còn lựa chọn khác, nhưng giữ fallback nếu hết đường.
    all_edges_here = [int(e) for e in env13._cand[0]]
    m_filtered = StreetPPOSolver._refine_anti_loop_mask(
        env13, env13.action_masks(), prev_node=None, since_poi_edges={all_edges_here[0]}
    )
    valid_cnt = int(env13.action_masks().sum())
    if valid_cnt > 1:
        assert not m_filtered[0]
    m_fallback = StreetPPOSolver._refine_anti_loop_mask(
        env13, env13.action_masks(), prev_node=None, since_poi_edges=set(all_edges_here)
    )
    assert m_fallback.any()

    solver = StreetPPOSolver(legacy_ckpt, model=loaded, num_rollouts=2, anti_loop=True)
    walk = solver.solve(StreetContext(graph=graph), RouteRequest(start="H01", end="H04", budget_min=90.0))
    assert walk.nodes[0] == graph.point_by_id["H01"][0]
    assert walk.nodes[-1] == graph.point_by_id["H04"][0]
