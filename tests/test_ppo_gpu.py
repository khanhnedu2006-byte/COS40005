"""Kiểm thử môi trường/policy GPU khớp bản CPU và train model PPO chung trên GPU."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from busroute.routing.ppo_env import REDUCED_DIR, BusRouteEnv, GraphData
from busroute.routing.ppo_pairwise_gpu import (
    BatchedBusRouteEnv,
    BatchedStreetEdgePolicy,
    GPUGraphData,
)
from busroute.routing.ppo_train import PAIR_BUDGET_S, _build_model
from busroute.utils.timeslots import to_minutes

pytestmark = pytest.mark.skipif(
    not (REDUCED_DIR / "nodes_reduced.parquet").exists(),
    reason="run scripts/reduce_graph.py first",
)


def _test_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture(scope="module")
def graph() -> GraphData:
    return GraphData.load()


@pytest.fixture(scope="module")
def gpu_graph(graph: GraphData) -> GPUGraphData:
    return GPUGraphData(graph, _test_device())


def test_batched_env_matches_cpu_bus_route_env(graph: GraphData, gpu_graph: GPUGraphData) -> None:
    """Every obs feature, action mask, reward, termination, and score must match BusRouteEnv."""
    dev = gpu_graph.device
    scenarios = [
        ("P001", "P010", "08:00"),
        ("P003", "P012", "10:25"),  # crosses morning -> ban_noon boundary mid-episode
        ("P005", "P020", "16:20"),  # crosses afternoon -> ban_evening boundary
        ("P002", "P008", "18:55"),  # crosses ban_evening -> night boundary
    ]
    B = len(scenarios)
    max_steps = 80
    cpu_envs = [
        BusRouteEnv(
            graph,
            max_episode_steps=max_steps,
            revisit_penalty=0.05,
            u_turn_penalty=0.15,
        )
        for _ in range(B)
    ]
    gpu_env = BatchedBusRouteEnv(
        gpu_graph,
        B,
        max_episode_steps=max_steps,
        revisit_penalty=0.05,
        u_turn_penalty=0.15,
    )

    sn = torch.tensor([graph.point_by_id[a][0] for a, _, _ in scenarios], dtype=torch.long, device=dev)
    en = torch.tensor([graph.point_by_id[b][0] for _, b, _ in scenarios], dtype=torch.long, device=dev)
    tc = torch.tensor(
        [gpu_graph.target_node_to_col[graph.point_by_id[b][0]] for _, b, _ in scenarios],
        dtype=torch.long,
        device=dev,
    )
    mn = torch.tensor([to_minutes(t) for _, _, t in scenarios], dtype=torch.long, device=dev)
    bud = torch.full((B,), PAIR_BUDGET_S, dtype=torch.float32, device=dev)

    g_obs, g_mask = gpu_env.reset(sn, en, tc, mn, bud)
    cpu_obs = []
    cpu_masks = []
    for i, (a, b, hhmm) in enumerate(scenarios):
        o, _ = cpu_envs[i].reset(
            seed=i,
            options={"start": a, "end": b, "start_minute": to_minutes(hhmm), "budget_s": PAIR_BUDGET_S},
        )
        cpu_obs.append(o)
        cpu_masks.append(cpu_envs[i].action_masks().copy())

    np.testing.assert_array_equal(g_mask.cpu().numpy(), np.stack(cpu_masks))
    np.testing.assert_allclose(g_obs.cpu().numpy(), np.stack(cpu_obs), atol=1e-4, rtol=1e-4)

    rng = np.random.default_rng(42)
    alive_cpu = np.ones(B, dtype=bool)

    for step_idx in range(max_steps):
        if not alive_cpu.any():
            break
        actions = np.zeros(B, dtype=np.int64)
        for i in range(B):
            if alive_cpu[i]:
                valid = np.flatnonzero(cpu_masks[i])
                actions[i] = int(rng.choice(valid))
        act_t = torch.as_tensor(actions, dtype=torch.long, device=dev)
        alive_t = torch.as_tensor(alive_cpu, dtype=torch.bool, device=dev)

        g_obs, g_mask, g_rew, g_term, g_trunc, g_succ = gpu_env.step(act_t, alive_t)

        g_obs_np = g_obs.cpu().numpy()
        assert np.isfinite(g_obs_np).all(), f"NaN/inf in observation at step {step_idx}"
        g_mask_np = g_mask.cpu().numpy()
        g_rew_np = g_rew.cpu().numpy()
        g_term_np = g_term.cpu().numpy()
        g_trunc_np = g_trunc.cpu().numpy()

        for i in range(B):
            if not alive_cpu[i]:
                assert g_rew_np[i] == 0.0
                continue
            co, cr, cterm, ctrunc, cinfo = cpu_envs[i].step(int(actions[i]))
            cmask = cpu_envs[i].action_masks().copy()
            assert g_rew_np[i] == pytest.approx(cr, abs=1e-4, rel=1e-4), f"step {step_idx} env {i}"
            assert bool(g_term_np[i]) == bool(cterm)
            assert bool(g_trunc_np[i]) == bool(ctrunc)
            np.testing.assert_array_equal(g_mask_np[i], cmask)
            np.testing.assert_allclose(g_obs_np[i], co, atol=1e-4, rtol=1e-4)
            cpu_masks[i] = cmask
            if cterm or ctrunc:
                alive_cpu[i] = False
                assert float(gpu_env.score[i].item()) == pytest.approx(cpu_envs[i].score, abs=1e-4)
                assert float(gpu_env.elapsed[i].item()) == pytest.approx(cpu_envs[i].elapsed, abs=1e-2, rel=1e-6)


def test_batched_policy_matches_sb3_street_edge_policy(graph: GraphData) -> None:
    """Loaded with identical weights, BatchedStreetEdgePolicy matches StreetEdgePolicy exactly."""
    dev = _test_device()
    env = BusRouteEnv(graph)
    sb3_model = _build_model(graph, env, {}, hidden=64, learning_rate=3e-4, seed=7, device=dev)
    sb3_policy = sb3_model.policy
    sb3_policy.eval()

    M = 3
    batch_policy = BatchedStreetEdgePolicy(M, graph.max_degree, hidden_dim=64).to(dev)
    batch_policy.load_from_sb3(sb3_policy)

    rng = np.random.default_rng(123)
    B = 10
    obs_np = rng.standard_normal((B, env.observation_space.shape[0])).astype(np.float32)
    mask_np = np.zeros((B, graph.max_degree), dtype=bool)
    for i in range(B):
        k = int(rng.integers(1, graph.max_degree + 1))
        mask_np[i, :k] = True
        obs_np[i, : graph.max_degree * 15 : 15] = mask_np[i].astype(np.float32)
    act_np = np.array([int(rng.choice(np.flatnonzero(mask_np[i]))) for i in range(B)], dtype=np.int64)

    obs_t = torch.as_tensor(obs_np, device=dev)
    mask_t = torch.as_tensor(mask_np, device=dev)
    act_t = torch.as_tensor(act_np, device=dev)

    with torch.no_grad():
        sv, slogp, sent = sb3_policy.evaluate_actions(obs_t, act_t, action_masks=mask_t)
        bv, blogp, bent = batch_policy.evaluate_actions(
            obs_t.unsqueeze(0).expand(M, -1, -1),
            act_t.unsqueeze(0).expand(M, -1),
            mask_t.unsqueeze(0).expand(M, -1, -1),
        )

    for m in range(M):
        torch.testing.assert_close(bv[m], sv.squeeze(-1), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(blogp[m], slogp, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(bent[m], sent, atol=1e-5, rtol=1e-5)


def test_general_gpu_training_and_backend(gpu_graph: GPUGraphData, tmp_path: Path) -> None:
    """Train 2 epoch nhỏ -> 1 file .safetensors; resume chạy tiếp; backend giải được bằng file đó."""
    from busroute.routing.base import RoadDatasetSpec, RouteRequest
    from busroute.routing.ppo_env import BASE_DIR, WIDTHS_FILE
    from busroute.routing.ppo_gpu_train import train_general_gpu
    from busroute.routing.ppo_pairwise_gpu import checkpoint_dataset, solve_with_trained_ppo
    from busroute.routing.road_graph import configured_points

    best, last, log = tmp_path / "ppo_training.safetensors", tmp_path / "last.safetensors", tmp_path / "log.csv"
    kw = dict(envs=8, max_steps=256, minibatch=512, hidden=32, eval_every=2, curriculum_epochs=1,
              checkpoint=best, last_checkpoint=last, log_path=log, log=lambda *_: None)
    res = train_general_gpu(gpu_graph, epochs=2, **kw)
    assert best.is_file() and last.is_file() and res["epoch"] == 2
    assert checkpoint_dataset(best) == "final"
    res2 = train_general_gpu(gpu_graph, epochs=3, resume=True, **kw)
    assert res2["epoch"] == 3
    assert len(log.read_text(encoding="utf-8").strip().splitlines()) == 1 + 3

    data = RoadDatasetSpec.from_raw(
        BASE_DIR / "nodes_base.parquet", BASE_DIR / "edges_base.parquet", WIDTHS_FILE,
        configured_points(), reduced_dir=REDUCED_DIR, use_reduced=True,
    )
    req = RouteRequest.from_departure("P001", "P010", 120.0, departure="08:15", seed=0)
    snap = solve_with_trained_ppo(req, data=data, checkpoint=best, num_rollouts=2)
    assert snap["route"][0] == "P001" and snap["route"][-1] == "P010"
    assert snap["duration_min"] <= 120.0 + 1e-3
