"""Equivalence and end-to-end tests for the 100%-GPU vectorized pairwise PPO trainer."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from busroute.routing.ppo_env import REDUCED_DIR, BusRouteEnv, GraphData
from busroute.routing.ppo_pairwise_gpu import (
    BatchedBusRouteEnv,
    BatchedStreetEdgePolicy,
    GPUGraphData,
    train_pairs_gpu,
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


def test_train_pairs_gpu_and_cli_resume(gpu_graph: GPUGraphData, tmp_path: Path) -> None:
    """train_pairs_gpu produces valid rows and CLI resume skips completed jobs."""
    jobs = [("P001", "P010", "08:00"), ("P001", "P002", "14:30")]
    rows = train_pairs_gpu(
        gpu_graph,
        jobs,
        episodes=8,
        episodes_per_update=4,
        max_steps=512,
        hidden=32,
        update_passes=2,
        batch_size=64,
        save_checkpoints_dir=tmp_path / "ckpts",
    )
    assert len(rows) == 2
    for row in rows:
        assert row["n_episodes"] == 8
        assert "travel_times_min" not in row
        if row["n_success"] > 0:
            assert row["status"] == "ok"
            assert row["direct_min"] - 1e-3 <= row["min_min"] <= row["max_min"] <= 120.0 + 1e-3
    st1 = tmp_path / "ckpts" / "P001_P010_0800.safetensors"
    st2 = tmp_path / "ckpts" / "P001_P002_1430.safetensors"
    assert st1.exists() and st2.exists()
    from busroute.routing.ppo_pairwise_gpu import load_street_policy_safetensors

    loaded = load_street_policy_safetensors(st1, device="cpu")
    assert loaded.policy.hidden_dim == 32

    # Verify CLI resume on JSONL.
    cli_path = Path(__file__).resolve().parents[1] / "scripts" / "ppo_pairwise_gpu_train.py"
    spec = importlib.util.spec_from_file_location("ppo_pairwise_gpu_cli", cli_path)
    cli = importlib.util.module_from_spec(spec)
    sys.modules["ppo_pairwise_gpu_cli"] = cli
    assert spec.loader is not None
    spec.loader.exec_module(cli)

    out = tmp_path / "r.jsonl"
    argv = [
        "--pairs", "P001:P010,P001:P002",
        "--times", "08:00",
        "--episodes", "4",
        "--episodes-per-update", "4",
        "--jobs-per-batch", "2",
        "--hidden", "32",
        "--out", str(out),
    ]
    cli.main(argv)
    lines1 = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert len(lines1) == 2
    cli.main(argv)
    lines2 = out.read_text(encoding="utf-8").splitlines()
    assert len(lines2) == 2


def test_pairwise_solver_cache_and_web_api(tmp_path: Path) -> None:
    """PairwisePPOSolver trains on-demand, caches checkpoint, and /api/pairwise-stats serves JSONL rows."""
    from fastapi.testclient import TestClient

    from Web.app import create_app
    from busroute.routing.base import RoadDatasetSpec, RouteRequest
    from busroute.routing.ppo_env import BASE_DIR, REDUCED_DIR, WIDTHS_FILE
    from busroute.routing.ppo_pairwise_gpu import (
        PAIRWISE_JSONL_PATH,
        PairwisePPOSolver,
        lookup_pairwise_stats,
    )
    from busroute.routing.road_graph import configured_points

    data = RoadDatasetSpec.from_raw(
        BASE_DIR / "nodes_base.parquet",
        BASE_DIR / "edges_base.parquet",
        WIDTHS_FILE,
        configured_points(),
        reduced_dir=REDUCED_DIR,
        use_reduced=True,
    )
    req = RouteRequest.from_departure("P001", "P010", 120.0, departure="08:15", seed=0)
    cache_dir = tmp_path / "pairwise_cache"

    # Default solver never trains on-demand when no pre-generated checkpoint exists.
    strict_solver = PairwisePPOSolver(cache_dir=cache_dir, num_rollouts=2)
    with pytest.raises(ValueError, match="on-demand GPU training is disabled"):
        strict_solver.solve_snapshot(req, data=data)

    # Pre-generate one checkpoint offline, then verify default solver loads it cleanly (CPU-only).
    trainer_solver = PairwisePPOSolver(
        cache_dir=cache_dir,
        allow_train=True,
        episodes=8,
        episodes_per_update=4,
        hidden=32,
        num_rollouts=2,
    )
    snap1 = trainer_solver.solve_snapshot(req, data=data)
    assert snap1["route"][0] == "P001" and snap1["route"][-1] == "P010"
    assert snap1["duration_min"] <= 120.0 + 1e-3
    assert snap1["pairwise_stats"]["source"] == "trained_on_demand"
    assert snap1["pairwise_stats"]["slot"] == "morning"
    assert Path(snap1["pairwise_stats"]["checkpoint"]).is_file()

    # Default solver now serves the pre-generated checkpoint with zero training.
    snap2 = strict_solver.solve_snapshot(req, data=data)
    assert snap2["pairwise_stats"]["source"] == "cached"
    assert snap2["pairwise_stats"]["train_seconds"] == 0.0

    # Verify /api/pairwise-stats endpoint serves precomputed Option C JSONL row.
    if PAIRWISE_JSONL_PATH.is_file():
        row = lookup_pairwise_stats("P001", "P010", 8 * 60 + 15)
        assert row is not None and row["slot"] == "morning"
        with TestClient(create_app()) as client:
            resp = client.get("/api/pairwise-stats", params={"start": "P001", "end": "P010", "departure": "08:15"})
            assert resp.status_code == 200
            payload = resp.json()
            assert payload["slot"] == "morning"
            assert payload["stats"]["start"] == "P001"
            assert payload["stats"]["end"] == "P010"
