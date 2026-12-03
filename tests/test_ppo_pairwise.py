"""Kiểm thử huấn luyện PPO theo từng cặp (O, D, giờ) và chế độ chạy tiếp của CLI."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch

from busroute.routing.ppo_env import REDUCED_DIR, BusRouteEnv, GraphData
from busroute.routing.ppo_train import (
    PAIR_BUDGET_S,
    _rollout_policy_for,
    _sync_rollout_policy,
    pair_feasible,
    resolve_device,
    run_episode,
    train_pair,
)

pytestmark = pytest.mark.skipif(
    not (REDUCED_DIR / "nodes_reduced.parquet").exists(),
    reason="chạy scripts/reduce_graph.py trước",
)

START, END, MINUTE = "P001", "P010", 8 * 60


@pytest.fixture(scope="module")
def graph():
    """Nạp một lần ``GraphData`` cho toàn bộ module kiểm thử."""
    return GraphData.load()


def test_instance_stays_fixed_across_episodes(graph):
    """Mọi episode phải bắt đầu cùng O, D, giờ và ngân sách 2 giờ; không quá max_steps."""
    env = BusRouteEnv(graph, max_episode_steps=512)
    opts = {"start": START, "end": END, "start_minute": MINUTE, "budget_s": PAIR_BUDGET_S}
    model = train_pair(
        graph, START, END, MINUTE, episodes=2, episodes_per_update=2, hidden=16, batch_size=64,
        update_passes=1,
    )
    assert model["n_episodes"] == 2
    for seed in range(3):
        _, info = env.reset(seed=seed, options=opts)
        assert info["start_name"] == graph.poi_names[graph.poi_by_id[START]]
        assert info["end_name"] == graph.poi_names[graph.poi_by_id[END]]
        assert info["budget_min"] == pytest.approx(120.0)
        assert env.start_minute == MINUTE


def test_train_pair_min_max_and_max_steps(graph):
    """min <= max, min >= đường thẳng, thời gian <= 120 phút và số step <= max_steps."""
    res = train_pair(
        graph, START, END, MINUTE, episodes=8, episodes_per_update=4, hidden=16,
        batch_size=64, update_passes=1, max_steps=512,
    )
    assert res["n_episodes"] == 8
    assert res["n_success"] == len(res["travel_times_min"])
    if res["n_success"]:
        assert res["min_min"] <= res["max_min"] <= 120.0 + 1e-6
        assert res["min_min"] >= res["direct_min"] - 1e-6
        assert res["status"] == "ok"
    else:
        assert res["status"] == "no_success" and res["min_min"] is None


def test_run_episode_respects_max_steps(graph):
    """Cắt episode ở max_steps khi chưa tới đích (mạng chưa học)."""
    env = BusRouteEnv(graph, max_episode_steps=5)
    from busroute.routing.ppo_train import _build_model

    m = _build_model(graph, env, {"max_episode_steps": 5}, hidden=16, learning_rate=3e-4, seed=0,
                     device=torch.device("cpu"))
    ep = run_episode(env, m.policy, seed=0,
                     options={"start": START, "end": END, "start_minute": MINUTE, "budget_s": PAIR_BUDGET_S})
    assert ep["info"]["steps"] <= 5


def test_pair_feasible_rejects_same_point_and_tiny_budget(graph):
    assert not pair_feasible(graph, START, START, MINUTE)
    assert not pair_feasible(graph, START, END, MINUTE, budget_s=1.0)


def test_resolve_device_and_sync_helper(graph):
    assert resolve_device("cpu").type == "cpu"
    assert resolve_device("auto").type in {"cpu", "cuda"}
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError):
            resolve_device("cuda")
    from busroute.routing.ppo_train import _build_model

    env = BusRouteEnv(graph)
    m = _build_model(graph, env, {}, hidden=16, learning_rate=3e-4, seed=0, device=torch.device("cpu"))
    pol = _rollout_policy_for(m, graph, env, {}, hidden=16, learning_rate=3e-4, seed=0)
    assert pol is m.policy  # trên CPU không nhân bản
    _sync_rollout_policy(m, pol)  # no-op, không lỗi


@pytest.mark.skipif(not torch.cuda.is_available(), reason="cần CUDA")
def test_cuda_update_syncs_cpu_rollout_policy(graph):
    res = train_pair(graph, START, END, MINUTE, episodes=4, episodes_per_update=2, hidden=16,
                     batch_size=64, update_passes=1, device="cuda")
    assert res["n_episodes"] == 4


def _load_cli():
    path = Path(__file__).resolve().parents[1] / "scripts" / "ppo_pairwise_train.py"
    spec = importlib.util.spec_from_file_location("ppo_pairwise_cli", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ppo_pairwise_cli"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_cli_resume_skips_done_keys(tmp_path):
    """Chạy lần 2 với cùng tham số không chạy lại job đã có trong JSONL."""
    cli = _load_cli()
    out = tmp_path / "r.jsonl"
    argv = ["--pairs", f"{START}:{END}", "--times", "08:00", "--episodes", "4",
            "--episodes-per-update", "4", "--out", str(out)]
    cli.main(argv)
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["time"] == "08:00" and rows[0]["n_episodes"] == 4
    assert "travel_times_min" not in rows[0]
    cli.main(argv)
    assert len(out.read_text().splitlines()) == 1
