"""Kiểm thử môi trường, huấn luyện và suy luận PPO ở mức waypoint."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from busroute.graph.ab_estimator import PARAMS_FILE
from busroute.routing.ppo_waypoint import (
    WaypointBusEnv,
    WaypointTable,
    evaluate_waypoint,
    infer_waypoint_route,
    train_waypoint,
)
from busroute.routing.road_dijkstra import road_widths
from busroute.routing.road_graph import RoadGraph


@pytest.fixture
def waypoint_road_env(tmp_path: Path) -> dict:
    """Tạo ``RoadGraph`` và ``WaypointTable`` nhỏ để kiểm thử nhanh."""
    pytest.importorskip("sb3_contrib")

    nodes = pd.DataFrame(
        [
            (0, 16.000, 108.000),
            (1, 16.000, 108.006),
            (2, 16.003, 108.003),
            (3, 16.006, 108.003),
        ],
        columns=["node_idx", "lat", "lon"],
    )
    edges = pd.DataFrame(
        [
            (0, 1, "Direct", 600.0),
            (1, 0, "Return", 600.0),
            (0, 2, "To P", 450.0),
            (2, 1, "From P", 450.0),
            (2, 3, "To Q", 330.0),
            (3, 2, "Back Q", 330.0),
            (3, 1, "From Q", 670.0),
            (0, 3, "To Q Direct", 900.0),
        ],
        columns=["from_idx", "to_idx", "road_name", "length_m"],
    )
    nodes_path = tmp_path / "nodes.parquet"
    edges_path = tmp_path / "edges.parquet"
    widths_path = tmp_path / "widths.csv"
    nodes.to_parquet(nodes_path)
    edges.to_parquet(edges_path)
    widths_path.write_text(
        "Tên đường,Chiều rộng mặt (m)\nDirect,4\nReturn,8\nTo P,8\nFrom P,8\nTo Q,8\nBack Q,8\nFrom Q,8\n",
        encoding="utf-8-sig",
    )
    points = [
        {
            "id": "H01",
            "name": "Start",
            "kind": "hub",
            "score": 0.0,
            "lat": 16.000,
            "lon": 108.000,
        },
        {
            "id": "H02",
            "name": "End",
            "kind": "hub",
            "score": 0.0,
            "lat": 16.000,
            "lon": 108.006,
        },
        {
            "id": "P001",
            "name": "P1",
            "kind": "poi",
            "score": 5.0,
            "lat": 16.003,
            "lon": 108.003,
        },
        {
            "id": "P002",
            "name": "P2",
            "kind": "poi",
            "score": 7.0,
            "lat": 16.006,
            "lon": 108.003,
        },
    ]
    params = json.loads(Path(PARAMS_FILE).read_text(encoding="utf-8"))
    road_graph = RoadGraph(
        nodes, edges, road_widths(widths_path), points, time_params=params
    )
    table = WaypointTable.from_road_graph(road_graph)
    return {
        "road_graph": road_graph,
        "table": table,
        "nodes_path": nodes_path,
        "edges_path": edges_path,
        "widths_path": widths_path,
        "points": points,
    }


def test_waypoint_env_masking_and_invalid_action(waypoint_road_env: dict) -> None:
    """``WaypointBusEnv`` chỉ mở POI kịp đường về và từ chối hành động bị che."""
    env = WaypointBusEnv(waypoint_road_env["table"])
    obs, info = env.reset(
        seed=0,
        options={"start": "H01", "end": "H02", "start_minute": 480, "budget_s": 600.0},
    )
    assert obs.shape == env.observation_space.shape
    assert info["start"] == "H01" and info["end"] == "H02"
    mask = env.action_masks()
    assert mask[-1]  # luôn về thẳng đích được

    # Khi ngân sách chỉ đủ đi thẳng, hai POI trung gian có thể bị che; thử hành động hợp lệ tới đích.
    _, _, terminated, _, step_info = env.step(int(env.finish_action))
    assert terminated is True
    assert step_info["success"] == 1.0


def test_waypoint_ppo_train_eval_and_infer_snapshot(
    waypoint_road_env: dict, tmp_path: Path
) -> None:
    """Huấn luyện nhanh 2 epoch và suy luận ``RouteSnapshot`` khớp ``RoadGraph``."""
    table = waypoint_road_env["table"]
    ckpt = tmp_path / "wp_ppo.zip"
    model = train_waypoint(
        table,
        epochs=2,
        episodes_per_epoch=4,
        update_passes=1,
        batch_size=4,
        hidden=8,
        seed=0,
        checkpoint=ckpt,
        log=lambda *_: None,
    )
    assert ckpt.is_file()

    metrics = evaluate_waypoint(table, "ppo", model=model, episodes=3, seed=42)
    assert metrics["success_rate"] == pytest.approx(1.0)

    snap = infer_waypoint_route(
        waypoint_road_env["nodes_path"],
        waypoint_road_env["edges_path"],
        waypoint_road_env["widths_path"],
        waypoint_road_env["points"],
        "H01",
        "H02",
        ckpt,
        budget_min=10.0,
        start_minute=480,
    )
    assert snap["route"][0] == "H01" and snap["route"][-1] == "H02"
    assert snap["duration_min"] <= 10.0 + 1e-6
    assert snap["instructions"]

    # Best-of-N rollouts phải tất định theo seed và không kém hơn 1-shot deterministic.
    snap_n1 = infer_waypoint_route(
        waypoint_road_env["nodes_path"],
        waypoint_road_env["edges_path"],
        waypoint_road_env["widths_path"],
        waypoint_road_env["points"],
        "H01",
        "H02",
        ckpt,
        budget_min=10.0,
        start_minute=480,
        seed=5,
        num_rollouts=4,
    )
    snap_n2 = infer_waypoint_route(
        waypoint_road_env["nodes_path"],
        waypoint_road_env["edges_path"],
        waypoint_road_env["widths_path"],
        waypoint_road_env["points"],
        "H01",
        "H02",
        ckpt,
        budget_min=10.0,
        start_minute=480,
        seed=5,
        num_rollouts=4,
    )
    assert snap_n1 == snap_n2
    assert snap_n1["score"] >= snap["score"] - 1e-9


def test_waypoint_attention_policy_equivariance_and_obs_parity(
    waypoint_road_env: dict, tmp_path: Path
) -> None:
    """``WaypointAttentionPolicy`` bất biến hoán vị POI và khớp quan sát với ``PoiPPOSolver`` cả chế độ cũ lẫn pairwise."""
    import numpy as np
    import torch
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.vec_env import DummyVecEnv

    from busroute.routing.base import RouteRequest
    from busroute.routing.ppo_policies import WaypointAttentionPolicy
    from busroute.routing.ppo_waypoint import (
        WAYPOINT_CAND_FEATURES,
        WAYPOINT_GLOBAL_FEATURES,
        PoiPPOSolver,
        infer_waypoint_pairwise,
    )
    from busroute.routing.road_graph import RoadProblem
    from busroute.routing.road_metaheuristics import PoiContext

    table: WaypointTable = waypoint_road_env["table"]
    road_graph: RoadGraph = waypoint_road_env["road_graph"]
    n_poi = len(table.poi_ids)
    perm = list(reversed(range(n_poi)))
    problem = RoadProblem(
        road_graph, "H01", "H02", 10.0, start_minute=480, all_pois=True
    )

    # 1. Chế độ tương thích checkpoint cũ (không có ma trận pairwise).
    env_legacy = WaypointBusEnv(table, include_pairwise=False)
    obs_legacy, _ = env_legacy.reset(
        seed=0,
        options={"start": "H01", "end": "H02", "start_minute": 480, "budget_s": 600.0},
    )
    obs_prob_leg, mask_prob_leg = PoiPPOSolver._problem_observation(
        problem,
        table.poi_ids,
        table.poi_bits,
        "H01",
        0.0,
        int(road_graph.node_mask(road_graph.snapped["H01"])),
        0,
        include_pairwise=False,
    )
    assert np.array_equal(mask_prob_leg, env_legacy.action_masks())
    assert np.allclose(obs_prob_leg, obs_legacy, atol=1e-5)

    model_leg = MaskablePPO(
        WaypointAttentionPolicy,
        DummyVecEnv([lambda: WaypointBusEnv(table, include_pairwise=False)]),
        policy_kwargs={
            "hidden_dim": 16,
            "num_heads": 4,
            "cand_features": WAYPOINT_CAND_FEATURES,
            "global_features": WAYPOINT_GLOBAL_FEATURES,
            "use_pairwise_bias": False,
        },
        seed=0,
        device="cpu",
    )
    assert infer_waypoint_pairwise(model_leg, n_poi) is False
    ckpt_leg = tmp_path / "wp_legacy.zip"
    model_leg.save(ckpt_leg)
    reloaded_leg = MaskablePPO.load(ckpt_leg, device="cpu")
    res_leg = PoiPPOSolver(ckpt_leg, model=reloaded_leg, num_rollouts=2).solve(
        PoiContext(road_graph=road_graph, problem=problem),
        RouteRequest(start="H01", end="H02", budget_min=10.0, start_minute=480),
    )
    assert res_leg.route[0] == "H01" and res_leg.route[-1] == "H02"

    # 2. Chế độ pairwise mới (use_pairwise_bias=True): khớp obs, bất biến hoán vị đồng thời hàng/cột và lưu/nạp.
    env_pair = WaypointBusEnv(table, include_pairwise=True)
    obs_env, _ = env_pair.reset(
        seed=0,
        options={"start": "H01", "end": "H02", "start_minute": 480, "budget_s": 600.0},
    )
    obs_prob, mask_prob = PoiPPOSolver._problem_observation(
        problem,
        table.poi_ids,
        table.poi_bits,
        "H01",
        0.0,
        int(road_graph.node_mask(road_graph.snapped["H01"])),
        0,
        include_pairwise=True,
    )
    assert np.array_equal(mask_prob, env_pair.action_masks())
    assert np.allclose(obs_prob, obs_env, atol=1e-5)

    model = MaskablePPO(
        WaypointAttentionPolicy,
        DummyVecEnv([lambda: WaypointBusEnv(table, include_pairwise=True)]),
        policy_kwargs={
            "hidden_dim": 16,
            "num_heads": 4,
            "cand_features": WAYPOINT_CAND_FEATURES,
            "global_features": WAYPOINT_GLOBAL_FEATURES,
            "use_pairwise_bias": True,
        },
        seed=0,
        device="cpu",
    )
    assert infer_waypoint_pairwise(model, n_poi) is True
    obs_t = torch.as_tensor(obs_env, dtype=torch.float32).unsqueeze(0)
    cand_end = n_poi * WAYPOINT_CAND_FEATURES
    glob_end = cand_end + WAYPOINT_GLOBAL_FEATURES
    cand_block = obs_t[:, :cand_end].reshape(1, n_poi, WAYPOINT_CAND_FEATURES)
    glob_block = obs_t[:, cand_end:glob_end]
    pair_block = obs_t[:, glob_end:].reshape(1, n_poi, n_poi)
    perm_pair = pair_block[:, perm, :][:, :, perm].reshape(1, -1)
    perm_obs = torch.cat(
        [cand_block[:, perm, :].reshape(1, -1), glob_block, perm_pair], dim=-1
    )

    with torch.no_grad():
        logits_orig = model.policy.mlp_extractor.forward_actor(obs_t)[0]
        logits_perm = model.policy.mlp_extractor.forward_actor(perm_obs)[0]
        val_orig = model.policy.predict_values(obs_t)
        val_perm = model.policy.predict_values(perm_obs)
    assert torch.allclose(logits_perm[:n_poi], logits_orig[:n_poi][perm], atol=1e-5)
    assert torch.allclose(logits_perm[n_poi], logits_orig[n_poi], atol=1e-5)
    assert torch.allclose(val_perm, val_orig, atol=1e-5)

    ckpt = tmp_path / "wp_equiv.zip"
    model.save(ckpt)
    reloaded = MaskablePPO.load(ckpt, device="cpu")
    with torch.no_grad():
        assert torch.allclose(
            reloaded.policy.mlp_extractor.forward_actor(obs_t),
            logits_orig.unsqueeze(0),
            atol=1e-6,
        )


def test_best_of_n_ranks_after_polish(
    waypoint_road_env: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Best-of-N phải xếp hạng SAU hậu kỳ, nếu không thêm rollout có thể làm giảm điểm."""
    from types import SimpleNamespace

    import busroute.routing.ppo_waypoint as wp
    from busroute.routing.base import RouteRequest
    from busroute.routing.road_graph import RoadProblem
    from busroute.routing.road_metaheuristics import PoiContext

    road_graph: RoadGraph = waypoint_road_env["road_graph"]
    problem = RoadProblem(
        road_graph, "H01", "H02", 40.0, start_minute=480, all_pois=True
    )
    n_poi = len(waypoint_road_env["table"].poi_ids)
    dummy_model = SimpleNamespace(
        action_space=SimpleNamespace(n=n_poi + 1),
        observation_space=SimpleNamespace(
            shape=(n_poi * wp.WAYPOINT_CAND_FEATURES + wp.WAYPOINT_GLOBAL_FEATURES,)
        ),
    )
    monkeypatch.setattr(wp, "infer_waypoint_pairwise", lambda _model, _n: False)

    def result(score: float) -> SimpleNamespace:
        return SimpleNamespace(
            score=score, duration_s=0.0, weighted_m=0.0, distance_m=0.0, quality=score
        )

    raw = iter([result(100.0), result(99.0)])
    monkeypatch.setattr(wp.PoiPPOSolver, "_rollout_once", lambda *a, **k: next(raw))
    # Seed A has the better raw return but polishes worse than seed B.
    polished = {100.0: 90.0, 99.0: 95.0}
    monkeypatch.setattr(
        wp.PoiPPOSolver,
        "_polish_route",
        lambda _self, _problem, seed, **_k: result(polished[seed.score]),
    )

    solver = wp.PoiPPOSolver(
        tmp_path / "unused.zip", model=dummy_model, num_rollouts=2, local_search=True
    )
    best = solver.solve(
        PoiContext(road_graph=road_graph, problem=problem),
        RouteRequest(start="H01", end="H02", budget_min=40.0, start_minute=480, seed=0),
    )
    assert best.score == 95.0


def test_waypoint_polish_and_arrival_slot_feasibility(waypoint_road_env: dict) -> None:
    """Kiểm tra hậu kỳ ``_polish_route`` không làm giảm chất lượng và mask POI dùng đúng khung giờ tới."""
    from busroute.routing.ppo_waypoint import PoiPPOSolver
    from busroute.routing.road_graph import RoadProblem
    from busroute.routing.road_metaheuristics import PoiACOSolver

    table: WaypointTable = waypoint_road_env["table"]
    road_graph: RoadGraph = waypoint_road_env["road_graph"]

    # 1. Hậu kỳ từ lộ trình thẳng phải giữ ngân sách và không kém hơn trước khi tối ưu.
    problem = RoadProblem(
        road_graph, "H01", "H02", 40.0, start_minute=480, all_pois=True
    )
    polished = PoiPPOSolver._polish_route(problem, problem.direct)
    assert PoiACOSolver._result_key(polished) >= PoiACOSolver._result_key(
        problem.direct
    )
    assert polished.duration_s <= problem.budget_s + 1e-6
    assert polished.score >= 5.0

    # 2. Xuất phát ở 10:29 (phút 629) khiến chặng tới POI vượt qua ranh giới 10:30 sang ``ban_noon``.
    # Nếu đường về ở ``ban_noon`` quá chậm, candidate phải bị che trong action mask.
    mod_dur = {slot: arr.copy() for slot, arr in table.dur.items()}
    p1_idx = table.point_index["P001"]
    h2_idx = table.point_index["H02"]
    mod_dur["morning"][p1_idx, h2_idx] = 60.0
    mod_dur["ban_noon"][p1_idx, h2_idx] = 5000.0
    mod_table = WaypointTable(
        point_ids=table.point_ids,
        poi_ids=table.poi_ids,
        poi_bits=table.poi_bits,
        poi_scores=table.poi_scores,
        snapped_nodes=table.snapped_nodes,
        node_poi_masks=table.node_poi_masks,
        dur=mod_dur,
        dist=table.dist,
        narrow=table.narrow,
        masks=table.masks,
    )
    env = WaypointBusEnv(mod_table)
    env.reset(
        seed=0,
        options={"start": "H01", "end": "H02", "start_minute": 629, "budget_s": 600.0},
    )
    p1_action = mod_table.poi_ids.index("P001")
    assert not env.action_masks()[p1_action]
