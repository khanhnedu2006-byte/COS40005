"""Môi trường Gymnasium cho PPO: xe buýt đi từng cạnh trên đồ thị đường đã rút gọn.

Khái niệm (rất quan trọng khi đọc code):
  * EPISODE = một chuyến đi trọn vẹn từ POI xuất phát A tới POI đích B, gồm giờ
    khởi hành và ngân sách thời gian; xe đi cho tới khi tới B (hoặc hết ngân sách/bước).
  * STEP = một quyết định tại nút hiện tại: chọn 1 trong tối đa K cạnh đi ra.
  * Phần thưởng: + điểm POI khi lần đầu đi qua nút chứa POI, - chi phí thời gian,
    - phạt đường hẹp / chưa rõ bề rộng, + thưởng định hình tiến tới POI trung gian,
    + thưởng khi tới B đúng hạn, - phạt khi thất bại.
  * Huấn luyện theo lô episode (xem ``ppo_train.py``): chạy N episode trọn vẹn mà KHÔNG
    cập nhật mạng, rồi học MỘT LƯỢT trên toàn bộ step của N episode đó, rồi lặp lại.

Ràng buộc "phải về được B trong ngân sách" được cài vào ACTION MASK: cạnh nào khiến
không còn kịp về B (theo đường ngắn nhất tới B) bị che. Nhờ vậy mọi episode đều kết
thúc hợp lệ và agent chỉ phải học cách GOM THÊM POI trong thời gian dư trên các tuyến
đường đủ rộng cho xe 45 chỗ.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from busroute.graph.ab_estimator import GROUP_OF, PARAMS_FILE, SLOTS
from busroute.routing.road_dijkstra import road_widths
from busroute.routing.road_graph import configured_points, snap_points
from busroute.utils.geo import normalize_road_name
from busroute.utils.timeslots import slot_of

ROOT = Path(__file__).resolve().parents[3]
BASE_DIR = ROOT / "data" / "stage1"
REDUCED_DIR = ROOT / "data" / "stage1_reduced"
FINAL_DIR = ROOT / "data" / "final"
WIDTHS_FILE = ROOT / "data" / "final" / "duong_pho_clean.csv"

# Ngưỡng bề rộng đường cho xe du lịch 45 chỗ (khớp với RoadGraph).
NARROW_WIDTH_M = 5.5
DEFAULT_WIDTH_M = 7.5
MAX_WIDTH_NORM_M = 15.0

# Bộ dataset mới (data/final): cấp đường thay cho bề rộng mét.
SIZE_LEVELS = ("big", "medium", "small", "local")
# Bề rộng đại diện (giữa ngưỡng của từng cấp) chỉ dùng làm đặc trưng quan sát.
LEVEL_WIDTH_M = {"big": 15.0, "medium": 11.5, "small": 8.0, "local": 6.0}
# Reward theo cấp đường (điểm / km): đường to cộng, đường bé trừ nặng.
DEFAULT_LEVEL_REWARD_PER_KM = {"big": 0.1, "medium": 0.0, "small": -0.5, "local": -2.0}
BAN_SLOTS = ("ban_noon", "ban_evening")
# Thời gian "vô cực" cho cạnh bị cấm: hữu hạn để tensor không sinh NaN, đủ lớn để luôn bị che.
BANNED_TIME_S = 1.0e7



def _slot_change_tables() -> tuple[np.ndarray, list[str]]:
    """Theo phút trong ngày: số phút tới lần đổi khung giờ kế tiếp và tên khung giờ đó."""
    mins = np.zeros(1440, dtype=np.float64)
    names = [""] * 1440
    for m in range(1440):
        now = slot_of(m)
        for k in range(1, 1441):
            nxt = slot_of((m + k) % 1440)
            if nxt != now:
                mins[m], names[m] = float(k), nxt
                break
    return mins, names


MINS_TO_SLOT_CHANGE, NEXT_SLOT = _slot_change_tables()


def back_with_ban(
    graph: GraphData, target: int, clock_minute: int, sec_in_minute: float,
    t: np.ndarray, to: np.ndarray, back: np.ndarray, margin: float,
) -> np.ndarray:
    """Thời gian về B dùng cho action mask, có tính lần đổi khung giờ sắp tới.

    Nếu (đi cạnh + về B) kéo dài qua lúc đổi khung giờ (ví dụ vào giờ cấm vành đai, hoặc sang
    khung giờ chậm hơn) thì lấy max(thời gian về B bây giờ, thời gian về B ở khung giờ kế tiếp).
    Nhờ vậy xe không chui vào vành đai rồi bị kẹt khi giờ cấm bắt đầu.
    """
    secs_to_change = MINS_TO_SLOT_CHANGE[clock_minute] * 60.0 - sec_in_minute
    cross = t + back * margin > secs_to_change
    if not cross.any():
        return back
    back_next = graph.to_target(NEXT_SLOT[clock_minute], target)[to]
    return np.where(cross, np.maximum(back, back_next), back)


# Số đặc trưng cho mỗi cạnh ứng viên và số đặc trưng toàn cục (kích thước quan sát).
LEGACY_EDGE_FEATURES = 13
EDGE_FEATURES = 15
# 8 đặc trưng gốc + 5 cờ one-hot khung giờ hiện tại (morning, ban_noon, afternoon, ban_evening, night).
GLOBAL_FEATURES = 8 + len(SLOTS)


def infer_edge_features(model: Any, max_degree: int) -> int:
    """Suy ra số đặc trưng mỗi cạnh (13 hoặc 15) từ không gian quan sát của model."""
    obs_shape = tuple(model.observation_space.shape or ())
    if len(obs_shape) != 1 or max_degree < 1:
        raise ValueError(
            f"Unsupported PPO observation shape {obs_shape} for max_degree={max_degree}"
        )
    rem = obs_shape[0] - GLOBAL_FEATURES
    if rem <= 0 or rem % max_degree != 0:
        raise ValueError(
            f"Observation shape {obs_shape} does not align with max_degree={max_degree} "
            f"and GLOBAL_FEATURES={GLOBAL_FEATURES}"
        )
    ef = rem // max_degree
    if ef not in (LEGACY_EDGE_FEATURES, EDGE_FEATURES):
        raise ValueError(
            f"Unsupported per-edge feature count {ef} (expected {LEGACY_EDGE_FEATURES} or {EDGE_FEATURES})"
        )
    return ef


class GraphData:
    """Dữ liệu đồ thị bất biến, dùng chung cho mọi môi trường (không copy qua mỗi bước).

    Cạnh được sắp theo nút đi (CSR): các cạnh đi ra từ nút ``u`` nằm ở
    ``indptr[u] : indptr[u+1]``. Thời gian mỗi cạnh = độ dài × giây/mét của
    (khung giờ, nhóm đường), cùng mô hình thời gian với Web/baseline.
    """

    def __init__(
        self,
        nodes: pd.DataFrame,
        edges: pd.DataFrame,
        points: list[dict[str, Any]],
        params: dict[str, Any],
        widths: dict[str, float] | None = None,
    ) -> None:
        """Khởi tạo cấu trúc mảng CSR, thời gian theo khung giờ và metadata POI/bề rộng.

        Args:
            nodes: Bảng nút rút gọn có các cột ``node_idx``, ``lat``, ``lon``.
            edges: Bảng cạnh rút gọn có ``from_idx``, ``to_idx``, ``length_m``,
                ``road_class`` và tên đường (nếu có).
            points: Danh sách dictionary điểm cấu hình (POI và hub) từ
                ``configured_points()``.
            params: Tham số hiệu chỉnh tốc độ gồm khóa ``s_per_m[slot][group]``.
            widths: Ánh xạ tên đường chuẩn hóa -> bề rộng mặt đường (mét); ``None``
                nếu không có dữ liệu bề rộng.
        """
        self.n = len(nodes)
        edges = edges.sort_values(["from_idx", "to_idx"], kind="stable").reset_index(drop=True)
        self.src = edges.from_idx.to_numpy(np.int64)
        self.dst = edges.to_idx.to_numpy(np.int64)
        self.length = edges.length_m.to_numpy(np.float64)
        self.via_nodes: list[str] = (
            edges["via_nodes"].fillna("").astype(str).tolist()
            if "via_nodes" in edges.columns
            else [""] * len(edges)
        )
        self.indptr = np.r_[0, np.cumsum(np.bincount(self.src, minlength=self.n))]
        self.max_degree = int(np.diff(self.indptr).max())
        self.coords = nodes[["lon", "lat"]].to_numpy()
        self.orig_node_idx: np.ndarray = (
            nodes["orig_node_idx"].to_numpy(np.int64)
            if "orig_node_idx" in nodes.columns
            else np.arange(self.n, dtype=np.int64)
        )

        # Cấp đường (0 big .. 3 local, -1 = không có) khi đồ thị lấy từ data/final.
        self.has_levels = "size_level" in edges.columns
        if self.has_levels:
            level_idx = {name: i for i, name in enumerate(SIZE_LEVELS)}
            self.level = edges.size_level.map(level_idx).fillna(-1).to_numpy(np.int64)
            self.width = (
                edges.size_level.map(LEVEL_WIDTH_M).astype(float).to_numpy(np.float64)
            )
            self.narrow = self.level == level_idx["local"]
        else:
            self.level = np.full(len(edges), -1, dtype=np.int64)

            # Bề rộng mặt đường và nhãn hiển thị từng cạnh (khớp quy tắc của RoadGraph).
            def width_of(name: object) -> float:
                if not widths:
                    return float("nan")
                values = {
                    widths[n]
                    for part in str(name or "").split(" | ")
                    if (n := normalize_road_name(part)) in widths
                }
                return next(iter(values)) if len(values) == 1 else float("nan")

            if "road_name" in edges.columns:
                self.width = edges.road_name.fillna("").map(width_of).to_numpy(np.float64)
            else:
                self.width = np.full(len(edges), np.nan, dtype=np.float64)
            self.narrow = np.isfinite(self.width) & (self.width < NARROW_WIDTH_M)

        self.road_label: list[str] = []
        for row in edges.to_dict("records"):
            label = next(
                (
                    row.get(key)
                    for key in ("road_name_raw", "road_ref", "road_name")
                    if isinstance(row.get(key), str) and row[key].strip()
                ),
                "Unnamed road",
            )
            self.road_label.append(label.strip().replace(" | ", " / "))

        # Thời gian (giây) của từng cạnh theo từng khung giờ.
        if all(f"time_{s}" in edges.columns for s in SLOTS):
            # data/final đã có sẵn giây theo khung giờ; ring_deep bị cấm trong giờ cấm.
            deep = (
                edges["ring_deep"].to_numpy(np.int64) > 0
                if "ring_deep" in edges.columns
                else np.zeros(len(edges), dtype=bool)
            )
            self.time = {}
            for s in SLOTS:
                t = edges[f"time_{s}"].to_numpy(np.float64).copy()
                if s in BAN_SLOTS:
                    t[deep] = BANNED_TIME_S
                self.time[s] = t
        else:
            classes = (
                edges["road_class"]
                if "road_class" in edges.columns
                else pd.Series("residential", index=edges.index)
            )
            group = classes.map(lambda c: GROUP_OF.get(c, "local"))
            self.time = {
                s: self.length * group.map(params["s_per_m"][s]).to_numpy() for s in SLOTS
            }
        # Ma trận ngược (cạnh song song lấy cạnh nhanh nhất) để chạy Dijkstra "về" một nút.
        self._rev = {}
        for s in SLOTS:
            open_edge = self.time[s] < BANNED_TIME_S
            best = (
                pd.DataFrame(
                    {"u": self.src[open_edge], "v": self.dst[open_edge], "t": self.time[s][open_edge]}
                )
                .groupby(["u", "v"], as_index=False)
                .t.min()
            )
            # Đảo chiều: dijkstra từ B trên đồ thị ngược cho ra thời gian đi TỚI B.
            self._rev[s] = csr_matrix((best.t, (best.v, best.u)), shape=(self.n, self.n))
        self._to_target: dict[tuple[str, int], np.ndarray] = {}

        # POI / hub được snap vào nút của đồ thị rút gọn.
        snapped, _, _ = snap_points(nodes.reset_index(drop=True), points)
        self.point_by_id: dict[str, tuple[int, str]] = {
            p["id"]: (int(snapped[p["id"]]), str(p["name"]))
            for p in points
            if p["id"] in snapped
        }
        self.hubs = [snapped[p["id"]] for p in points if p["kind"] == "hub" and p["id"] in snapped]
        self.hub_names: dict[int, str] = {
            snapped[p["id"]]: p["name"]
            for p in points
            if p["kind"] == "hub" and p["id"] in snapped
        }
        poi = [p for p in points if p["kind"] == "poi" and p["id"] in snapped]
        self.poi_ids = [p["id"] for p in poi]
        self.poi_names = [p["name"] for p in poi]
        self.poi_by_id = {p["id"]: i for i, p in enumerate(poi)}
        self.poi_node = np.array([snapped[p["id"]] for p in poi], dtype=np.int64)
        self.poi_score = np.array([float(p["score"]) for p in poi])
        # Nút -> các chỉ số POI nằm ở nút đó.
        self.pois_at: dict[int, list[int]] = {}
        for i, node in enumerate(self.poi_node):
            self.pois_at.setdefault(int(node), []).append(i)

        unique_nodes, inv = np.unique(self.poi_node, return_inverse=True)
        self._unique_poi_nodes: np.ndarray = unique_nodes.astype(np.int64, copy=False)
        unique_masks = [0] * len(self._unique_poi_nodes)
        for poi_idx, u_idx in enumerate(inv):
            unique_masks[int(u_idx)] |= 1 << poi_idx
        self._unique_poi_masks: tuple[int, ...] = tuple(unique_masks)
        self._poi_dist_table: dict[str, np.ndarray] = {}

    @classmethod
    def load(
        cls,
        directory: Path = FINAL_DIR,
        widths_path: Path | None = WIDTHS_FILE,
        *,
        full_graph: bool = False,
    ) -> GraphData:
        """Nạp đồ thị đường: mặc định bộ ``data/final`` (road_nodes/road_edges/pois).

        Args:
            directory: ``data/final`` (có ``road_edges.csv``) hoặc thư mục parquet rút gọn cũ.
            widths_path: CSV bề rộng đường, chỉ dùng cho đồ thị parquet cũ.
            full_graph: Nếu ``True``, nạp đồ thị gốc ``data/stage1/{nodes,edges}_base.parquet``.

        Returns:
            Thực thể ``GraphData`` đã sẵn sàng dùng chung cho các môi trường.
        """
        directory = Path(directory)
        if not full_graph and (directory / "road_edges.csv").exists():
            return cls.load_final(directory)
        if full_graph:
            nodes = pd.read_parquet(BASE_DIR / "nodes_base.parquet")
            edges = pd.read_parquet(BASE_DIR / "edges_base.parquet")
        else:
            if not (directory / "edges_reduced.parquet").exists():
                directory = REDUCED_DIR
            nodes = pd.read_parquet(directory / "nodes_reduced.parquet")
            edges = pd.read_parquet(directory / "edges_reduced.parquet")
        params = json.loads(Path(PARAMS_FILE).read_text(encoding="utf-8"))
        widths = (
            road_widths(widths_path)
            if widths_path is not None and Path(widths_path).exists()
            else None
        )
        return cls(nodes, edges, configured_points(), params, widths=widths)

    @classmethod
    def load_final(cls, directory: Path = FINAL_DIR) -> GraphData:
        """Nạp bộ dataset RL mới: thời gian theo khung giờ, ``size_level``, ``ring_deep``.

        Điểm POI lấy từ ``configs`` (tọa độ) và điểm số ghi đè theo ``pois.csv``.
        """
        directory = Path(directory)
        nodes = pd.read_csv(directory / "road_nodes.csv", encoding="utf-8-sig")
        edges = pd.read_csv(
            directory / "road_edges.csv", encoding="utf-8-sig", dtype={"pois_passed": str}
        )
        node_pos = pd.Series(np.arange(len(nodes)), index=nodes.node_id.to_numpy())
        nodes = pd.DataFrame(
            {
                "node_idx": np.arange(len(nodes)),
                "lat": nodes.lat.to_numpy(),
                "lon": nodes.lon.to_numpy(),
                "orig_node_idx": nodes.node_id.to_numpy(),
            }
        )
        edges = edges.assign(
            from_idx=node_pos.loc[edges.from_node].to_numpy(),
            to_idx=node_pos.loc[edges.to_node].to_numpy(),
        )
        points = configured_points()
        pois_csv = directory / "pois.csv"
        if pois_csv.exists():
            scores = (
                pd.read_csv(pois_csv, encoding="utf-8-sig").set_index("point_id").score.to_dict()
            )
            for p in points:
                if p["kind"] == "poi" and p["id"] in scores:
                    p["score"] = float(scores[p["id"]])
        return cls(nodes, edges, points, params={}, widths=None)

    def node_label(self, node: int) -> str:
        """Trả về nhãn dễ đọc của một nút (ưu tiên tên POI, rồi tên hub, cuối cùng Node #id).

        Args:
            node: Chỉ số nút (0..N-1) trong đồ thị rút gọn.

        Returns:
            Tên các POI tại nút (nối bằng `` / `` nếu trùng nút), tên hub, hoặc
            ``"Node #<node>"``.
        """
        if node in self.pois_at:
            return " / ".join(self.poi_names[i] for i in self.pois_at[node])
        if node in self.hub_names:
            return self.hub_names[node]
        return f"Node #{node}"

    def to_target(self, slot: str, target: int) -> np.ndarray:
        """Tính thời gian ngắn nhất (giây) từ MỌI nút tới ``target`` trong khung giờ ``slot``.

        Args:
            slot: Tên khung giờ (một trong ``SLOTS``).
            target: Chỉ số nút đích B trong đồ thị rút gọn.

        Returns:
            Mảng 1D độ dài ``n`` chứa thời gian đi ngắn nhất (giây) tới ``target``.
        """
        key = (slot, target)
        if key not in self._to_target:
            self._to_target[key] = dijkstra(self._rev[slot], directed=True, indices=target)
        return self._to_target[key]

    def to_nearest(self, slot: str, nodes: np.ndarray) -> np.ndarray:
        """Tính thời gian ngắn nhất (giây) từ mỗi nút tới nút gần nhất trong ``nodes``.

        Args:
            slot: Tên khung giờ (một trong ``SLOTS``).
            nodes: Mảng chỉ số các nút mục tiêu (thường là các POI chưa ghé).

        Returns:
            Mảng 1D độ dài ``n`` chứa thời gian ngắn nhất tới tập ``nodes`` (``inf`` nếu rỗng).
        """
        if len(nodes) == 0:
            return np.full(self.n, np.inf)
        return dijkstra(self._rev[slot], directed=True, indices=nodes, min_only=True)

    def poi_distance_table(self, slot: str) -> np.ndarray:
        """Trả về mảng C-contiguous ``(n, U)`` thời gian ngắn nhất tới từng nút POI duy nhất."""
        table = self._poi_dist_table.get(slot)
        if table is None:
            if len(self._unique_poi_nodes) == 0:
                table = np.empty((self.n, 0), dtype=np.float64)
            else:
                raw = dijkstra(self._rev[slot], directed=True, indices=self._unique_poi_nodes)
                if raw.ndim == 1:
                    raw = raw[np.newaxis, :]
                # float32 giống bản GPU để so khoảng cách (gần bằng nhau) cho kết quả y hệt.
                table = np.ascontiguousarray(raw.T, dtype=np.float32)
            self._poi_dist_table[slot] = table
        return table

    def active_poi_rows(self, collected_mask: int, end_node: int) -> np.ndarray:
        """Trả về chỉ số cột (trong ``poi_distance_table``) của các nút POI trung gian chưa thu thập."""
        rows = [
            idx
            for idx, mask in enumerate(self._unique_poi_masks)
            if (mask & ~collected_mask) and int(self._unique_poi_nodes[idx]) != end_node
        ]
        return np.asarray(rows, dtype=np.int64)

    def active_poi_rows_and_scores(
        self, collected_mask: int, end_node: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Trả về cặp ``(active_rows, scores)`` cho các nút POI trung gian chưa thu thập."""
        rows: list[int] = []
        scores: list[float] = []
        for idx, mask in enumerate(self._unique_poi_masks):
            node = int(self._unique_poi_nodes[idx])
            remaining = mask & ~collected_mask
            if remaining and node != end_node:
                rows.append(idx)
                scores.append(
                    sum(
                        float(self.poi_score[p_idx])
                        for p_idx in self.pois_at.get(node, ())
                        if remaining & (1 << p_idx)
                    )
                )
        return np.asarray(rows, dtype=np.int64), np.asarray(scores, dtype=np.float64)

    def nearest_poi_at(
        self,
        slot: str,
        nodes: int | np.ndarray,
        active_rows: np.ndarray,
    ) -> float | np.ndarray:
        """Tra nhanh thời gian tới POI trung gian gần nhất chỉ tại các nút ``nodes`` (khớp ``to_nearest``)."""
        table = self.poi_distance_table(slot)
        if np.ndim(nodes) == 0:
            if len(active_rows) == 0:
                return float("inf")
            return float(table[int(nodes), active_rows].min())
        node_arr = np.asarray(nodes, dtype=np.int64)
        if len(active_rows) == 0:
            return np.full(len(node_arr), np.inf, dtype=np.float64)
        return table[node_arr][:, active_rows].min(axis=1)


class BusRouteEnv(gym.Env):
    """Một chuyến xe POI -> POI: mỗi step chọn một cạnh đi ra trên đồ thị đường."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        graph: GraphData,
        *,
        edge_features: int = EDGE_FEATURES,
        max_episode_steps: int = 1000,
        budget_factor: tuple[float, float] = (1.2, 6.0),
        min_extra_min: float = 10.0,
        max_extra_min: float = 60.0,
        max_budget_min: float = 240.0,
        include_hubs: bool = True,
        time_penalty: float = 0.01,
        progress_coef: float = 0.02,
        revisit_penalty: float = 0.02,
        u_turn_penalty: float = 0.0,
        narrow_penalty: float = 1.0,
        unknown_width_penalty: float = 0.05,
        success_bonus: float = 1.0,
        fail_penalty: float = 5.0,
        safety_margin: float = 1.05,
        gamma: float = 0.995,
        level_reward_per_km: dict[str, float] | None = None,
    ) -> None:
        """Khởi tạo môi trường định tuyến từng cạnh cho xe du lịch 45 chỗ.

        Args:
            graph: Dữ liệu đồ thị rút gọn bất biến dùng chung.
            edge_features: Số đặc trưng mỗi cạnh (``15`` mặc định, hoặc ``13`` cho checkpoint cũ).
            max_episode_steps: Số step tối đa mỗi episode trước khi bị cắt (truncated).
            budget_factor: Khoảng nhân ``(min, max)`` so với thời gian đi thẳng A -> B.
            min_extra_min: Số phút cộng thêm tối thiểu vào ngân sách thời gian.
            max_extra_min: Số phút cộng thêm tối đa vào ngân sách thời gian.
            max_budget_min: Trần ngân sách thời gian tối đa khi lấy mẫu ngẫu nhiên (phút).
            include_hubs: Nếu ``True``, lấy mẫu cả hub lẫn POI làm điểm đầu/cuối khi train.
            time_penalty: Điểm trừ cho mỗi phút di chuyển trên cạnh.
            progress_coef: Hệ số thưởng định hình khi tiến gần POI trung gian gần nhất.
            revisit_penalty: Điểm trừ khi quay lại nút đã đi qua trong cùng episode.
            u_turn_penalty: Điểm trừ khi quay ngược lại nút liền trước mà không mới gom POI.
            narrow_penalty: Điểm trừ cơ sở cho mỗi km đi qua đường hẹp (< 5.5 m).
            unknown_width_penalty: Điểm trừ nhẹ cho mỗi km đi qua đường chưa rõ bề rộng.
            success_bonus: Điểm thưởng khi đến đích B trong ngân sách thời gian.
            fail_penalty: Điểm phạt khi quá hạn hoặc hết số step tối đa mà chưa tới B.
            safety_margin: Hệ số dự phòng thời gian về B trong action mask.
            gamma: Hệ số chiết khấu của PPO, dùng cho shaping chuẩn ``gamma*Phi(s') - Phi(s)``.
            level_reward_per_km: Reward mỗi km theo ``size_level`` (chỉ với data/final).
        """
        super().__init__()
        if edge_features not in (LEGACY_EDGE_FEATURES, EDGE_FEATURES):
            raise ValueError(
                f"edge_features must be {LEGACY_EDGE_FEATURES} or {EDGE_FEATURES}, got {edge_features}"
            )
        self.g = graph
        self.edge_features = int(edge_features)
        self.K = graph.max_degree
        self.max_steps = max_episode_steps
        self.budget_factor = budget_factor
        self.min_extra_s = min_extra_min * 60.0
        self.max_extra_s = max(max_extra_min, min_extra_min) * 60.0
        self.max_budget_s = max_budget_min * 60.0
        self.include_hubs = include_hubs
        self.time_penalty, self.progress_coef = time_penalty, progress_coef
        self.revisit_penalty = revisit_penalty
        self.u_turn_penalty = u_turn_penalty
        self.narrow_penalty = narrow_penalty
        self.unknown_width_penalty = unknown_width_penalty
        self.success_bonus = success_bonus
        self.fail_penalty, self.margin = fail_penalty, safety_margin
        self.gamma = float(gamma)
        coef = {**DEFAULT_LEVEL_REWARD_PER_KM, **(level_reward_per_km or {})}
        self.level_coef = np.array([coef[name] for name in SIZE_LEVELS], dtype=np.float64)

        # Quan sát phẳng: K cạnh × edge_features + GLOBAL_FEATURES; hành động: chọn 1 trong K cạnh.
        size = self.K * self.edge_features + GLOBAL_FEATURES
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(size,), dtype=np.float32)
        self.action_space = spaces.Discrete(self.K)

    # ------------------------------------------------------------------ episode
    def _resolve_endpoint(self, value: int | str) -> tuple[int, str]:
        """Chuyển mã điểm (POI 'P001' hoặc hub 'H01') hoặc chỉ số nút sang ``(node_idx, label)``.

        Args:
            value: Chuỗi mã điểm cấu hình hoặc chỉ số nút nguyên.

        Returns:
            Bộ ``(node_idx, display_name)`` tương ứng trên đồ thị rút gọn.

        Raises:
            KeyError: Nếu chuỗi mã điểm không có trong đồ thị.
        """
        if isinstance(value, str):
            return self.g.point_by_id[value]
        node = int(value)
        return node, self.g.node_label(node)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Bắt đầu episode mới (mặc định POI A -> POI B), giờ xuất phát và ngân sách thời gian.

        Args:
            seed: Seed cho bộ sinh số ngẫu nhiên của Gymnasium.
            options: Tùy chọn ghi đè gồm ``start``, ``end`` (mã điểm hoặc chỉ số nút),
                ``start_minute`` và ``budget_s``.

        Returns:
            Bộ ``(observation, info)`` ban đầu; ``info`` chứa tên và chỉ số điểm đầu/cuối
            cùng ngân sách (phút).

        Raises:
            ValueError: Nếu đồ thị không có cặp điểm đầu/cuối khả dụng.
        """
        super().reset(seed=seed)
        rng, g = self.np_random, self.g
        opt = options or {}
        self.start_minute = int(opt.get("start_minute", rng.integers(6 * 60, 20 * 60)))
        slot_start = slot_of(self.start_minute)
        if opt.get("start") is not None and opt.get("end") is not None:
            a, self.start_name = self._resolve_endpoint(opt["start"])
            b, self.end_name = self._resolve_endpoint(opt["end"])
        else:
            candidates = (
                list(g.point_by_id.values())
                if self.include_hubs and len(g.point_by_id) >= 2
                else [(int(g.poi_node[i]), g.poi_names[i]) for i in range(len(g.poi_node))]
            )
            distinct_nodes = {node for node, _ in candidates}
            chosen: tuple[int, str, int, str] | None = None
            if len(distinct_nodes) >= 2:
                for _ in range(32):
                    si, ei = (int(x) for x in rng.choice(len(candidates), size=2, replace=False))
                    an, aname = candidates[si]
                    bn, bname = candidates[ei]
                    if an != bn and math.isfinite(float(g.to_target(slot_start, bn)[an])):
                        chosen = (an, aname, bn, bname)
                        break
            if chosen is None:
                pts = list(g.point_by_id.values())
                pairs = [
                    (an, aname, bn, bname)
                    for an, aname in pts
                    for bn, bname in pts
                    if an != bn and math.isfinite(float(g.to_target(slot_start, bn)[an]))
                ]
                if not pairs:
                    raise ValueError("Không tìm thấy cặp điểm đầu/cuối liên thông trên đồ thị")
                chosen = pairs[int(rng.integers(len(pairs)))]
            a, self.start_name, b, self.end_name = chosen

        self.slot0 = slot_start
        direct = float(g.to_target(self.slot0, b)[a])
        if "budget_s" in opt and opt["budget_s"] is not None:
            self.budget = float(opt["budget_s"])
        else:
            factor = float(rng.uniform(*self.budget_factor))
            extra_s = float(rng.uniform(self.min_extra_s, self.max_extra_s))
            sampled = direct * factor + extra_s
            min_budget = max(direct * 1.15, 15.0 * 60.0)
            hi_budget = max(self.max_budget_s, min_budget)
            self.budget = float(np.clip(sampled, min_budget, hi_budget))

        self.cur, self.target, self.origin = a, b, a
        self.elapsed, self.steps, self.score = 0.0, 0, 0.0
        self.narrow_m, self.unknown_width_m = 0.0, 0.0
        self.forced_steps = 0
        self.visited = {a}
        self._prev_node: int | None = None
        self._just_collected_poi: bool = False
        self._edge_visits: dict[int, int] = {}
        self.collected = np.zeros(len(g.poi_node), dtype=bool)
        self._collected_mask = 0
        # Đánh dấu POI tại điểm xuất phát đã đi qua (không cộng reward bước đầu).
        self._collect_here(a)
        self._refresh_poi_field()
        return self._observe(), {
            "start": a,
            "end": b,
            "start_name": self.start_name,
            "end_name": self.end_name,
            "budget_min": self.budget / 60,
        }

    def _slot(self) -> str:
        """Lấy tên khung giờ theo đồng hồ hiện tại của chuyến.

        Returns:
            Tên khung giờ (ví dụ ``"morning"``, ``"ban_noon"``).
        """
        return slot_of((self.start_minute + int(self.elapsed // 60)) % 1440)

    def _collect_here(self, node: int) -> float:
        """Thu điểm các POI chưa lấy ở ``node``.

        Args:
            node: Chỉ số nút hiện tại trên đồ thị rút gọn.

        Returns:
            Tổng điểm POI mới thu được tại nút này (0.0 nếu không có POI mới).
        """
        gained = 0.0
        for i in self.g.pois_at.get(node, ()):
            if not self.collected[i]:
                self.collected[i] = True
                self._collected_mask |= 1 << i
                gained += float(self.g.poi_score[i])
        self.score += gained
        return gained

    def _refresh_poi_field(self) -> None:
        """Cập nhật chỉ số POI trung gian chưa lấy trên bảng ``poi_distance_table``."""
        self._active_rows, self._active_scores = self.g.active_poi_rows_and_scores(
            self._collected_mask, self.target
        )

    # ------------------------------------------------------------- observation
    def _candidates(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Lấy các cạnh đi ra từ nút hiện tại và tính mask hợp lệ.

        Returns:
            Bộ 5 mảng ``(edges, time_s, to_nodes, time_to_target, valid_mask)``.
        """
        g = self.g
        lo, hi = g.indptr[self.cur], g.indptr[self.cur + 1]
        edges = np.arange(lo, hi)
        slot = self._slot()
        t = g.time[slot][edges]
        to = g.dst[edges]
        back = g.to_target(slot, self.target)[to]
        clock = (self.start_minute + int(self.elapsed // 60)) % 1440
        back_mask = back_with_ban(
            g, self.target, clock, self.elapsed - 60.0 * (self.elapsed // 60), t, to, back, self.margin
        )
        slack = self.budget - self.elapsed - t - back_mask * self.margin
        valid = slack >= 0
        self._forced = bool(len(edges) > 0 and not valid.any())
        if self._forced:  # không cạnh nào kịp: chỉ cho cạnh về B nhanh nhất
            valid = np.zeros(len(edges), dtype=bool)
            valid[int(np.argmin(t + back_mask))] = True
        return edges, t, to, back, valid

    def _observe(self) -> np.ndarray:
        """Đóng gói vector quan sát phẳng gồm đặc trưng K cạnh đi ra và thông tin toàn cục.

        Returns:
            Mảng ``float32`` kích thước ``K * EDGE_FEATURES + GLOBAL_FEATURES``.
        """
        g, K = self.g, self.K
        edges, t, to, back, valid = self._candidates()
        slot = self._slot()
        here_back = float(g.to_target(slot, self.target)[self.cur])
        n = len(edges)
        remain = max(self.budget - self.elapsed, 0.0)

        poi_table = g.poi_distance_table(slot)
        if len(self._active_rows) > 0 and n > 0:
            here_dists = poi_table[self.cur, self._active_rows]
            to_dists = poi_table[to][:, self._active_rows]
            here_poi = float(here_dists.min())
            nearest_to_idx = np.argmin(to_dists, axis=1)
            poi_to = to_dists[np.arange(n), nearest_to_idx]
            # Nhiều POI cách đều: lấy điểm cao nhất (tất định, khớp bản GPU).
            tie = to_dists == poi_to[:, None]
            tie_score = np.where(tie, self._active_scores[None, :], -np.inf).max(axis=1)
            nearest_poi_score_to = np.where(np.isfinite(poi_to), tie_score, 0.0)
            score_scale = np.maximum(self._active_scores / 5.0, 0.25)
            here_cluster_pot = float((here_dists / score_scale).min())
            cluster_pot_to = (to_dists / score_scale[None, :]).min(axis=1)
        elif len(self._active_rows) > 0:
            here_dists = poi_table[self.cur, self._active_rows]
            here_poi = float(here_dists.min())
            poi_to = np.empty(0, dtype=np.float64)
            nearest_poi_score_to = np.empty(0, dtype=np.float64)
            score_scale = np.maximum(self._active_scores / 5.0, 0.25)
            here_cluster_pot = float((here_dists / score_scale).min())
            cluster_pot_to = np.empty(0, dtype=np.float64)
        else:
            here_poi = float("inf")
            poi_to = np.full(n, np.inf, dtype=np.float64)
            nearest_poi_score_to = np.zeros(n, dtype=np.float64)
            here_cluster_pot = float("inf")
            cluster_pot_to = np.full(n, np.inf, dtype=np.float64)

        denom_t = np.maximum(t, 1e-6)
        both_poi = np.isfinite(here_poi) & np.isfinite(poi_to)
        safe_here_poi = here_poi if math.isfinite(here_poi) else 0.0
        safe_poi_to = np.where(both_poi, poi_to, 0.0)
        gain = np.where(both_poi, (safe_here_poi - safe_poi_to) / denom_t, 0.0)

        both_cluster = np.isfinite(here_cluster_pot) & np.isfinite(cluster_pot_to)
        safe_here_cluster = here_cluster_pot if math.isfinite(here_cluster_pot) else 0.0
        safe_cluster_to = np.where(both_cluster, cluster_pot_to, 0.0)
        cluster_gain = np.where(
            both_cluster, (safe_here_cluster - safe_cluster_to) / denom_t, 0.0
        )

        feat = np.zeros((K, self.edge_features), dtype=np.float32)
        feat[:n, 0] = valid
        feat[:n, 1] = np.minimum(g.length[edges] / 1000.0, 5.0)  # km
        feat[:n, 2] = np.minimum(t / 600.0, 5.0)  # đơn vị 10 phút
        # "Tỉ lệ tiến bộ": 1 = đi đúng đường ngắn nhất tới B; <0 = đi xa B.
        both_back = np.isfinite(here_back) & np.isfinite(back)
        feat[:n, 3] = np.where(
            both_back,
            np.clip(
                (np.where(both_back, here_back, 0.0) - np.where(both_back, back, 0.0)) / denom_t,
                -1,
                1,
            ),
            np.where(np.isfinite(back), 1.0, -1.0),  # không về được B từ cạnh đó -> -1
        )
        feat[:n, 4] = np.clip(gain, -1, 1)  # tiến gần POI trung gian chưa lấy gần nhất
        for j in range(n):  # điểm POI chưa lấy ngay tại nút tới
            feat[j, 5] = sum(
                g.poi_score[i] for i in g.pois_at.get(int(to[j]), ()) if not self.collected[i]
            ) / 5.0
        feat[:n, 6] = [int(v) in self.visited for v in to]
        # Đặc trưng bề rộng mặt đường cho xe 45 chỗ: cờ đường hẹp, bề rộng chuẩn hóa và chưa rõ bề rộng.
        feat[:n, 7] = g.narrow[edges].astype(np.float32)
        w = g.width[edges]
        feat[:n, 8] = np.where(
            np.isfinite(w),
            np.clip(w / MAX_WIDTH_NORM_M, 0.0, 1.0),
            DEFAULT_WIDTH_M / MAX_WIDTH_NORM_M,
        ).astype(np.float32)
        feat[:n, 9] = (~np.isfinite(w)).astype(np.float32)
        feat[:n, 10] = np.clip(
            (remain - t - back * self.margin) / max(self.budget, 1e-6), -1.0, 1.0
        )
        feat[:n, 11] = np.clip(nearest_poi_score_to / 5.0, 0.0, 2.0)
        feat[:n, 12] = np.clip(cluster_gain, -1.0, 1.0)
        if self.edge_features >= 15 and n > 0:
            prev_node = self._prev_node
            feat[:n, 13] = [
                1.0 if (prev_node is not None and int(to[j]) == prev_node) else 0.0
                for j in range(n)
            ]
            feat[:n, 14] = [
                min(self._edge_visits.get(int(edges[j]), 0) / 3.0, 1.0)
                for j in range(n)
            ]

        tod = 2 * math.pi * ((self.start_minute + self.elapsed / 60) % 1440) / 1440
        glob = np.array(
            [
                remain / self.budget,
                np.clip((remain - here_back) / self.budget, 0, 1),  # thời gian dư (slack)
                np.clip(here_back / self.budget, 0, 1),
                math.sin(tod),
                math.cos(tod),
                np.clip(here_poi / self.budget, 0, 1) if math.isfinite(here_poi) else 1.0,
                self.collected.mean(),
                self.steps / self.max_steps,
                *[1.0 if slot == s else 0.0 for s in SLOTS],
            ],
            dtype=np.float32,
        )
        mask = np.zeros(K, dtype=bool)
        mask[:n] = valid
        self._mask, self._cand = mask, (edges, t, to)
        self._phi = self._potential(here_poi)
        return np.concatenate([feat.ravel(), glob])

    def action_masks(self) -> np.ndarray:
        """Trả về action mask cho ``MaskablePPO``.

        Returns:
            Mảng boolean độ dài ``K`` (``True`` = khe hành động hợp lệ).
        """
        return self._mask

    def _potential(self, here_poi: float) -> float:
        """Thế năng shaping ``Phi(s) = -c * (thời gian tới POI trung gian gần nhất) / 60``.

        Không còn POI trung gian thì ``Phi = 0``; khoảng cách được chặn bởi ngân sách để hữu hạn.
        """
        if len(self._active_rows) == 0:
            return 0.0
        d = min(here_poi, self.budget) if math.isfinite(here_poi) else self.budget
        return -self.progress_coef * d / 60.0

    def _width_reward(self, edge_idx: int, first_visit: bool = True) -> float:
        """Reward theo độ rộng đường của cạnh vừa đi.

        * data/final: ``level_coef[size_level] * km``; phần cộng (đường to) chỉ tính lần đầu
          đi qua cạnh để agent không chạy vòng trên đường to để kiếm điểm.
        * đồ thị cũ: phạt đường hẹp (< 5.5 m) / chưa rõ bề rộng, luôn <= 0.

        Args:
            edge_idx: Chỉ số cạnh được chọn trong mảng CSR của ``GraphData``.
            first_visit: ``True`` nếu đây là lần đầu đi cạnh này trong episode.
        """
        length_km = float(self.g.length[edge_idx]) / 1000.0
        level = int(self.g.level[edge_idx])
        if level >= 0:
            coef = float(self.level_coef[level])
            if coef > 0.0 and not first_visit:
                return 0.0
            return coef * length_km
        w = float(self.g.width[edge_idx])
        if math.isfinite(w):
            if w < NARROW_WIDTH_M:
                # Càng hẹp hơn ngưỡng 5.5 m thì phạt trên mỗi km càng nặng.
                return -self.narrow_penalty * length_km * (1.0 + (NARROW_WIDTH_M - w) / NARROW_WIDTH_M)
            return 0.0
        return -self.unknown_width_penalty * length_km

    # -------------------------------------------------------------------- step
    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Đi một cạnh và cập nhật trạng thái chuyến xe theo chuẩn Gymnasium.

        Args:
            action: Chỉ số khe cạnh đi ra (``0 <= action < degree`` và không bị che).

        Returns:
            Bộ 5 phần tử ``(obs, reward, terminated, truncated, info)`` với ``info``
            chứa chi tiết từng step (tên đường, bề rộng, phần thưởng) và tổng kết khi
            kết thúc episode.

        Raises:
            ValueError: Nếu ``action`` vượt số cạnh đi ra hoặc nằm trong action mask bị che.
        """
        action = int(action)
        if action >= len(self._cand[0]) or not self._mask[action]:
            raise ValueError(f"Hành động không hợp lệ: {action}")
        edges, t, to = self._cand
        valid_count = int(self._mask.sum())
        degree = len(edges)
        prev = self.cur
        edge_idx = int(edges[action])
        dt, nxt = float(t[action]), int(to[action])

        phi_old = self._phi
        if self._forced:
            self.forced_steps += 1
        width_reward = self._width_reward(edge_idx, self._edge_visits.get(edge_idx, 0) == 0)
        edge_len = float(self.g.length[edge_idx])
        edge_w = float(self.g.width[edge_idx])
        if math.isfinite(edge_w):
            if edge_w < NARROW_WIDTH_M:
                self.narrow_m += edge_len
        else:
            self.unknown_width_m += edge_len

        reward = -self.time_penalty * dt / 60.0 + width_reward
        if nxt in self.visited:
            reward -= self.revisit_penalty
        if (
            (not self._just_collected_poi)
            and self._prev_node is not None
            and nxt == self._prev_node
        ):
            reward -= self.u_turn_penalty
        self._edge_visits[edge_idx] = self._edge_visits.get(edge_idx, 0) + 1
        self.visited.add(nxt)
        self.elapsed += dt
        self.steps += 1
        self.cur = nxt

        new_pois = [
            self.g.poi_names[i]
            for i in self.g.pois_at.get(nxt, ())
            if not self.collected[i]
        ]
        gained = self._collect_here(nxt)
        self._prev_node = prev
        self._just_collected_poi = gained > 0.0
        reward += gained
        if gained > 0:
            self._refresh_poi_field()

        arrived = nxt == self.target
        late = self.elapsed > self.budget + 1e-6
        terminated = arrived or late
        truncated = (not terminated) and self.steps >= self.max_steps
        success = arrived and not late
        if success:
            reward += self.success_bonus
        elif terminated or truncated:
            reward -= self.fail_penalty

        # Shaping chuẩn (Ng et al. 1999): gamma * Phi(s') - Phi(s), Phi(trạng thái kết thúc) = 0.
        obs = self._observe()
        shaping = self.gamma * (0.0 if terminated else self._phi) - phi_old
        reward += shaping

        info: dict[str, Any] = {
            "step": self.steps,
            "edge_idx": edge_idx,
            "from_node": prev,
            "to_node": nxt,
            "from_label": self.g.node_label(prev),
            "to_label": self.g.node_label(nxt),
            "road_name": self.g.road_label[edge_idx],
            "length_m": edge_len,
            "width_m": None if not math.isfinite(edge_w) else edge_w,
            "narrow": bool(self.g.narrow[edge_idx]),
            "dt_s": dt,
            "gained_score": gained,
            "new_pois": new_pois,
            "width_reward": width_reward,
            "shaping": shaping,
            "reward": float(reward),
            "elapsed_min": self.elapsed / 60,
            "budget_min": self.budget / 60,
            "valid_actions": valid_count,
            "degree": degree,
            "action": action,
        }
        if terminated or truncated:
            info.update(
                {
                    "score": self.score,
                    "success": float(success),
                    "pois": int(self.collected.sum()),
                    "start": self.origin,
                    "end": self.target,
                    "start_name": self.start_name,
                    "end_name": self.end_name,
                    "narrow_m": self.narrow_m,
                    "unknown_width_m": self.unknown_width_m,
                    "forced_steps": self.forced_steps,
                }
            )
        return obs, float(reward), terminated, truncated, info
