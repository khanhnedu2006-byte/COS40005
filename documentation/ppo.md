# PPO routing on the reduced road graph

This document describes the Proximal Policy Optimization (PPO) solver used in
this repository: how the road network is reduced, how the Gymnasium MDP and
action masking work, the neural network architecture, the episode-batch training
loop, why CPU training runs quickly, benchmark results, and how checkpoints are
visualized and served in the web application.

## 1. Overview and end-to-end architecture

The PPO agent solves a time-budgeted tourist-bus orienteering problem **edge by
edge** on Da Nang's directed road network: starting at a point of interest (POI)
`A` at a local departure time and given a travel-time budget, the bus chooses
outgoing road segments one intersection at a time to maximize total unique POI
score while avoiding narrow roads (`< 5.5 m` for a 45-seat tour bus) and
reaching destination POI `B` within budget.

```mermaid
flowchart LR
  BASE["data/stage1/*_base.parquet<br/>(93,751 nodes)"] --> RED["reduce_graph.py<br/>(dead-end prune + chain contraction)"]
  RED --> RPARQ["data/stage1_reduced/*_reduced.parquet<br/>(44,606 nodes, 132,101 edges)"]
  RPARQ --> GD["GraphData<br/>(CSR arrays + 5-slot times + cached reverse Dijkstra)"]
  WIDTH["data/final/duong_pho_clean.csv<br/>(2,441 road widths)"] --> GD
  PARAMS["configs/estimator_params.json<br/>(calibrated s/m)"] --> GD
  GD --> ENV["BusRouteEnv<br/>(53-float obs, 5-action mask)"]
  ENV <--> PPO["MaskablePPO MLP<br/>(47,622 params on CPU)"]
  PPO --> CKPT["checkpoints/ppo_reduced.zip<br/>(~585 KB)"]
  CKPT --> EVAL["evaluate / visualize_ppo.py"]
  CKPT --> WEB["Web infer_route via road_dijkstra.py"]
```

### Module map

| Component | Path | Responsibility |
|---|---|---|
| Lossless graph reducer | `src/busroute/graph/reduce.py` | `prune_dead_ends`, `contract_chains`, `reduce_graph` |
| Reduction CLI & check | `scripts/reduce_graph.py` | Build `stage1_reduced` Parquet files and verify 0 m shortest-path error |
| Graph container & MDP | `src/busroute/routing/ppo_env.py` | `GraphData` (CSR, slot times, cached Dijkstra) and `BusRouteEnv` |
| Episode-batch PPO & Web inference | `src/busroute/routing/ppo_train.py` | `run_episode`, `compute_gae`, `update_policy`, `train`, `evaluate`, `infer_route`, heuristic baselines |
| Web router dispatch | `src/busroute/routing/road_dijkstra.py` | `find_route(..., algorithm="ppo")` delegating to `infer_route` |
| Training CLI | `scripts/ppo_train.py` | CLI flags, training loop invocation, and JSON benchmark export |
| Replay visualization | `src/busroute/viz/ppo_viz.py`, `scripts/visualize_ppo.py` | MapLibre GL JS HTML replay (`via_nodes` geometry) and 3-panel PNG summary |
| Tests | `tests/test_ppo_env.py`, `tests/test_web_orienteering.py` | Action masking, road-width penalties, GAE math, smoke training, Web worker integration |

---

## 2. Graph reduction (`src/busroute/graph/reduce.py`, `scripts/reduce_graph.py`)

Running `python scripts/reduce_graph.py` reads `data/stage1/{nodes,edges}_base.parquet`
and writes `data/stage1_reduced/{nodes,edges}_reduced.parquet`. Before reduction,
all configured POIs and hubs are snapped to base road nodes and marked as
**protected** so they can never be deleted or contracted away.

Reduction runs two lossless passes (`reduce_graph`):

1. **`prune_dead_ends`**: iteratively removes unprotected degree-1 dead-end
   nodes, since a shortest path between two distinct other nodes never enters a
   dead end only to turn back along the same road.
2. **`contract_chains`**: contracts unprotected degree-2 pass-through nodes
   `a -> x -> b` into a single edge `a -> b` with summed `length_m`, provided
   there are no parallel edges, one-way consistency holds (`a->x` iff `x->b`,
   and similarly `b->x` iff `x->a`), and—under default `strict=True`—both
   segments share `road_class` and `road_name` (passing `--relaxed` removes the
   same-class/name restriction).
3. **Final dead-end sweep + reindexing**: runs `prune_dead_ends` once more,
   renumbers surviving nodes `0..N-1` while keeping `orig_node_idx`, and records
   every contracted intermediate node ID in semicolon-delimited `via_nodes` so
   full road geometry can be reconstructed later.

| Stage | Nodes | Edges | Notes |
|---|---:|---:|---|
| Original (`stage1`) | 93,751 | — | Full directed base graph |
| After pruning dead ends | 62,424 | — | Unprotected degree $\le 1$ removed |
| After strict contraction (default) | 44,606 (47.6%) | 132,101 | Max out-degree `K = 5`, 49 snapped POI nodes, 21,878 known-width edges |
| After relaxed contraction (`--relaxed`) | 43,603 (46.5%) | — | Drops same `road_class` + `road_name` constraint |

Both passes are lossless for shortest paths: `check_distances` on 150 random
sources verifies **0.000000 m** maximum distance error, identical reachability,
and a single strongly connected component. Going below ~46% would require lossy
steps such as dropping minor streets, so reduction stops here.

---

## 3. Environment and MDP formulation (`src/busroute/routing/ppo_env.py`)

### 3.1 `GraphData`: shared immutable graph state

`GraphData.load()` loads the reduced Parquet files once into contiguous NumPy
and SciPy CSR arrays shared read-only across environments (never copied per
step):

- **CSR topology**: edges sorted by `(from_idx, to_idx)` with `indptr`, `src`,
  `dst`, `length`, `coords`, `via_nodes`, `road_label`, and `max_degree` (`K = 5`).
- **Road widths**: loaded from `data/final/duong_pho_clean.csv` (2,441 rows) via
  `road_widths()` and `normalize_road_name()`. Edges with unambiguous matches
  get `width` in metres; `narrow` flags `width < 5.5` m (`NARROW_WIDTH_M = 5.5`,
  sized for a 45-seat tour bus). Unknown widths stay `NaN`.
- **Slot-dependent travel times**: `time[slot] = length * s_per_m[slot][group]`
  using `GROUP_OF` and `configs/estimator_params.json` across the 5 daily time
  slots (`morning`, `ban_noon`, `afternoon`, `ban_evening`, `night`).
- **Cached reverse Dijkstra**: `_rev[slot]` stores a transposed `csr_matrix` of
  minimum edge travel times between node pairs.
  - `to_target(slot, target)` runs SciPy's C-compiled `dijkstra` on `_rev[slot]`
    from `target` and memoizes the resulting distance array of length `n` in
    `_to_target[(slot, target)]`. Across 49 POIs × 5 slots there are at most
    **245** possible keys.
  - `to_nearest(slot, nodes)` computes multi-source shortest time from every node
    to the nearest unvisited intermediate POI (`min_only=True`).
  - `poi_distance_table(slot)` / `nearest_poi_at(slot, nodes, active_rows)`
    lazily precomputes one C-contiguous `(n, U)` reverse-Dijkstra matrix across
    all unique snapped POI nodes (`U <= 49`) per slot so street-level metaheuristics
    (`edge_metaheuristics.py`) can query intermediate-POI distances point-wise in
    microseconds (shared across `fork` workers via copy-on-write) instead of
    running full-graph Dijkstras inside every step and cycle-pruning check.

### 3.2 Episode initialization (`BusRouteEnv.reset`)

Each episode samples:
- Two distinct snapped points `(A, B)` across **both hubs and POIs** (`include_hubs=True`, matching real evaluation scenarios; overridable via `options`).
- Departure minute `start_minute` uniformly in `[06:00, 20:00)`.
- Time budget `budget = clip(direct(slot0, A -> B) * U(1.2, 6.0) + U(10, 60) min, max(1.15 * direct, 15 min), 240 min)`, where `max_episode_steps = 1000` (matching `WaypointBusEnv` and `90–240 min` evaluation queries).
- The starting POI `A` (if any) is marked collected on reset (no step-0 reward) and `_active_rows` is initialized for the remaining intermediate POIs on `poi_distance_table(slot0)`.

### 3.3 Action space and action masking

At node `cur` with outgoing edges `indptr[cur] : indptr[cur + 1]` (at most `K = 5` slots), the action space is `Discrete(5)`. Before every action, `_candidates()` computes the boolean action mask using the current time slot `slot`:

$$\text{slack}_j = \text{budget} - \text{elapsed} - t_j - 1.05 \cdot \text{to\_target}(\text{slot}, B)[\text{to}_j]$$

An outgoing edge slot `j` is valid (`mask[j] = True`) iff `slack_j >= 0` (and padded slots beyond the node's out-degree remain `False`). If no outgoing edge passes the 5% `safety_margin = 1.05`, the fallback unmasks only the single edge minimizing `t_j + back_j` so `mask.any()` is always `True`. Selecting a masked action raises `ValueError`.

### 3.4 Observation space (`Box(83,)`, `float32`, backward-compatible with v1 `73`-float checkpoints)

The observation vector has fixed length `K * EDGE_FEATURES + GLOBAL_FEATURES = 5 * 15 + 8 = 83`
(padded with zeros when a node has fewer than 5 outgoing edges). Both inference (`StreetPPOSolver`, `evaluate`, `rollout_trace`) and evaluation auto-detect `edge_features` (`13` vs `15`) from the loaded checkpoint via `infer_edge_features()` so existing `73`-float v1 checkpoints continue loading seamlessly:

**Per-edge features (`EDGE_FEATURES = 15`, repeated for `K = 5` slots → 75 values; `0..12` match v1)**

| Offset | Description |
|---:|---|
| `0` | Valid action mask flag (`1.0` if valid, `0.0` otherwise) |
| `1` | Normalized edge length: `min(length_m / 1000.0, 5.0)` (km, capped at 5) |
| `2` | Normalized edge travel time: `min(t / 600.0, 5.0)` (10-min units, capped at 5) |
| `3` | Target progress rate: `clip((here_back - back) / max(t, 1e-6), -1, 1)` (`1` = on shortest path to `B`) |
| `4` | Intermediate-POI progress rate: `clip((here_poi - poi_to) / max(t, 1e-6), -1, 1)` (`0` if `inf`) |
| `5` | Uncollected POI score immediately at `to`: `sum(poi_score) / 5.0` |
| `6` | Revisit flag: `1.0` if `to` was already visited in this episode |
| `7` | Narrow-road flag: `1.0` if `width < 5.5` m (`0.0` otherwise) |
| `8` | Normalized width: `clip(width / 15.0, 0, 1)` when known, else `7.5 / 15.0 = 0.5` |
| `9` | Unknown-width flag: `1.0` if `width` is `NaN` (`0.0` otherwise) |
| `10` | Post-edge slack fraction: `clip((remain - t - 1.05 * back) / budget, -1, 1)` |
| `11` | Score of nearest uncollected intermediate POI reachable from `to`: `clip(score / 5.0, 0, 2)` |
| `12` | Score-weighted POI cluster potential progress rate: `clip((here_pot - pot_to) / max(t, 1e-6), -1, 1)` |
| `13` | Immediate U-turn flag (`v2`): `1.0` if `to` equals the immediately preceding node `_prev_node` |
| `14` | Normalized edge visit count (`v2`): `min(edge_visits[edge] / 3.0, 1.0)` |

**Global features (`GLOBAL_FEATURES = 8` → indices `75..82`)**

| Index | Description |
|---:|---|
| `75` | Remaining budget fraction: `remain / budget` |
| `76` | Slack fraction: `clip((remain - here_back) / budget, 0, 1)` |
| `77` | Direct-back fraction: `clip(here_back / budget, 0, 1)` |
| `78` | Time-of-day sine: `sin(2 * pi * minute_of_day / 1440)` |
| `79` | Time-of-day cosine: `cos(2 * pi * minute_of_day / 1440)` |
| `80` | Nearest uncollected POI fraction: `clip(here_poi / budget, 0, 1)` (`1.0` if none left) |
| `81` | Fraction of all POIs collected so far: `collected.mean()` |
| `82` | Step budget progress: `steps / max_episode_steps` |

### 3.5 Step reward function

Each step moving along edge $e_t$ (duration $\Delta t_{\text{min}} = t / 60$,
length $\ell_{\text{km}} = \text{length} / 1000$, width $w$) receives:

$$r_t = -0.01 \cdot \Delta t_{\text{min}} + 0.02 \cdot (\text{dist\_poi}(s_t) - \text{dist\_poi}(s_{t+1}))_{\text{min}} + r_{\text{width}}(e_t) - c_{\text{rev}} \cdot \mathbf{1}_{\text{revisit}} - c_{\text{uturn}} \cdot \mathbf{1}_{\text{u-turn without new POI}} + \text{poi\_score} + 1.0 \cdot \mathbf{1}_{\text{reached } B} - 5.0 \cdot \mathbf{1}_{\text{failed}}$$

where `BusRouteEnv` defaults are $c_{\text{rev}} = 0.02, c_{\text{uturn}} = 0.0$ (matching `StreetACOSolver._walk_ppo_return`), while `ppo_train.py::train()` sets anti-loop training shaping $c_{\text{rev}} = 0.05$ and $c_{\text{uturn}} = 0.15$ (penalizing backtracking `u -> v -> u` when the stop at `v` did not newly collect a POI), potential-based shaping uses the *same* `poi_field` snapshot on both endpoints (refreshing `poi_field` only *after* collecting a new POI), and the non-positive width penalty $r_{\text{width}}(e_t)$ is:

- $w \ge 5.5\text{ m}$: $0$
- $w < 5.5\text{ m}$: $-1.0 \cdot \ell_{\text{km}} \cdot \left(1 + \frac{5.5 - w}{5.5}\right)$
- unknown $w$: $-0.05 \cdot \ell_{\text{km}}$

---

## 4. Permutation-Equivariant Policy & Value Architectures (`src/busroute/routing/ppo_policies.py`)

Both street-level and waypoint-level models instantiate `sb3_contrib.MaskablePPO`
with custom `MaskableActorCriticPolicy` subclasses (using `MaskablePPO` as the
policy shell, optimizer wrapper, and `.zip` serialization format while running our
explicit episode-batch training loop):

- **`StreetEdgePolicy` (`street-reduced` / `street-full`)**:
  Instead of a flat MLP over arbitrarily ordered CSR edge slots, a shared
  per-edge encoder (`Linear -> LayerNorm -> Tanh` × 2) embeds every `[edge_feat_j, global_feat]`
  pair, computes masked mean + max pooling over valid outgoing edges as intersection
  context, and scores each edge with a shared logit head—making the policy strictly
  equivariant to outgoing edge permutation. A separate critic tower pools over the
  same masked edges to predict `V(s)`.
- **`WaypointAttentionPolicy` (`poi` mode, `WAYPOINT_CAND_FEATURES = 11`, `use_pairwise_bias=True`)**:
  Each of the 49 POI candidates has `11` features (adding distance to nearest other
  uncollected POI, local 5-min uncollected cluster score, and direct score/min), and
  `WaypointBusEnv._observe()` checks return-to-end feasibility using each candidate's
  **arrival time slot** rather than the departure slot. When `include_pairwise=True`
  (default for new v2 training, auto-detected by `infer_waypoint_pairwise()` to preserve
  compatibility with v1 checkpoints), the observation also appends the normalized `49 × 49`
  pairwise travel-time matrix (`t(i -> j)`), which a shared candidate encoder + 4-head
  self-attention block consumes as additive per-head attention bias (`actor_pair_bias`,
  with collected-POI padding merged into `attn_mask`) before scoring each POI logit and a
  dedicated `finish` action logit.

---

## 5. Episode-batch PPO training algorithm (`src/busroute/routing/ppo_train.py`)

Training follows the hierarchy **Epoch > Episode > Step**. Each epoch executes
three explicit phases:

1. **Phase 1 — Collect complete episodes (`run_episode`)**:
   Runs `episodes_per_epoch` complete trips (with `poi_distance_table` prewarmed
   across all 5 slots) with the policy frozen under `torch.no_grad()`, recording
   `(obs, act, mask, logp, value, reward)` at every step. When an episode ends by
   reaching `B` or running late (`terminated`), `last_value = 0.0`; only if cut
   off at `max_episode_steps` (`truncated`) does it bootstrap
   `last_value = policy.predict_values(obs)`.
2. **Phase 2 — Per-episode GAE (`compute_gae`)**:
   Walks backward from the final step of each episode so POI scores collected
   late in a trip propagate credit back to earlier routing choices:
   $$\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t), \qquad A_t = \delta_t + \gamma \lambda A_{t+1}, \qquad R_t = A_t + V(s_t)$$
   Default `gamma = 0.995` (high because POI rewards arrive over hundreds of
   steps) and `gae_lambda = 0.95`.
3. **Phase 3 — Stabilized PPO-clip update (`update_policy`)**:
   Concatenates all episodes from the epoch into one batch, normalizes
   advantages across the batch, applies linear LR decay (`3e-4 → 3e-5`) and
   entropy decay with a configurable floor (`ent_coef = 0.02 → min_ent_coef = 0.008`), and runs up to `update_passes` (default `6`)
   minibatch passes (`batch_size = 256`, `clip_range = 0.2`, `clip_range_vf = 0.2`,
   `target_kl = 0.03` early stop):
   - **Return-variance-scaled clipped critic loss**: normalizes squared TD error by
     `ret_scale = max(std(returns), 1.0)` so `value_loss` stays $O(1)$ while
     `V(s)` learns in true return units.
   - **Decoupled actor/critic gradient clipping**: clips `actor_parameters()` and
     `critic_parameters()` separately at `max_grad_norm = 0.5` so large critic
     errors never starve policy gradients.

### Why training is fast on CPU

Even with `100` epochs × `100` episodes, training completes in roughly ~1 hour on
a laptop CPU (e.g., Intel Core i5-1245U) because:

1. **Tiny MLP & observation**: 53 input floats through 47,622 parameters runs in
   microseconds on CPU without PCIe/CUDA kernel-launch overhead.
2. **Zero-copy NumPy stepping**: `BusRouteEnv` reads shared CSR arrays in
   `GraphData` with no graph copying or rendering.
3. **Reduced graph**: graph reduction cuts node count to 47.6% (`44,606` nodes),
   roughly halving trip step counts and Dijkstra cost.
4. **Memoized reverse Dijkstra**: `to_target()` hits SciPy's C `dijkstra` at most
   `49 × 5 = 245` times across the entire run, then becomes an O(1) dictionary
   lookup; `to_nearest()` only recomputes on `reset()` and POI collection.
5. **Action-masked horizon**: masking infeasible detours prevents random
   wandering to `max_episode_steps = 1000`. In the 50-epoch × 100-episode run in
   `test_train.txt`, 5,000 episodes totaled 1,085,507 steps (**~217 steps/episode**
   average), so 100 × 100 episodes is ~2.2M lightweight steps.
6. **Batch-once-per-epoch updates**: gradient backward passes run only after an
   entire epoch of episodes is collected (6 passes over ~21.7K steps ≈ ~510 tiny
   minibatches per epoch).

---

## 6. Baselines, evaluation, and benchmark results

`evaluate()` tests every policy on the same fixed `episodes` scenarios (`seed + ep`):

- `random` (`_pick_random`): uniform sample among valid unmasked actions.
- `shortest` (`_pick_shortest`): picks the valid edge with maximum target
  progress feature (`feat[:, 3]`).
- `greedy` (`_pick_greedy`): scores valid edges with the hand-crafted linear
  heuristic `10 * f[:, 5] + f[:, 4] + 0.01 * f[:, 3] - 0.1 * f[:, 6] - 0.2 * f[:, 7]`
  (immediate POI, intermediate-POI progress, target progress, minus revisit and
  narrow-road penalties).
- `ppo` (`_pick_ppo`): deterministic `MaskablePPO.predict(..., deterministic=True)`.

Results recorded in `results/ppo_reduced.json` (30 fixed evaluation episodes):

| Policy | Mean POI score | Mean POIs | Mean narrow-road distance | Success rate |
|---|---:|---:|---:|---:|
| `random` | 13.65 | 3.10 | 671.56 m | 93.3% |
| `shortest` | 11.18 | 2.53 | 0.00 m | 100.0% |
| `greedy` | 113.66 | 25.87 | 0.62 m | 96.7% |
| `ppo` | 106.04 | 24.13 | 0.00 m | 100.0% |

> These are 30 fixed random scenarios, not the `H01 → H05` benchmark. On that
> harder long-haul query the hand-crafted `greedy` edge policy is also stronger
> than `ppo`; see §6.1.

### 6.1 Positioning and known limitations

PPO is a **fast approximate solver**, not an ALNS replacement. Two limits are
structural and should be reported as such rather than tuned away:

1. **The waypoint policy is a weak constructor.** On `H01 → H05`, 120 min,
   `08:00`, the raw deterministic policy (`local_search=False`) scores `91.96`,
   while a plain greedy insertion (`PoiALNSSolver._repair` from
   `problem.direct`) scores `114.03` in ~0.3 s. The policy is still well above
   `random` (~57 on the waypoint eval set) but does not discover the dense
   routes a constructive insertion heuristic finds.
2. **Local search does most of the heavy lifting.** `_polish_route` lifts the
   raw policy from `91.96` to ~`110`; applying the *same* polish to the greedy
   insertion reaches ~`118.6`. ALNS with 100 ruin-and-recreate iterations
   reaches ~`123`. Destroy-and-repair can drop a badly chosen POI;
   `_polish_route` can only reorder/insert, so a weak seed stays weak.

Consequently:

- In `poi` mode, use `alns`/`vns`/`aco` when maximum POI score is the objective.
  In `street-*` mode, PPO is currently second behind `aco` (see §7), so the
  "PPO is last" reading only holds for `poi`.
- Use `ppo` when solve time matters: ~`1–4 s` vs ~`12–35 s` for the
  metaheuristics, at ~`90%` of the `poi` score.
- Do **not** expect more reward shaping or more `--ppo-rollouts` to close the
  gap; the gap is the constructor/local-search architecture, not a
  hyperparameter.

**Best-of-N selection rule.** `PoiPPOSolver` polishes *each* rollout and ranks
the polished routes with `PoiACOSolver._result_key`. Ranking raw rollouts first
and polishing only the winner is a bug: local search lifts seeds by different
amounts, so `--ppo-rollouts 8` could score *lower* than `--ppo-rollouts 1`
(observed `105.59` vs `109.67`). After the fix the trend is monotonic
(`109.67 → 109.80 → 110.05` for `N = 1, 2, 8`), and the `H01 → H05` `poi` row
improves from `24 POIs / 105.59` to `25 POIs / 110.05`.

---

## 7. CLI usage, web inference, and visualization

### Training CLI (`scripts/ppo_train.py`)

| Flag | Default | Description |
|---|---|---|
| `--epochs` | `100` | Number of training epochs (collect batch of complete episodes, then update) |
| `--episodes-per-epoch` | `16` | Complete `POI → POI` episodes collected per epoch |
| `--update-passes` | `6` | Gradient passes over the collected batch per epoch |
| `--batch-size` | `256` | Minibatch size during PPO-clip updates |
| `--seed` | `0` | RNG seed for model and scenario sampling |
| `--eval-count` | `30` | Fixed evaluation episodes per policy (`0` skips evaluation) |
| `--graph` | `reduced` | Training graph: `reduced` (44,606 nodes) or `full` (93,751 nodes) |
| `--checkpoint` | `checkpoints/ppo_reduced.zip` | Output `.zip` path for the trained model (`checkpoints/ppo_full.zip` when `--graph full`) |
| `--report` | `results/ppo_reduced.json` | Output JSON path for evaluation metrics (`results/ppo_full.json` when `--graph full`) |
| `-v`, `--verbose` | `False` | Print every step (node/POI label, road name, width, rewards, budget) |

```bash
python scripts/ppo_train.py --epochs 100                                           # train + evaluate
python scripts/ppo_train.py --epochs 3 --episodes-per-epoch 4 --eval-count 5       # quick smoke test
python scripts/ppo_train.py --epochs 1 --episodes-per-epoch 1 --eval-count 0 -v    # inspect every step
```

### Web inference (`infer_route` in `src/busroute/routing/ppo_train.py`)

When the web app runs `algorithm="ppo"`, `road_dijkstra.find_route()` delegates
to `infer_route()`:

1. If `nodes_path` is `data/stage1/nodes_base.parquet` and `data/stage1_reduced/`
   exists, it automatically loads the reduced graph and keeps base node
   coordinates (`load_orig_coords`) for geometry expansion.
2. Verifies a direct route exists within `budget_min` via `to_target()`, loads
   `MaskablePPO.load(checkpoint, device="cpu")`, and asserts the model's
   observation shape equals `(graph.max_degree * EDGE_FEATURES + GLOBAL_FEATURES,)`.
3. Rolls out `BusRouteEnv` deterministically from `start` to `end`, expands each
   edge's `via_nodes` back to intermediate `(lon, lat)` coordinates for the
   GeoJSON `LineString`, and returns a `RouteSnapshot` matching the other web
   solvers.

### Visualization (`src/busroute/viz/ppo_viz.py`, `scripts/visualize_ppo.py`)

`scripts/visualize_ppo.py` generates an interactive **MapLibre GL JS** map
(reusing `Web/assets/vendor/maplibre-gl.{css,js}` and OpenFreeMap vector tiles,
with basemap switching and offline fallback) plus a static 3-panel PNG summary.
It replays an episode step by step alongside baselines (`greedy`, `shortest`),
reconstructing curved road geometry from `via_nodes` and coloring edges by road
width (`green` $\ge 5.5$ m, `red` $< 5.5$ m, `amber` unknown).

| Flag | Default | Description |
|---|---|---|
| `--checkpoint` | `checkpoints/ppo_reduced.zip` | Trained `MaskablePPO` `.zip` checkpoint |
| `--start`, `--end` | random (`--seed`) | Optional start/end POI IDs (e.g. `P001`, `P010`) |
| `--seed` | `0` | Scenario RNG seed |
| `--departure`, `--budget-min` | random (`--seed`) | Optional departure time (`HH:MM`) and budget (minutes) |
| `--policies` | `ppo,greedy,shortest` | Comma-separated policies to replay and compare |
| `--benchmark` | `results/ppo_reduced.json` | Evaluation JSON for benchmark comparison |
| `--out` | `results/ppo_visualization.html` | Interactive HTML replay dashboard |
| `--png` | `results/ppo_visualization.png` | Static 3-panel Matplotlib summary figure |
| `--no-png` | `False` | Skip PNG output |

```bash
python scripts/visualize_ppo.py
python scripts/visualize_ppo.py --start P001 --end P010 --seed 0 --out results/ppo_p001_p010.html
```

### `3 × 5` Matrix Evaluation, Inference Enhancements & v2 Retraining

- **`poi` PPO (`scripts/ppo_waypoint_train.py`, `src/busroute/routing/ppo_waypoint.py`)**:
  trains `MaskablePPO` on `WaypointBusEnv` (49 POI waypoint actions + finish action) with `WaypointAttentionPolicy` (`use_pairwise_bias=True` for new v2 runs, auto-detected from checkpoint shape). At inference, `PoiPPOSolver` (`local_search=True`, `temperature=1.2`) runs Best-of-N temperature-ladder rollouts, **polishes every rollout**, then ranks the polished routes (`PoiACOSolver._result_key`). The polish is `_polish_route`: 2-opt segment reversal, 1-point relocation, 1-swap with unused candidates, and greedy repair. On the current checkpoint, 30 fixed evaluation episodes reach **120.00** mean score (`27.30` POIs, `100%` success) at `nr=1` (`results/ppo_waypoint_reduced.json`). Note that these are random scenarios; see §6.1 for the harder `H01 → H05` result and the structural limits.
- **Street PPO (`scripts/ppo_train.py`, `src/busroute/routing/ppo_train.py`)**:
  trains `MaskablePPO` on `BusRouteEnv` (`data/stage1_reduced/` → `checkpoints/ppo_reduced.zip`; `--graph full` → `checkpoints/ppo_full.zip`). At inference, `StreetPPOSolver` (`anti_loop=True`, `temperature=1.35`, `prune_cycles=True`) auto-detects legacy `13`-feature vs `15`-feature checkpoints, masks out directed edges already traversed since the last newly collected POI (plus non-POI U-turns on stochastic rollouts `1..N-1` while sampling across a linear `1.0 → temperature` ladder), and prunes zero-POI cycles. With inference upgrades on the existing `100×100` v1 checkpoints, 30-episode deterministic (`nr=1`) evaluation improves to **111.32** (`25.33` POIs, `100%` success) on `street-reduced` and **105.59** (`24.03` POIs, `93.3%` success, `0.0 m` narrow) on `street-full`.
- **Live `3 × 5` benchmark (`H01 → H05`, 120 min, `08:00`, `--workers 4 --ppo-rollouts 8`, current checkpoints)**:
  cells are `POIs / score`; PPO solve time in parentheses:

  | mode | `ppo` | `alns` | `vns` | `aco` |
  |---|---:|---:|---:|---:|
  | `poi` | **25 / 110.05** (3.1 s) | 27 / 118.74 | 27 / 118.74 | 26 / 114.03 |
  | `street-reduced` | 20 / 87.29 (4.0 s) | 16 / 70.16 | 16 / 70.16 | 23 / 100.69 |
  | `street-full` | 21 / 92.05 (4.3 s) | 16 / 70.16 | 16 / 70.16 | 24 / 105.05 |

  The `poi` row is the value after the Best-of-N fix; before it, the same command
  reported `24 / 105.59`. Street rows are unaffected (that solver has no
  pre-polish ranking step). PPO is the fastest `poi` solver but ranks fourth on
  score — see §6.1. The street `alns`/`vns` rows (16 POIs, ~70 score) also look
  anomalous versus `aco` on the same scenario and are worth a separate
  investigation.
- **Optional v2 Retraining Commands** (uses `EDGE_FEATURES = 15`, `revisit_penalty = 0.05`, `u_turn_penalty = 0.15`, `use_pairwise_bias = True`, `--min-ent-coef 0.008`):
  ```bash
  python scripts/ppo_waypoint_train.py --epochs 100 --episodes-per-epoch 100 --min-ent-coef 0.008
  python scripts/ppo_train.py --graph reduced --epochs 100 --episodes-per-epoch 100 --min-ent-coef 0.008
  python scripts/ppo_train.py --graph full --epochs 100 --episodes-per-epoch 100 --min-ent-coef 0.008
  ```

---

## 10. Pairwise training (`scripts/ppo_pairwise_train.py`)

Teacher's recipe: one specialist per `(origin, destination, start time)` instead of one generalist.
`train_pair()` in `ppo_train.py` fixes O, D, start minute and a **2 h budget (7200 s)**; every episode
restarts from O and ends on (1) reaching D or (2) `--max-steps` (default 512; 256–512), or running over budget.
It runs **1024 episodes** (a PPO update every 16), collects the travel time (`elapsed_min`) of every
episode that reaches D, and reports **min / max** next to the Dijkstra direct time.

```bash
python scripts/ppo_pairwise_train.py --pairs P001:P010 --times 08:00          # pilot
python scripts/ppo_pairwise_train.py --pairs all --workers 11                  # 49*48 pairs x 5 times
```

- Start times default to the 5 slot representatives `08:00,11:15,14:30,17:45,20:30`.
- Output is JSONL (`results/ppo_pairwise.jsonl`), one row per job, **resumable** (finished keys are skipped).
  Pairs whose direct time x 1.05 exceeds the budget are recorded as `infeasible`.
- `--device auto|cpu|cuda` moves only the PPO update to the device; episodes always run on a CPU copy of the
  policy (the env is CPU-bound and batch-1 forward passes are slower on GPU). With `--workers > 1` use CPU.
- Torch is pinned to 1 thread: batch-1 inference with 12 threads was ~7x slower (137 s vs 19 s per 32 episodes).
- Pilot P001 -> P010 @ 08:00 (12 threads, before pinning): direct 12.8 min, min 97.8 / max 120.0 min,
  1024/1024 reached D. The reward favours POI score, so routes fill the whole budget; min/max is the spread
  of explored routes, not a shortest-path estimate.
- Step-by-step instructions for another machine: `documentation/ppo_pairwise_howto.md`.

### 10.1 Standardisation (Dec 2026)

- **Data**: `GraphData.load()` now reads `data/final` (`road_nodes.csv`, `road_edges.csv`, `pois.csv`):
  per-slot edge times from the dataset, `ring_deep` edges blocked in `ban_noon`/`ban_evening`
  (also removed from the Dijkstra used by the mask), POI scores from `pois.csv`. The old parquet graph
  is still available with `GraphData.load(REDUCED_DIR)`.
- **Road-size reward** (`size_level`, points per km): big +0.1 (first pass over an edge only, so loops
  on big roads earn nothing), medium 0, small −0.5, local −2.0. Override with `level_reward_per_km`.
- **Shaping** is now potential-based in the strict sense: `F = γ·Φ(s') − Φ(s)`,
  `Φ(s) = −0.02 · min(time to nearest uncollected POI, budget) / 60`, `Φ(terminal) = 0`, with Φ(s')
  computed after the POI at s' is collected. Distances use the current time slot (was the start slot).
- **Mask** looks one slot change ahead: if driving the edge plus returning to B crosses into the next
  slot, the return time is `max(now, next slot)`, so the bus does not enter the ring right before a ban.
  Forced steps (no safe edge) are counted.
- **Evaluation**: after training, each job runs one greedy episode; `greedy_*` is the reported result.
  `best_*` = best training episode by POI score. Multiple seeds via `--seeds`; summary script
  `scripts/ppo_pairwise_summary.py`.
- Observation feature 3 is finite when B is unreachable (was NaN); tie-breaks between equidistant POIs
  pick the higher score so CPU and GPU envs stay identical (tested step by step).
