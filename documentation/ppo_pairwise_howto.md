# How to train pairwise PPO (for the training machine)

Pairwise PPO trains one specialist per `(origin, destination, start time)`: fixed O/D, fixed start time,
fixed **2 h budget**, each episode restarts from O and ends on reaching D or after `--max-steps`
(default 512). 1024 episodes per job; the result is the **min / max travel time** over the episodes that
reached D. Background and design: `documentation/ppo.md` section 10.

## 1. Setup

```bash
git checkout duc && git pull
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
python scripts/reduce_graph.py          # only if data/stage1_reduced/*.parquet is missing
pytest tests/test_ppo_pairwise.py -q    # sanity check (CUDA test runs only if a GPU is visible)
```

## 2. Pilot first (measure speed before the full sweep)

```bash
python scripts/ppo_pairwise_train.py --pairs P001:P010 --times 08:00 --out results/pilot.jsonl
```

Reference on the original 12-core CPU box: ~10 min per job with one thread (1331 s before the thread pin).
Multiply by `11,760 jobs / workers` to estimate the full run; it is **days**, not hours.

## 3. Full / partial runs

```bash
# all 49x48 ordered POI pairs x 5 slot times (11,760 jobs)
python scripts/ppo_pairwise_train.py --pairs all --workers <cores-1> --out results/ppo_pairwise.jsonl

# cheaper: fewer times, a sample of jobs, or warm start from the generalist
python scripts/ppo_pairwise_train.py --pairs all --times 08:00,14:30 --workers 15
python scripts/ppo_pairwise_train.py --pairs all --limit 50 --workers 15
python scripts/ppo_pairwise_train.py --pairs all --init-checkpoint checkpoints/ppo_reduced.zip --workers 15
```

- **Resumable**: re-run the same command after an interruption; finished `(O, D, time)` keys in the JSONL are skipped.
- Output: one JSON row per job (`min_min`, `max_min`, `mean_min`, `n_success`, `direct_min`, `status`, ...).
  `--save-times` also stores every episode's travel time; `--save-checkpoints DIR` saves one ~585 KB `.zip` per job.
- Share the JSONL back through git (or copy it); it is append-only, so merge machines' files with `cat`.
- Start times are the 5 slot representatives `08:00,11:15,14:30,17:45,20:30`.

## 4. GPU training (recommended) — `scripts/ppo_pairwise_gpu_train.py`

The GPU trainer runs the whole environment as torch tensors and trains `--jobs-per-batch`
specialists at once, so the GPU does help here (unlike the CPU script above).

```bash
# 1) speed check (~5 min): compare s/job for 32 / 64 / 128 jobs per batch, keep the fastest
python scripts/ppo_pairwise_gpu_train.py --pairs all --limit 128 --jobs-per-batch 128 --out results/bench.jsonl
# 2) full sweep, one seed (resumable)
python scripts/ppo_pairwise_gpu_train.py --pairs all --jobs-per-batch 128 --save-checkpoints checkpoints/pairwise
# 3) stability check: same 100 random jobs with 3 seeds, then summarise
python scripts/ppo_pairwise_gpu_train.py --pairs all --sample 100 --seeds 0,1,2 --out results/ppo_pairwise_seeds.jsonl
python scripts/ppo_pairwise_summary.py results/ppo_pairwise_seeds.jsonl
```

### What each JSONL row means (v2, `results/ppo_pairwise_v2.jsonl`)

| Field | Meaning |
|---|---|
| `greedy_success`, `greedy_score`, `greedy_min`, `greedy_pois`, `greedy_n_pois` | **Main result.** The trained policy run once deterministically (arg-max action). |
| `greedy_forced_steps` | Steps where no edge was safe and the mask forced the fastest edge to B. `0` = the policy reached B on its own. |
| `best_score`, `best_min` | Highest-POI-score episode that reached B in time during training. |
| `n_success`, `min_min`, `max_min`, `mean_min`, `mean_score` | Statistics of the 1024 **training** episodes (include early random ones); kept for compatibility, not the model's result. |
| `n_forced_episodes` | Training episodes that needed at least one forced step. |
| `seed` | Training seed; job key is `(start, end, time, seed)`. |

Report `greedy_score` / clean success (`greedy_success` and `greedy_forced_steps == 0`) and the
seed spread from `ppo_pairwise_summary.py`, not `min_min`/`max_min`.

## 5. CPU vs GPU

- `scripts/ppo_pairwise_train.py` (CPU, one job per worker): ~530 s/job with one thread.
- `scripts/ppo_pairwise_gpu_train.py`: ~3.2 s/job measured with 32 jobs per batch (Dec 2026 run).
  The loop is bound by kernel launches, so more jobs per batch lowers s/job almost linearly until
  the GPU is saturated; try 64/128.
