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

## 4. Will a GPU help?

Mostly **no; more CPU cores help far more.**
- Each episode is ~hundreds of environment steps (SciPy/NumPy on CPU) with one-at-a-time policy inference;
  that dominates the runtime and always runs on the CPU, even with `--device cuda`.
- `--device cuda` only moves the PPO *update* (64 updates per 1024-episode job) to the GPU. That part is small, so
  expect a modest gain at best. This was **not benchmarked on a GPU** (the dev machine has none).
- Use `--device cuda` only with `--workers 1` (CUDA contexts and forked workers do not mix); with `--workers > 1`
  the script forces CPU. For a sweep, prefer many CPU workers: one worker per core, torch pinned to 1 thread
  (12 threads was ~7x slower than 1).
- If the machine has a GPU, a quick check is worth it: run the pilot with `--device cpu` and `--device cuda`
  and compare the printed `s/job`.
