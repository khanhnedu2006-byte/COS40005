# How to train the PPO model on GPU

Output: **`checkpoints/ppo_training.safetensors`** (one file, loaded by the web backend for the
`ppo` algorithm). Background: `documentation/ppo.md` section 10.

## Setup (once)

```bash
git checkout duc && git pull
python -m venv .venv
.venv\Scripts\activate            # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt && pip install -e .
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The last line must print `True` and the GPU name. RTX 50xx cards need a CUDA 12.8+ build of PyTorch.

## Train

```bash
python scripts/ppo_gpu_train.py --epochs 1024 --envs 512 --device cuda
```

- Prints one line per epoch (score, success, seconds, ETA) and a `VAL` line every 32 epochs.
- `results/ppo_training_log.csv` has every epoch; `checkpoints/ppo_training.safetensors` is updated
  whenever the validation score improves.
- Interrupted, or the validation score still rising at the end: continue with
  `python scripts/ppo_gpu_train.py --epochs 2048 --envs 512 --device cuda --resume`.
- Out of GPU memory: use `--envs 256`.

## Use

Start the web app as usual and choose **PPO** — the checkpoint field defaults to
`checkpoints/ppo_training.safetensors`. `checkpoints/` is git-ignored; share the file directly.
