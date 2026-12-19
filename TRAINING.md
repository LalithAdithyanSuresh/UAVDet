# Training UAVDet on the shared GPU server

One command does everything: checks the machine, picks free GPUs, builds the
virtualenv, installs dependencies, compiles the Mamba CUDA kernel, runs the
unit tests, downloads and converts VisDrone, and starts DDP training.

```bash
cd UAVDet
python3 launch_train.py --dataset dota1.0 --num-gpus 4 --background   # DOTA v1.0
python3 launch_train.py --dataset visdrone --num-gpus 4 --background  # VisDrone (default)
tail -f logs/launch_*.log                                             # watch it
```

Run `python3 launch_train.py --num-gpus 4 --dry-run` first to see which GPUs it
would pick without installing anything.

## Everything stays inside the repo folder

The launcher writes nothing to your home directory or `/tmp`:

| What | Where |
|---|---|
| Virtualenv | `.venv/` |
| Raw datasets, DOTA tiles | `datasets/` |
| Dataset links + COCO json | `data/` |
| pip, torch, timm/HuggingFace, CUDA kernel, matplotlib, uv caches; temp files | `.cache/` |
| Training checkpoints, logs, sanity images | `work_dirs/` |
| Background-mode logs | `logs/` |

All of these are in `.gitignore`. To wipe everything, delete those folders.

If the repo's disk is too small, put all of it on another disk while the code
stays where it is (the launcher prints the disks that have room when it stops
for lack of space):

```bash
python3 launch_train.py --dataset dota1.0 --num-gpus 1 --data-root /home/jovyan/work/UAVDet-data
```
(DataLoader workers still use `/dev/shm`, which is shared memory in RAM, not disk.)

## What it decides for you

| Thing | Default | Change with |
|---|---|---|
| Too few GPUs | stops and says how many exist | `--allow-fewer-gpus` trains on whatever is free |
| GPUs | the N least-busy GPUs with no processes, ≤1500 MiB used, ≤10 % util | `--num-gpus`, `--gpus 1,3,5,7`, `--max-mem-used`, `--max-util`, `--wait-for-gpus 60` |
| Batch | measured automatically: real forward/backward/optimizer steps at the training size with AMP and dense boxes, doubling 1, 2, 4, ... until memory runs out, keeping 15 % free. Gradient accumulation keeps the effective batch at 64 (same as the reported results). Cached per GPU model in `.cache/batch_probe.json`; lowered automatically after a real OOM | `--batch-size N` (manual), `--no-auto-batch`, `--batch-margin`, `--max-batch`, `--reprobe-batch`, `--effective-batch` |
| DataLoader workers | from the CPU count (2–10 per GPU) | `--workers` |
| Dataset | VisDrone | `--dataset visdrone` or `--dataset dota1.0` |
| Config | `uavdet_fast_multigpu_visdrone.py` / `uavdet_fast_multigpu_dota.py` in `configs/uavdet/` | `--config` |
| Virtualenv | `./.venv` inside the repo (reused if it already works) | `--venv` |
| Raw data | `./datasets/VisDrone` → `data/coco/`, or `./datasets/DOTAv1` → tiles → `data/dota1.0/` (downloaded if missing) | `--data-dir` |
| Notifications | ntfy.sh topic `UAVDET-TRAIN-2026` | `--ntfy-topic`, `--ntfy-server`, `--no-notify` |

Resume after a stop: `python3 launch_train.py --num-gpus 4 --resume --background`.

## Phone notifications

Install the ntfy app and subscribe to `UAVDET-TRAIN-2026`. You get:

* one message when training starts (dataset, GPUs, batch, epochs)
* **one message per finished epoch**: status and % done, train loss, the
  validation mAP / mAP50 / mAP_small (new or most recent), best so far, ETA and
  the expected finish time, and the GPUs in use
* automatic retries (out of memory, DataLoader crash)
* no output for 45 minutes (likely NCCL hang or full disk), high priority
* setup failure or crash, with the last error line, high priority
* finished, with the best mAP and where the checkpoints are

* sanity-check pictures at iterations 10, 25, 50, 100, 200, 400, 700 and
  1000: predictions on the same 4 val images (panels: ground truth, LoG prior,
  predictions, error map, Mamba route), with precision/recall in the text.
  Full-size PNGs are in `<work_dir>/sanity_vis/`. Early on, expect almost no
  confident boxes; by iteration 1000 you should see boxes landing on objects.

Validation (COCO mAP) runs after every epoch, so every epoch message has a
fresh score. Use `--epoch-priority low` to make the per-epoch messages silent.

## Speed settings in the fast config

Same model, optimizer, LR schedule, augmentation and effective batch as
`uavdet_a6000_2gpu_visdrone.py`. Only throughput settings change:

* DataLoader workers on (the A6000 config had `num_workers=0`, which leaves
  the GPUs waiting on Mosaic/MixUp decoding)
* `cudnn_benchmark=True` (inputs are always 640×640)
* log every 50 iterations instead of every iteration
* validate every epoch (fast: VisDrone val is 548 images)
* the visualisation hook runs only 8 times in the first 1000 iterations
  instead of every 50 iterations
* AMP (fp16) and SyncBN as before; torchrun `--standalone` so other jobs on the
  server don't clash on ports; `CUDA_DEVICE_ORDER=PCI_BUS_ID` so GPU ids match
  `nvidia-smi`

The Mamba `selective_scan` CUDA kernel needs a CUDA toolkit (nvcc) matching
PyTorch's CUDA version. If the machine has none, the launcher installs one with
conda into `.cache/cuda-12.1/` (plus gcc 11 if there is no compiler). If that is
not possible it continues with the slower PyTorch scan and says so in the start
notification. `--require-scan-kernel` stops instead; `--no-cuda-install` skips
the conda install.

Batch size doubles on 80 GB+ GPUs (A100/H100/H200), keeping the effective
batch at 64. If `/dev/shm` is small (many containers default to 64 MB),
DataLoader workers are reduced, possibly to 0, which slows data loading. Ask the
admin for a larger `/dev/shm` (e.g. 16 GB).

## DOTA v1.0 details

* Downloaded from a GitHub mirror of DOTA v1.0 (~2 GB). The unlabeled test
  split is skipped.
* Images are cut into 1024×1024 tiles with 200 px overlap (standard DOTA
  single-scale protocol). Oriented boxes become horizontal boxes; an object is
  kept in a tile if ≥70 % of its box is inside. "Difficult" objects are marked
  as ignore.
* 15 classes, 1024 px training, vertical + horizontal flips, 100 epochs
  (pipeline switch at 90), 4 images per GPU with effective batch 64.
* Reported mAP is COCO-style on the val tiles, not the official DOTA server
  metric.
