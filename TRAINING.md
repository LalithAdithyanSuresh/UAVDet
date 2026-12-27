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

## Test-dev evaluation (numbers for the paper)

Other VisDrone papers report the **test-dev** split (1,610 images). To evaluate a trained
checkpoint on it, with the same phone notifications:

```bash
python3 launch_train.py --eval-split test                    # single-scale
python3 launch_train.py --eval-split test --tta              # multi-scale (320/640/960) + flip TTA
python3 launch_train.py --eval-split test --checkpoint work_dirs/uavdet_fast_multigpu_visdrone/epoch_200.pth
python3 launch_train.py --eval-split val                     # the 548 val images
python3 launch_train.py --num-gpus 4 --eval-after-train test # train, then evaluate on test-dev
```

- **No training happens with `--eval-split`.** The launcher does the usual setup checks, downloads and converts
  test-dev if it is missing, picks one free GPU (`--gpus 3` to choose it), and runs `tools/deep_eval_visdrone.py`.
- **Checkpoint:** `--checkpoint PATH`, otherwise the **latest** checkpoint training wrote: mmengine's
  `last_checkpoint` pointer, else the newest `*.pth` in the work dir (`--work-dir` to point elsewhere).
- **Protocol:** every metric (AP, AP50, AP75, AP_s, AP_m, AP_l, AR) is computed at **maxDets=500**, the VisDrone /
  UAVDet Table 3 protocol. The trainer's built-in COCO metric does not do this: with `proposal_nums=(500, 100, 10)`
  pycocotools reports AP at 100 detections and AP50/AP75/AP_s/AP_m/AP_l at only 10. So take paper numbers from
  this command, not from the training log.
- **Density score:** off by default (plain class score, as in the paper). `--density-score-at-test` multiplies the
  density map into the score (ablation A6).
- **TTA:** keeps `--tta-max-dets` boxes per image after merging the views (default 500, the same as single-scale).
- **Live progress on your phone** (`--progress-every 10`, `--images-every 100`):
  - every 10 images: running AP50 / AP75 over all images so far, then precision / recall / F1 and
    small-object recall over the last 100 images, GT and detections per image, img/s and ETA. These are
    online approximations; the exact COCO numbers come at the end;
  - every 100 images: that image with boxes drawn (green = correct, red = false positive, orange = missed).
  - Messages are sent from a background thread, so inference never waits on the network.
  - ntfy.sh rate-limits bursts, so progress texts are spaced `--progress-min-interval` seconds apart
    (default 2) and a newer update replaces an unsent one. All images are sent.
  - Progress uses `--progress-priority low` (no sound).
- **Output:** `<work_dir>/deep_evaluation/<split>/`:
  - `paper_metrics_<split>_nodensmul[_tta].json`: AP / AP50 / AP75 / APs / APm / APl / AR500 in %, keyed like
    `BASS-Det_Paper/data/scores.json`;
  - the full text and JSON report, with:
    - AP / AP50 / AP75 / AP_s/m/l at 500 and at 100 detections, and AR@10/100/500 and AR_s/m/l;
    - AP at every IoU threshold 0.50 to 0.95;
    - per-class AP / AP50 / AP75 / AP_s/m/l / AR;
    - precision / recall / F1 (overall and per class) at the score threshold and at the best-F1 threshold;
    - GT and detection counts;
    - speed (ms/img, FPS, peak GPU memory; forward + NMS, no data loading; single-scale only);
  - plots: `pr_curves_*.png`, `per_class_ap_*.png`, `ap_vs_iou_f1_*.png`, and confusion matrices;
  - `detections_<split>.../`: 16 drawn images (the densest quarter plus evenly spaced others) and `gallery_*.jpg`;
  - `progress/`: the every-100th images.
- **ntfy at the end:**
  - the result, titled `... test | AP 25.6`, with all headline metrics, F1 and speed in the body;
  - the detection gallery, PR curves, per-class AP, AP-vs-IoU/F1 and the confusion matrix as images;
  - a high-priority alert if it fails or stalls.


## DOTA v1.0 evaluation (Task 2, horizontal boxes)

```bash
python3 launch_train.py --dataset dota1.0 --eval-split val  --data-root /home/jovyan/work/UAVDet-data --background
python3 launch_train.py --dataset dota1.0 --eval-split test --data-root /home/jovyan/work/UAVDet-data --background
```

- **Both splits:** inference on 1024 px tiles (200 px overlap, as in training); then the tiles are merged
  back onto the full images (shift by the tile offset, per-class NMS at IoU 0.3: `--merge-nms` in
  `tools/eval_dota.py`).
- **val (458 images):** scored like the official server's Task 2. That is VOC07 11-point AP50 per class;
  "difficult" objects are ignored; IoU uses the +1 pixel rule. The code is checked against the devkit's
  `voc_eval` logic. The extras are all-point AP50, mAP75, mAP50:95 and P/R/F1.
  It scores the Task 2 files themselves, so the number is exactly what an upload of the same files would give.
- **test (937 images, no public labels):**
  - the first run re-downloads DOTAv1.zip (~2 GB) for the test images and tiles them (~10.8k tiles);
  - it writes `Task2_submission_test.zip`: 15 flat `Task2_<class>.txt` files, one line per box,
    `image score xmin ymin xmax ymax`. Upload it to the DOTA server: DOTA-v1.0, Task 2;
  - plus `results_dota_test.zip` with every full image with its boxes drawn, the Task 2 files and the report.
- **Live ntfy:** progress counts tiles, so the defaults are one image every 500 tiles and a push at most every
  10 s (`--images-every`, `--progress-min-interval`). On test there are no labels, so progress shows
  detections per tile only.
- **Output:** `<work_dir>/deep_evaluation/dota_<split>/`: `dota_<split>_report.{txt,json}`,
  `paper_metrics_dota_<split>.json`, per-class AP and PR plots, a gallery.

## DOTA v1.0 stage-2 fine-tuning

Continues the finished 100-epoch DOTA model with the recipe that worked on VisDrone (`uavdet_finetune_stage2.py`):

- **Clean images:** no Mosaic or MixUp from the first iteration.
- **Low learning rate:** AdamW 3e-4, 500-iteration warm-up, then cosine decay to 1e-6, over 20 epochs.
- **Class-balanced sampling:** tiles with rare classes (helicopter, soccer-ball field, roundabout, ...) are repeated up to about sqrt(0.1 / class frequency) times per epoch. One epoch is therefore longer than in the 100-epoch run.

There are two configs:

| Config | Trains on | Use it for |
|---|---|---|
| `configs/uavdet/uavdet_dota_finetune_stage2.py` | train | val numbers for the paper (val stays held out) |
| `configs/uavdet/uavdet_dota_finetune_stage2_trainval.py` | train + val | the test-server submission, as Mask OBB and most Task 2 entries do. Its val score is not held out |

Each config starts by itself from the **latest checkpoint of the DOTA run** (`work_dirs/uavdet_fast_multigpu_dota/last_checkpoint`, e.g. `epoch_86.pth`; weights only, the 20-epoch schedule starts at epoch 0). Nothing to pass. It evaluates when it finishes (1 GPU, batch 8, a weight update every 2 batches = effective batch 16, as in the VisDrone stage 2):

    R=/home/jovyan/work/UAVDet-data
    python3 launch_train.py --dataset dota1.0 --config configs/uavdet/uavdet_dota_finetune_stage2.py \
        --num-gpus 1 --batch-size 8 --effective-batch 16 --data-root $R --retry-on-crash \
      && python3 launch_train.py --dataset dota1.0 --config configs/uavdet/uavdet_dota_finetune_stage2.py \
        --eval-split val --batch-size 8 --data-root $R

    python3 launch_train.py --dataset dota1.0 --config configs/uavdet/uavdet_dota_finetune_stage2_trainval.py \
        --num-gpus 1 --batch-size 8 --effective-batch 16 --data-root $R --retry-on-crash \
      && python3 launch_train.py --dataset dota1.0 --config configs/uavdet/uavdet_dota_finetune_stage2_trainval.py \
        --eval-split test --batch-size 8 --data-root $R --zip-results

- **Check it picked the right weights:** the log prints `[UAVDet] Fine-tuning from .../epoch_86.pth` before the first iteration.
- **Another checkpoint:** add `--cfg-options load_from=/path/to/epoch_N.pth`.
- **Work dirs:** `$R/work_dirs/uavdet_dota_finetune_stage2[_trainval]/`. The 100-epoch run is not touched.
- **After a crash:** re-run the same training command with `--resume` added. It continues the fine-tune from its own last checkpoint; if it crashed before the first one, it starts again from the DOTA weights (never from random weights).
- **In the paper:** report each fine-tuned model as its own row (stage-2 fine-tune; train or train+val), next to the 100-epoch single-scale result.

## Baseline: RTMDet-tiny on DOTA v1.0

`configs/rtmdet/rtmdet_tiny_scratch_dota.py` is the standard RTMDet-tiny (about 4.8M parameters), trained **from scratch** like BASS-Det. Everything except the model comes from `uavdet_fast_multigpu_dota.py`: the tiles, augmentation, 100-epoch schedule, optimizer, EMA, effective batch 64 and evaluation. Its results go to `work_dirs/rtmdet_tiny_scratch_dota/`.

    R=/home/jovyan/work/UAVDet-data
    C=configs/rtmdet/rtmdet_tiny_scratch_dota.py
    python3 launch_train.py --dataset dota1.0 --config $C --num-gpus 1 --batch-size 8 --data-root $R && \
    python3 launch_train.py --dataset dota1.0 --config $C --eval-split val  --data-root $R && \
    python3 launch_train.py --dataset dota1.0 --config $C --eval-split test --data-root $R --zip-results

Upload the test run's `Task2_submission_test.zip` to the DOTA server (Task 2), as for BASS-Det. If training stops, add `--resume` to the first command.

## Qualitative figure for the paper

`tools/qualitative_figure.py` runs UAVDet and BASS-Det on the same VisDrone images and writes `fig_qualitative.pdf` / `.png`. The five columns are: ground truth, UAVDet, BASS-Det, the stride-8 gate map s, and the density map M. It also writes `fig_qualitative.json` with per-image counts (correct, false positives, missed).

- **Image choice:** a fixed rule, not results: the most crowded val images, each zoomed onto its most crowded region.
- **UAVDet checkpoint:** if it has no scale-axis-scan weights, its neck is built without the scan.

      .venv/bin/python tools/qualitative_figure.py \
          --ours-ckpt work_dirs/uavdet_a6000_2gpu_visdrone/epoch_200.pth \
          --base-ckpt work_dirs/uavdet_m_8xb32-200e_visdrone/epoch_200.pth --n 3 --out-dir paper_figures

- **Options:** `--image-ids` picks images by hand, `--crop 1` shows full images, `--score-thr` changes the box threshold (default 0.3).
- **Into the paper:** copy `fig_qualitative.pdf` into the paper's `figures/` folder. The paper includes it automatically.

## Results zip (test split, both datasets)

- **What it is:** every test run also writes one zip with:
  - every image with its boxes drawn (VisDrone test-dev: green correct, red false positive, orange missed;
    DOTA test: blue boxes, since there are no labels);
  - the raw predictions: VisDrone txt format `x,y,w,h,score,category,-1,-1` per image, or the DOTA Task 2 files;
  - the metrics report and the plots.
- **Where:**
  - VisDrone: `<work_dir>/deep_evaluation/test/results_visdrone_test_nodensmul.zip`
  - DOTA: `<work_dir>/deep_evaluation/dota_test/results_dota_test.zip`
- **Val too:** add `--zip-results` to the launcher's eval command. Add `--reuse-predictions` as well to skip
  inference and reuse the predictions from the earlier run of that split (only merging, scoring, drawing and
  zipping run again: minutes instead of the full inference):

      python3 launch_train.py --dataset dota1.0 --eval-split val --zip-results --reuse-predictions \
          --data-root /home/jovyan/work/UAVDet-data

  The zip is then `deep_evaluation/dota_val/results_dota_val.zip` (or `val/results_visdrone_val_nodensmul.zip`),
  with ground truth drawn too.
- **Skip it:** `--no-zip` on the eval scripts.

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
