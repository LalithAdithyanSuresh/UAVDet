#!/usr/bin/env python3
"""
UAVDet one-shot training launcher
=================================

One command, from a fresh clone on a shared Linux GPU server to a running
multi-GPU training job:

    python3 launch_train.py --num-gpus 4                # foreground
    python3 launch_train.py --num-gpus 4 --background   # survives SSH logout

What it does, in order (each step is skipped when already satisfied):

  1. Pre-flight checks: Linux, nvidia-smi, driver, GPU compute capability,
     disk space, a Python that PyTorch 2.1 supports, nvcc for the Mamba kernel.
  2. Picks the N least-busy *free* GPUs from nvidia-smi (no other processes,
     low memory use, low utilisation). Can wait for GPUs with --wait-for-gpus.
  3. Reuses a working virtualenv, or creates one at ./.venv.
  4. Installs PyTorch 2.1.2 (CUDA 11.8 or 12.1, picked from nvcc/driver),
     mmengine, mmcv 2.1.0 (prebuilt wheel when possible) and the rest.
  5. Compiles the selective_scan CUDA kernel (the PyTorch fallback is many
     times slower, so the launcher refuses to train without it unless you pass
     --allow-scan-fallback).
  6. Runs the V1 unit tests.
  7. Finds VisDrone-DET 2019 on disk, or downloads it, converts it to COCO
     json and links it into data/coco/.
  8. Launches DDP training with torchrun on the chosen GPUs (AMP, tuned
     DataLoader workers, cudnn.benchmark, free master port), supervises it,
     retries on OOM / DataLoader-worker crashes with --resume, and sends a
     small number of ntfy push notifications.

Datasets: --dataset visdrone (default) or --dataset dota1.0. DOTA v1.0 is
downloaded, cut into 1024 px tiles with 200 px overlap, converted to
horizontal-box COCO json, and trained with configs/uavdet/uavdet_fast_multigpu_dota.py.

Evaluation only (VisDrone): --eval-split test evaluates a trained checkpoint on
VisDrone2019-DET test-dev (1,610 images; --eval-split val for the 548 val images)
instead of training, with the paper protocol (maxDets=500 for every metric, via
tools/deep_eval_visdrone.py). Add --tta for multi-scale + flip test-time augmentation.
--eval-after-train test does the same automatically once training finishes.

    python3 launch_train.py --eval-split test                       # best/epoch_200 checkpoint
    python3 launch_train.py --eval-split test --tta --background
    python3 launch_train.py --eval-split test --checkpoint work_dirs/x/epoch_200.pth

Notifications (topic UAVDET-TRAIN-2026 on ntfy.sh by default): one message per
finished epoch (status, train loss, this epoch's val mAP, best mAP, ETA),
sanity-check prediction images at iters 10/25/50/100/200/400/700/1000, started,
automatic retries, a stall (no output for 45 min), crashes/setup failures, and
the finish.

This file only uses the Python standard library so it can run before the
virtualenv exists.
"""

import argparse
import collections
import datetime as _dt
import glob
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile

REPO = os.path.dirname(os.path.abspath(__file__))
ROOT = REPO  # where venv / datasets / caches / work_dirs / logs go; --data-root moves it
DATASETS = {
    "visdrone": dict(
        label="VisDrone",
        config="configs/uavdet/uavdet_fast_multigpu_visdrone.py",
        data_dir="datasets/VisDrone",
        coco_root="data/coco",
        splits={"train": ("train2017", "annotations/instances_train2017.json"),
                "val": ("val2017", "annotations/instances_val2017.json")},
        batch_size=8,
        disk_gb=15),
    "dota1.0": dict(
        label="DOTA",
        config="configs/uavdet/uavdet_fast_multigpu_dota.py",
        data_dir="datasets/DOTAv1",
        coco_root="data/dota1.0",
        splits={"train": ("train", "annotations/instances_train.json"),
                "val": ("val", "annotations/instances_val.json")},
        batch_size=4,  # 1024 px inputs
        disk_gb=30),
}
LABEL = "UAVDet"
EFFECTIVE_BATCH = 64  # what the published V1 runs used (8/GPU x 2 GPUs x accum 4)

TORCH_VERSION = "2.1.2"
TORCHVISION_VERSION = "0.16.2"
MMCV_VERSION = "2.1.0"

VISDRONE_URLS = {
    # Mirror of the official VisDrone2019-DET release, hosted on GitHub.
    "train": "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-train.zip",
    "val": "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-val.zip",
    "test": "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-test-dev.zip",
}
VISDRONE_DIRNAMES = {"train": "VisDrone2019-DET-train", "val": "VisDrone2019-DET-val",
                     "test": "VisDrone2019-DET-test-dev"}
COCO_SPLITS = {"train": "train2017", "val": "val2017", "test": "test2017"}
DOTA_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/DOTAv1.zip"  # mirror of DOTA v1.0
DOTA_CLASSES = ["plane", "ship", "storage-tank", "baseball-diamond", "tennis-court", "basketball-court",
                "ground-track-field", "harbor", "bridge", "large-vehicle", "small-vehicle", "helicopter",
                "roundabout", "soccer-ball-field", "swimming-pool"]
VISDRONE_CLASSES = ["pedestrian", "people", "bicycle", "car", "van", "truck",
                    "tricycle", "awning-tricycle", "bus", "motor"]

def keep_everything_in_repo():
    """Point every cache / temp location we know of at <root>/.cache so nothing is
    written to ~ or /tmp. Child processes (pip, torchrun, nvcc, ninja, conda) inherit it.
    <root> is the repo folder unless --data-root is given."""
    cache = os.path.join(ROOT, ".cache")
    dirs = {
        "XDG_CACHE_HOME": cache,                                  # generic ~/.cache users
        "XDG_CONFIG_HOME": os.path.join(cache, "config"),
        "XDG_DATA_HOME": os.path.join(cache, "share"),
        "PIP_CACHE_DIR": os.path.join(cache, "pip"),
        "TORCH_HOME": os.path.join(cache, "torch"),               # torch hub / pretrained weights
        "TORCH_EXTENSIONS_DIR": os.path.join(cache, "torch_extensions"),
        "HF_HOME": os.path.join(cache, "huggingface"),            # timm pretrained weights
        "MPLCONFIGDIR": os.path.join(cache, "matplotlib"),
        "CUDA_CACHE_PATH": os.path.join(cache, "nv_compute"),     # instead of ~/.nv
        "TRITON_CACHE_DIR": os.path.join(cache, "triton"),
        "NUMBA_CACHE_DIR": os.path.join(cache, "numba"),
        "UV_CACHE_DIR": os.path.join(cache, "uv"),
        "UV_PYTHON_INSTALL_DIR": os.path.join(cache, "uv-python"),
        "CONDA_PKGS_DIRS": os.path.join(cache, "conda-pkgs"),
        "TMPDIR": os.path.join(cache, "tmp"),                     # pip builds, DDP batch-size sync files
        "TEMP": os.path.join(cache, "tmp"),
        "TMP": os.path.join(cache, "tmp"),
    }
    for k, v in dirs.items():
        os.makedirs(v, exist_ok=True)
        os.environ[k] = v
    os.environ["PYTHONUSERBASE"] = os.path.join(cache, "pyuser")  # no ~/.local installs
    os.environ["PIP_USER"] = "0"
    import tempfile
    tempfile.tempdir = dirs["TMPDIR"]


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


# ─────────────────────────────────────────────────────────────────────────────
# Small helpers
# ─────────────────────────────────────────────────────────────────────────────
class LaunchError(RuntimeError):
    """A failure with a message that tells the user what to do."""


def log(msg=""):
    print(f"[launch {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def header(step, total, title):
    print(f"\n{'=' * 78}\n  Step {step}/{total}: {title}\n{'=' * 78}", flush=True)


def run(cmd, check=True, capture=False, env=None, cwd=None, timeout=None):
    """Run a command, streaming output unless capture=True."""
    if capture:
        res = subprocess.run(cmd, text=True, capture_output=True, env=env, cwd=cwd, timeout=timeout)
    else:
        res = subprocess.run(cmd, text=True, env=env, cwd=cwd, timeout=timeout)
    if check and res.returncode != 0:
        extra = ""
        if capture:
            extra = "\n" + "\n".join((res.stdout + res.stderr).strip().splitlines()[-25:])
        raise LaunchError(f"Command failed ({res.returncode}): {' '.join(map(str, cmd))}{extra}")
    return res


def human_duration(seconds):
    seconds = int(seconds)
    d, rem = divmod(seconds, 86400)
    h, rem = divmod(rem, 3600)
    m, _ = divmod(rem, 60)
    if d:
        return f"{d}d {h}h {m}m"
    if h:
        return f"{h}h {m}m"
    return f"{m}m"


def cpu_budget():
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 8


# ─────────────────────────────────────────────────────────────────────────────
# ntfy notifications (sparse on purpose)
# ─────────────────────────────────────────────────────────────────────────────
class Notifier:
    PRIORITY = {"min": 1, "low": 2, "default": 3, "high": 4, "urgent": 5}

    def __init__(self, server, topic, enabled=True, host_tag=None):
        self.url = f"{server.rstrip('/')}/{topic}" if topic else None
        self.enabled = enabled and bool(self.url)
        self.host = host_tag or socket.gethostname()

    def send_file(self, title, message, path, priority="default", tags=()):
        """Message with an image attachment (falls back to text if the file is missing)."""
        if not self.enabled:
            return
        if not os.path.isfile(path) or os.path.getsize(path) > 14 * 1024 * 1024:
            return self.send(title, message, priority, tags)
        with open(path, "rb") as f:
            data = f.read()
        req = urllib.request.Request(self.url, data=data, method="PUT")
        req.add_header("Title", f"[{self.host}] {title}".encode("ascii", "replace").decode("ascii"))
        req.add_header("Message", message.encode("ascii", "replace").decode("ascii").replace("\n", " "))
        req.add_header("Filename", os.path.basename(path))
        req.add_header("Priority", str(self.PRIORITY.get(priority, 3)))
        if tags:
            req.add_header("Tags", ",".join(tags))
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                resp.read()
        except Exception as e:  # noqa: BLE001
            log(f"(ntfy) image not sent ({e}); sending text only")
            self.send(title, message, priority, tags)

    def send(self, title, body, priority="default", tags=()):
        """Never raises: a notification problem must not kill a training run."""
        if not self.enabled:
            return
        # HTTP headers must be latin-1: keep the title plain ASCII, emoji go in Tags.
        safe_title = f"[{self.host}] {title}".encode("ascii", "replace").decode("ascii")
        req = urllib.request.Request(self.url, data=body.encode("utf-8"), method="POST")
        req.add_header("Title", safe_title)
        req.add_header("Priority", str(self.PRIORITY.get(priority, 3)))
        if tags:
            req.add_header("Tags", ",".join(tags))
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                resp.read()
        except Exception as e:  # noqa: BLE001
            log(f"(ntfy) notification not sent: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# Step 1: pre-flight
# ─────────────────────────────────────────────────────────────────────────────
def nvidia_smi_query(fields, kind="gpu"):
    flag = "--query-gpu" if kind == "gpu" else "--query-compute-apps"
    res = run(["nvidia-smi", f"{flag}={','.join(fields)}", "--format=csv,noheader,nounits"],
              capture=True, check=False, timeout=60)
    if res.returncode != 0:
        return None
    rows = []
    for line in res.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == len(fields):
            rows.append(dict(zip(fields, parts)))
    return rows


def parse_version(text):
    m = re.search(r"(\d+)\.(\d+)", text or "")
    return (int(m.group(1)), int(m.group(2))) if m else None


def find_nvcc():
    cands = []
    if os.environ.get("CUDA_HOME"):
        cands.append(os.path.join(os.environ["CUDA_HOME"], "bin", "nvcc"))
    w = shutil.which("nvcc")
    if w:
        cands.append(w)
    cands += sorted(glob.glob("/usr/local/cuda*/bin/nvcc"), reverse=True)
    cands += sorted(glob.glob("/opt/cuda*/bin/nvcc"), reverse=True)
    for c in cands:
        if os.path.isfile(c) and os.access(c, os.X_OK):
            res = run([c, "--version"], capture=True, check=False)
            m = re.search(r"release (\d+)\.(\d+)", res.stdout)
            if m:
                return {"path": c, "home": os.path.dirname(os.path.dirname(os.path.realpath(c))),
                        "version": (int(m.group(1)), int(m.group(2)))}
    return None


def nvcc_candidates_for(major):
    """All nvcc installs with a given CUDA major version (torch needs a match)."""
    out = []
    for c in sorted(glob.glob("/usr/local/cuda*/bin/nvcc"), reverse=True) + \
            sorted(glob.glob("/opt/cuda*/bin/nvcc"), reverse=True):
        res = run([c, "--version"], capture=True, check=False)
        m = re.search(r"release (\d+)\.(\d+)", res.stdout)
        if m and int(m.group(1)) == major:
            out.append({"path": c, "home": os.path.dirname(os.path.dirname(os.path.realpath(c))),
                        "version": (int(m.group(1)), int(m.group(2)))})
    return out


def python_candidates():
    """Pythons PyTorch 2.1 supports (3.8-3.11), best first."""
    seen, found = set(), []
    names = ["python3.10", "python3.11", "python3.9", "python3.8", "python3"]
    for n in names:
        p = shutil.which(n)
        if not p or os.path.realpath(p) in seen:
            continue
        seen.add(os.path.realpath(p))
        res = run([p, "-c", "import sys,venv;print('%d.%d'%sys.version_info[:2])"], capture=True, check=False)
        if res.returncode == 0:
            v = parse_version(res.stdout)
            if v and (3, 8) <= v <= (3, 11):
                found.append((p, v))
    return found


def preflight(args, state):
    if not sys.platform.startswith("linux"):
        raise LaunchError("This launcher targets the Linux GPU server (it found %s)." % sys.platform)
    if not shutil.which("nvidia-smi"):
        raise LaunchError("nvidia-smi not found. Run this on the GPU server with NVIDIA drivers installed.")

    gpus = nvidia_smi_query(["index", "name", "memory.total", "driver_version", "compute_cap"])
    if gpus is None:
        gpus = nvidia_smi_query(["index", "name", "memory.total", "driver_version"])
    if not gpus:
        raise LaunchError("nvidia-smi returned no GPUs.")
    state["gpu_names"] = {g["index"]: g["name"] for g in gpus}
    driver = parse_version(gpus[0]["driver_version"])
    state["driver"] = driver
    log(f"{len(gpus)} GPUs visible, driver {gpus[0]['driver_version']}: "
        f"{', '.join(sorted(set(g['name'] for g in gpus)))}")

    caps = [parse_version(g.get("compute_cap", "")) for g in gpus if g.get("compute_cap")]
    if caps and max(caps) >= (10, 0):
        raise LaunchError(
            "These GPUs are Blackwell (compute capability >= 10.0). PyTorch 2.1 / mmcv 2.1 and the "
            "selective_scan build flags in this repo do not support them yet. Tell Claude which GPUs "
            "the server has and the launcher will get a newer-stack profile.")
    if caps and min(caps) < (7, 0):
        log("WARNING: some GPUs are older than Volta (sm_70); the Mamba kernel is only built for "
            "sm_70/80/90 so those GPUs will be skipped by the kernel build.")

    state["vram_gb"] = min(float(g["memory.total"]) for g in gpus) / 1024
    if args.num_gpus > len(gpus):
        if args.allow_fewer_gpus:
            log(f"WARNING: --num-gpus {args.num_gpus} but only {len(gpus)} GPU(s) exist; "
                f"continuing with {len(gpus)} (--allow-fewer-gpus).")
            args.num_gpus = len(gpus)
        else:
            raise LaunchError(
                f"--num-gpus {args.num_gpus} but this machine only has {len(gpus)} GPU(s).\n"
                f"Re-run with --num-gpus {len(gpus)}, or add --allow-fewer-gpus to use whatever is available.")

    # CUDA flavour for the PyTorch wheels: must match nvcc's major version so the
    # selective_scan kernel can be compiled against it.
    nvcc = find_nvcc()
    cu = None
    if nvcc:
        log(f"nvcc {nvcc['version'][0]}.{nvcc['version'][1]} at {nvcc['path']}")
        if nvcc["version"][0] >= 12:
            cu = "cu121"
        elif nvcc["version"] >= (11, 8):
            cu = "cu118"
        else:
            log("nvcc is older than 11.8; looking for a newer CUDA toolkit...")
            newer = nvcc_candidates_for(12) or [c for c in nvcc_candidates_for(11) if c["version"] >= (11, 8)]
            if newer:
                nvcc = newer[0]
                cu = "cu121" if nvcc["version"][0] >= 12 else "cu118"
            else:
                nvcc = None
    if cu is None:
        if driver and driver >= (530, 0):
            cu = "cu121"
        elif driver and driver >= (520, 0):
            cu = "cu118"
        else:
            raise LaunchError(f"NVIDIA driver {driver} is too old for PyTorch 2.1 (need >= 520).")
    if cu == "cu121" and driver and driver < (530, 0):
        cu = "cu118"
    state["cu"] = cu
    state["nvcc"] = nvcc
    if not nvcc:
        log("No CUDA toolkit (nvcc) on this machine. The launcher will install one with conda for the "
            "Mamba kernel if needed (--no-cuda-install to skip), otherwise it uses the slower PyTorch scan.")

    os.makedirs(ROOT, exist_ok=True)
    free_gb = shutil.disk_usage(ROOT).free / 1e9
    log(f"Storage root: {ROOT} ({free_gb:.0f} GB free)")
    need = DATASETS[args.dataset]["disk_gb"]
    if free_gb < need and not os.path.exists(os.path.join(REPO, DATASETS[args.dataset]["coco_root"])):
        raise LaunchError(disk_space_help(free_gb, need, args))

    for tool in ("gcc", "g++"):
        if not shutil.which(tool):
            log(f"Note: {tool} not found; a compiler will be installed with the CUDA toolkit if needed.")

    try:
        shm = shutil.disk_usage("/dev/shm").total
    except OSError:
        shm = 0
    state["shm_bytes"] = shm
    if shm < 2 * 1024 ** 3:
        log(f"WARNING: /dev/shm is only {shm / 1024 ** 2:.0f} MB. PyTorch DataLoader workers pass batches "
            f"through it, so the number of workers will be limited (possibly to 0, i.e. slower data loading). "
            f"Ask the admin to give the container a bigger /dev/shm (docker --shm-size=16g, or a Kubernetes "
            f"emptyDir with medium: Memory mounted at /dev/shm).")

    for p in ["configs", "mmdet", "tools/train.py", "selective_scan", args.config]:
        if not os.path.exists(os.path.join(REPO, p)):
            raise LaunchError(f"Missing {p} — run launch_train.py from the UAVDet repo root.")


def disk_space_help(free_gb, need, args):
    """Explain the problem and list mounted disks that would work, with a ready command."""
    good = []
    seen, seen_dev = set(), set()
    try:
        with open("/proc/mounts") as f:
            mounts = [line.split()[1].replace("\\040", " ") for line in f]
    except OSError:
        mounts = []
    for m in mounts + [os.path.expanduser("~")]:
        if m in seen or m.startswith(("/proc", "/sys", "/dev", "/run", "/boot", "/snap", "/etc", "/usr")):
            continue
        seen.add(m)
        if not os.path.isdir(m) or not os.access(m, os.W_OK):
            continue
        try:
            free = shutil.disk_usage(m).free / 1e9
            dev = os.stat(m).st_dev
        except OSError:
            continue
        if dev in seen_dev:
            continue  # same filesystem already listed
        seen_dev.add(dev)
        if free >= need and free > free_gb + 1:
            good.append((free, m))
    good.sort(reverse=True)
    msg = (f"Only {free_gb:.1f} GB free at {ROOT}. {DATASETS[args.dataset]['label']} needs ~{need} GB "
           f"(venv ~7 GB, CUDA toolkit ~3 GB, dataset, tiles, checkpoints).")
    if good:
        argv = [a for a in sys.argv[1:] if not a.startswith("--data-root")]
        target = os.path.join(good[0][1], "UAVDet-data")
        msg += ("\nWritable disks with enough space:\n" +
                "\n".join(f"    {m}  ({free:.0f} GB free)" for free, m in good[:5]) +
                f"\nRe-run with everything stored there (the code stays where it is):\n"
                f"    python3 launch_train.py {' '.join(argv)} --data-root {target}")
    else:
        msg += "\nNo other writable disk with enough space was found; free up space or pass --data-root."
    return msg


# ─────────────────────────────────────────────────────────────────────────────
# Step 2: GPU selection
# ─────────────────────────────────────────────────────────────────────────────
def gpu_snapshot(samples=3, interval=1.0):
    """Returns per-GPU stats; utilisation is the max over a few samples."""
    stats = {}
    for i in range(samples):
        rows = nvidia_smi_query(["index", "uuid", "memory.used", "memory.total", "utilization.gpu"])
        if rows is None:
            raise LaunchError("nvidia-smi query failed.")
        for r in rows:
            idx = int(r["index"])
            util = int(r["utilization.gpu"]) if r["utilization.gpu"].isdigit() else 100
            mem = int(float(r["memory.used"])) if r["memory.used"].replace(".", "").isdigit() else 10 ** 9
            s = stats.setdefault(idx, {"index": idx, "uuid": r["uuid"], "mem_used": 0,
                                       "mem_total": int(float(r["memory.total"])), "util": 0, "procs": 0})
            s["util"] = max(s["util"], util)
            s["mem_used"] = max(s["mem_used"], mem)
        if i < samples - 1:
            time.sleep(interval)
    apps = nvidia_smi_query(["gpu_uuid", "pid", "used_memory"], kind="apps") or []
    by_uuid = {s["uuid"]: s for s in stats.values()}
    for a in apps:
        if a["gpu_uuid"] in by_uuid:
            by_uuid[a["gpu_uuid"]]["procs"] += 1
    return sorted(stats.values(), key=lambda s: s["index"])


def pick_gpus(args):
    allowed = None
    if args.gpus:
        allowed = [int(x) for x in args.gpus.split(",") if x.strip() != ""]
    deadline = time.time() + args.wait_for_gpus * 60
    announced_wait = False
    while True:
        snap = gpu_snapshot()
        if allowed is not None:
            snap = [s for s in snap if s["index"] in allowed]
        free = [s for s in snap
                if s["procs"] == 0 and s["mem_used"] <= args.max_mem_used and s["util"] <= args.max_util]
        free.sort(key=lambda s: (s["mem_used"], s["util"], s["index"]))
        table = "\n".join(
            f"    GPU {s['index']}: {s['mem_used']:>6}/{s['mem_total']} MiB, util {s['util']:>3}%, "
            f"{s['procs']} proc(s){'  <- free' if s in free else ''}" for s in snap)
        if len(free) >= args.num_gpus:
            chosen = sorted(s["index"] for s in free[:args.num_gpus])
            log("GPU status:\n" + table)
            return chosen, table
        if time.time() >= deadline and args.allow_fewer_gpus and free:
            chosen = sorted(s["index"] for s in free)
            log(f"WARNING: only {len(free)} free GPU(s); using {chosen} (--allow-fewer-gpus).\n" + table)
            args.num_gpus = len(chosen)
            return chosen, table
        if time.time() >= deadline:
            raise LaunchError(
                f"Only {len(free)} free GPU(s), need {args.num_gpus}.\n{table}\n"
                f"Use --wait-for-gpus MINUTES to wait, lower --num-gpus, add --allow-fewer-gpus, or relax "
                f"--max-mem-used / --max-util.")
        if not announced_wait:
            log(f"Only {len(free)} free GPU(s); waiting up to {args.wait_for_gpus} min for {args.num_gpus}...\n"
                + table)
            announced_wait = True
        time.sleep(60)


# ─────────────────────────────────────────────────────────────────────────────
# Step 3-5: virtualenv, dependencies, CUDA kernel
# ─────────────────────────────────────────────────────────────────────────────
PROBE = r"""
import json, sys
out = {"python": "%d.%d" % sys.version_info[:2]}
def tryver(name, attr="__version__"):
    try:
        mod = __import__(name)
        out[name] = getattr(mod, attr, "ok")
    except Exception as e:
        out[name] = None
        out[name + "_err"] = str(e)[:300]
for m in ["torch", "torchvision", "mmengine", "mmcv", "numpy", "cv2", "einops", "timm",
          "pycocotools", "scipy", "shapely", "terminaltables", "ninja", "packaging", "six",
          "matplotlib", "tqdm", "PIL", "tensorboard"]:
    tryver(m)
try:
    import torch
    out["cuda_ok"] = bool(torch.cuda.is_available())
    out["torch_cuda"] = torch.version.cuda
except Exception:
    out["cuda_ok"] = False
try:
    import mmcv.ops  # noqa
    from mmcv.ops import nms  # noqa
    import mmcv._ext  # noqa
    out["mmcv_ops"] = True
except Exception as e:
    out["mmcv_ops"] = False
    out["mmcv_ops_err"] = str(e)[:300]
try:
    import selective_scan_cuda_core  # noqa
    out["scan_kernel"] = True
except Exception as e:
    out["scan_kernel"] = False
    out["scan_kernel_err"] = str(e)[:300]
print("PROBE_JSON:" + json.dumps(out))
"""


def probe_env(py, env):
    res = run([py, "-c", PROBE], capture=True, check=False, env=env, cwd="/")
    for line in res.stdout.splitlines():
        if line.startswith("PROBE_JSON:"):
            return json.loads(line[len("PROBE_JSON:"):])
    return {}


def venv_python(venv):
    return os.path.join(venv, "bin", "python")


def setup_venv(args, state):
    cands = []
    if args.venv:
        cands.append(os.path.abspath(os.path.expanduser(args.venv)))
    else:
        # Only virtualenvs inside the repo, so everything stays in this folder.
        cands += [os.path.join(ROOT, ".venv")] + ([os.path.join(REPO, ".venv")] if ROOT == REPO else [])
    for c in cands:
        py = venv_python(c)
        if os.path.exists(py):
            info = probe_env(py, os.environ.copy())
            if info.get("torch") and info.get("cuda_ok") and info.get("mmcv") and info.get("mmengine"):
                log(f"Reusing working virtualenv {c} (torch {info['torch']}, mmcv {info['mmcv']}).")
                state["venv"] = c
                return
            if c == (os.path.abspath(os.path.expanduser(args.venv)) if args.venv else os.path.join(ROOT, ".venv")):
                log(f"Virtualenv {c} exists but is incomplete; will finish installing into it.")
                state["venv"] = c
                return
            log(f"Skipping {c}: torch/mmcv/CUDA not usable there.")

    target = os.path.abspath(os.path.expanduser(args.venv)) if args.venv else os.path.join(ROOT, ".venv")
    pys = python_candidates()
    created = False
    if pys:
        py, v = pys[0]
        log(f"Creating virtualenv at {target} with {py} (Python {v[0]}.{v[1]})")
        res = run([py, "-m", "venv", target], check=False, capture=True)
        created = res.returncode == 0
        if not created:
            log(f"python -m venv failed ({res.stderr.strip()[-200:]}); trying a self-contained Python instead.")
            shutil.rmtree(target, ignore_errors=True)
    if not created:
        created = make_venv_without_sudo(target)
    if not created:
        raise LaunchError(
            "PyTorch 2.1 needs Python 3.8-3.11. None was found, and neither uv nor conda could provide one.\n"
            "Fix one of these and re-run (no sudo needed):\n"
            "  * check internet access to github.com / pypi.org (uv downloads Python 3.10), or\n"
            "  * make 'conda' available (conda create -p <dir> python=3.10), or\n"
            "  * pass --venv /path/to/an/existing/python3.10/venv")
    state["venv"] = target
    run([venv_python(target), "-m", "pip", "install", "-q", "--upgrade", "pip", "setuptools<70", "wheel"])


def find_or_install_uv():
    """uv binary: on PATH, or pip-installed into <root>/.cache/uv-tool (no sudo, no ~)."""
    uv = shutil.which("uv")
    if uv:
        return uv
    tool_dir = os.path.join(ROOT, ".cache", "uv-tool")
    local = os.path.join(tool_dir, "bin", "uv")
    if os.path.exists(local):
        return local
    log(f"Installing uv into {tool_dir} ...")
    res = run([sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check",
               "--target", tool_dir, "uv"], check=False, capture=True)
    if res.returncode == 0 and os.path.exists(local):
        return local
    log("Could not pip-install uv: " + (res.stdout + res.stderr).strip()[-300:])
    return None


def make_venv_without_sudo(target):
    """Python 3.10 venv with no system Python 3.8-3.11 and no sudo. Everything under <root>/.cache."""
    uv = find_or_install_uv()
    if uv:
        log(f"Creating {target} with uv-managed Python 3.10 (downloaded into {os.environ.get('UV_PYTHON_INSTALL_DIR')})")
        env = os.environ.copy()
        env["UV_PYTHON_PREFERENCE"] = "only-managed"  # ignore the too-new system/conda Python
        res = run([uv, "venv", "--seed", "--python", "3.10", target], check=False, capture=True, env=env)
        if res.returncode == 0 and os.path.exists(venv_python(target)):
            return True
        log("uv could not create the venv: " + (res.stdout + res.stderr).strip()[-300:])
        shutil.rmtree(target, ignore_errors=True)
    conda = shutil.which("mamba") or shutil.which("conda") or os.environ.get("CONDA_EXE")
    if conda:
        prefix = os.path.join(ROOT, ".cache", "py310")
        if not os.path.exists(os.path.join(prefix, "bin", "python3.10")):
            log(f"Creating a Python 3.10 with conda at {prefix}")
            res = run([conda, "create", "-y", "-q", "-p", prefix, "--override-channels", "-c", "conda-forge",
                       "python=3.10", "pip"], check=False, capture=True, timeout=1800)
            if res.returncode != 0:
                log("conda could not create Python 3.10: " + (res.stdout + res.stderr).strip()[-300:])
                return False
        res = run([os.path.join(prefix, "bin", "python3.10"), "-m", "venv", target], check=False, capture=True)
        if res.returncode == 0:
            return True
        log("venv from the conda Python failed: " + res.stderr.strip()[-300:])
    return False


def pip(state, *pkgs, extra=(), check=True):
    cmd = [venv_python(state["venv"]), "-m", "pip", "install", "--disable-pip-version-check",
           "--progress-bar", "off"] + list(extra) + list(pkgs)
    log("pip install " + " ".join(list(extra) + list(pkgs)))
    return run(cmd, check=check, env=build_env(state))


def build_env(state):
    env = os.environ.copy()
    env["VIRTUAL_ENV"] = state["venv"]
    env["PATH"] = os.path.join(state["venv"], "bin") + os.pathsep + env.get("PATH", "")
    env.pop("PYTHONHOME", None)
    nvcc = state.get("nvcc")
    if nvcc:
        home = nvcc["home"]
        env["CUDA_HOME"] = home
        env["PATH"] = os.path.join(home, "bin") + os.pathsep + env["PATH"]
        libs = [os.path.join(home, d) for d in ("lib64", "lib", "targets/x86_64-linux/lib") if os.path.isdir(os.path.join(home, d))]
        incs = [os.path.join(home, d) for d in ("include", "targets/x86_64-linux/include") if os.path.isdir(os.path.join(home, d))]
        env["LD_LIBRARY_PATH"] = os.pathsep.join(libs + [env.get("LD_LIBRARY_PATH", "")])
        env["LIBRARY_PATH"] = os.pathsep.join(libs + [env.get("LIBRARY_PATH", "")])
        env["CPATH"] = os.pathsep.join(incs + [env.get("CPATH", "")])
        if nvcc.get("allow_unsupported_gcc"):
            env["NVCC_APPEND_FLAGS"] = (env.get("NVCC_APPEND_FLAGS", "") + " -allow-unsupported-compiler").strip()
    if state.get("cc"):
        env["CC"], env["CXX"] = state["cc"], state["cxx"]
        env["LDSHARED"] = f"{state['cc']} -pthread -shared"
    env["MAX_JOBS"] = str(min(cpu_budget(), 16))
    env["PYTHONPATH"] = REPO + os.pathsep + env.get("PYTHONPATH", "")
    return env


def install_deps(args, state):
    py = venv_python(state["venv"])
    env = build_env(state)
    info = probe_env(py, env)
    cu = state["cu"]

    if not (info.get("torch") and info.get("cuda_ok")):
        pip(state, f"torch=={TORCH_VERSION}", f"torchvision=={TORCHVISION_VERSION}",
            extra=["--index-url", f"https://download.pytorch.org/whl/{cu}"])
        info = probe_env(py, env)
        if not info.get("cuda_ok"):
            raise LaunchError(f"PyTorch installed but CUDA is not usable: {info.get('torch_err', '')}")
    log(f"torch {info['torch']} (CUDA {info.get('torch_cuda')})")

    # (import name, pip requirement). Only what is missing gets installed, so a working
    # existing venv is left alone.
    base = [("einops", "einops"), ("timm", "timm"), ("pycocotools", "pycocotools"), ("scipy", "scipy"),
            ("shapely", "shapely"), ("terminaltables", "terminaltables"), ("six", "six"),
            ("matplotlib", "matplotlib"), ("tqdm", "tqdm"), ("ninja", "ninja"), ("packaging", "packaging"),
            ("PIL", "pillow"), ("mmengine", "mmengine>=0.10.3,<1.0.0"), ("tensorboard", "tensorboard")]
    missing = [spec for mod, spec in base if info.get(mod) is None]
    # torch 2.1 wheels are built against numpy 1.x
    if info["torch"].startswith("2.1") and (info.get("numpy") is None or info["numpy"].startswith("2")):
        missing.append("numpy<2")
    if missing:
        pip(state, *sorted(set(missing)))

    info = probe_env(py, env)
    if not info.get("mmcv") or not info.get("mmcv_ops"):
        torch_mm = ".".join(info["torch"].split("+")[0].split(".")[:2])
        index = f"https://download.openmmlab.com/mmcv/dist/{cu}/torch{torch_mm}/index.html"
        ok = pip(state, f"mmcv=={MMCV_VERSION}", extra=["-f", index, "--only-binary", "mmcv"],
                 check=False).returncode == 0
        info = probe_env(py, env)
        if not (ok and info.get("mmcv_ops")):
            log("No prebuilt mmcv wheel available; building mmcv with CUDA ops from source "
                "(one-time, 10-30 min)...")
            ensure_cuda_toolkit(args, state, info.get("torch_cuda"))
            env2 = build_env(state)
            env2.update({"MMCV_WITH_OPS": "1", "FORCE_CUDA": "1"})
            run([py, "-m", "pip", "install", "--no-build-isolation", f"mmcv=={MMCV_VERSION}"],
                env=env2, check=False)
            info = probe_env(py, env)
        if not info.get("mmcv_ops"):
            log("WARNING: mmcv CUDA ops unavailable; falling back to mmcv-lite. tools/train.py has a "
                "torchvision NMS fallback, but validation will be slower.")
            pip(state, f"mmcv-lite=={MMCV_VERSION}", check=False)
            info = probe_env(py, env)
            if not info.get("mmcv"):
                raise LaunchError("Could not install mmcv: " + info.get("mmcv_err", ""))
    log(f"mmcv {info['mmcv']} (CUDA ops: {'yes' if info.get('mmcv_ops') else 'NO'}), "
        f"mmengine {info.get('mmengine')}")

    # opencv-python (pulled in by mmcv) needs libGL, which headless servers often lack.
    if info.get("cv2") is None:
        log("cv2 failed to import (" + info.get("cv2_err", "")[:120] + "); switching to opencv-python-headless")
        run([py, "-m", "pip", "uninstall", "-y", "opencv-python"], check=False, env=env)
        pip(state, "opencv-python-headless<4.11")
        info = probe_env(py, env)
        if info.get("cv2") is None:
            raise LaunchError("OpenCV still fails to import: " + info.get("cv2_err", ""))
    state["mmcv_ops"] = bool(info.get("mmcv_ops"))


CONDA_CUDA_LABEL = {"12.1": "12.1.1", "11.8": "11.8.0"}
# Enough of the toolkit to build torch CUDA extensions (ATen/cuda headers need cuBLAS/cuSPARSE/cuSOLVER).
CONDA_CUDA_PKGS = ["cuda-nvcc", "cuda-cudart-dev", "cuda-cccl", "cuda-nvrtc-dev", "cuda-nvtx",
                   "libcublas-dev", "libcusparse-dev", "libcusolver-dev", "libcurand-dev"]


def gcc_major():
    if not shutil.which("gcc"):
        return None
    res = run(["gcc", "-dumpversion"], capture=True, check=False)
    v = parse_version(res.stdout + ".0")
    return v[0] if v else None


def ensure_cuda_toolkit(args, state, torch_cuda):
    """Make sure an nvcc matching torch's CUDA version is available. If the machine has none,
    install one (plus a compiler if needed) with conda into <root>/.cache/cuda-<ver>."""
    ver = ".".join(str(torch_cuda or "").split(".")[:2])
    if not ver:
        return False
    major = int(ver.split(".")[0])
    nvcc = state.get("nvcc")
    if not (nvcc and nvcc["version"][0] == major):
        alt = nvcc_candidates_for(major)
        nvcc = alt[0] if alt else None
    prefix = os.path.join(ROOT, ".cache", f"cuda-{ver}")
    if not nvcc and os.path.exists(os.path.join(prefix, "bin", "nvcc")):
        nvcc = {"path": os.path.join(prefix, "bin", "nvcc"), "home": prefix,
                "version": tuple(int(x) for x in ver.split("."))}
        cc = glob.glob(os.path.join(prefix, "bin", "x86_64-conda*-linux-gnu-gcc"))
        if cc:
            state["cc"], state["cxx"] = cc[0], cc[0][:-3] + "g++"
    if not nvcc:
        if args.no_cuda_install:
            log("No matching CUDA toolkit and --no-cuda-install given.")
            return False
        conda = shutil.which("mamba") or shutil.which("conda") or os.environ.get("CONDA_EXE")
        if not conda or ver not in CONDA_CUDA_LABEL:
            log(f"No CUDA {ver} toolkit found and no conda available to install one.")
            return False
        need_cc = not (shutil.which("gcc") and shutil.which("g++"))
        pkgs = list(CONDA_CUDA_PKGS)
        if need_cc:
            pkgs += ["conda-forge::gcc_linux-64=11", "conda-forge::gxx_linux-64=11"]
        log(f"Installing the CUDA {ver} toolkit{' and gcc 11' if need_cc else ''} with conda into {prefix} "
            f"(one-time, ~3 GB, a few minutes)...")
        res = run([conda, "create", "-y", "-q", "-p", prefix, "--override-channels",
                   "-c", f"nvidia/label/cuda-{CONDA_CUDA_LABEL[ver]}", "-c", "conda-forge"] + pkgs,
                  check=False, capture=True, timeout=3600)
        if res.returncode != 0 or not os.path.exists(os.path.join(prefix, "bin", "nvcc")):
            log("conda could not install the CUDA toolkit:\n" +
                "\n".join((res.stdout + res.stderr).strip().splitlines()[-15:]))
            return False
        # torch's extension builder looks for CUDA_HOME/lib64
        if not os.path.exists(os.path.join(prefix, "lib64")):
            os.symlink(os.path.join(prefix, "lib"), os.path.join(prefix, "lib64"))
        nvcc = {"path": os.path.join(prefix, "bin", "nvcc"), "home": prefix,
                "version": tuple(int(x) for x in ver.split("."))}
        if need_cc:
            cc = glob.glob(os.path.join(prefix, "bin", "x86_64-conda*-linux-gnu-gcc"))
            if cc:
                state["cc"], state["cxx"] = cc[0], cc[0][:-3] + "g++"
    # nvcc 12.1 supports gcc <= 12, nvcc 11.8 gcc <= 11
    g = None if state.get("cc") else gcc_major()
    if g and g > (12 if major >= 12 else 11):
        nvcc["allow_unsupported_gcc"] = True
    state["nvcc"] = nvcc
    log(f"Using nvcc {nvcc['version'][0]}.{nvcc['version'][1]} from {nvcc['home']}")
    return True


def build_scan_kernel(args, state):
    py = venv_python(state["venv"])
    env = build_env(state)
    info = probe_env(py, env)
    if info.get("scan_kernel"):
        log("selective_scan CUDA kernel already built.")
        state["scan_kernel"] = True
        return
    torch_cuda_major = int(str(info.get("torch_cuda") or "0").split(".")[0])
    nvcc = state.get("nvcc") if ensure_cuda_toolkit(args, state, info.get("torch_cuda")) else None
    env = build_env(state)
    if nvcc:
        log(f"Compiling selective_scan with {nvcc['path']} (one-time, ~5-15 min)...")
        res = run([py, "-m", "pip", "install", "--no-build-isolation", "-v", "."],
                  cwd=os.path.join(REPO, "selective_scan"), env=env, check=False, capture=True)
        if res.returncode != 0:
            tail = "\n".join((res.stdout + res.stderr).splitlines()[-30:])
            log("selective_scan build failed:\n" + tail)
        info = probe_env(py, env)
    state["scan_kernel"] = bool(info.get("scan_kernel"))
    if not state["scan_kernel"]:
        msg = ("The selective_scan CUDA kernel could not be built, so the Mamba blocks will use the "
               "pure-PyTorch reference scan. Training works but is several times slower. To fix: make "
               f"a CUDA {torch_cuda_major}.x toolkit available (or conda, so the launcher can install one) "
               f"and re-run.")
        if args.require_scan_kernel:
            raise LaunchError(msg + " (Stopping because --require-scan-kernel was given.)")
        log("WARNING: " + msg)


def run_unit_tests(args, state):
    test = os.path.join(REPO, "tests", "test_v1_modules.py")
    if not os.path.exists(test):
        log("tests/test_v1_modules.py not found; skipping.")
        return
    env = build_env(state)
    env["CUDA_VISIBLE_DEVICES"] = ""  # keep the tests off the GPUs other people are using
    res = run([venv_python(state["venv"]), test], env=env, cwd=REPO, check=False, capture=True, timeout=1800)
    tail = "\n".join((res.stdout + res.stderr).strip().splitlines()[-15:])
    if res.returncode != 0:
        raise LaunchError("UAVDet V1 unit tests failed:\n" + tail)
    log("V1 unit tests passed.\n" + tail)


# ─────────────────────────────────────────────────────────────────────────────
# Step 7: dataset
# ─────────────────────────────────────────────────────────────────────────────
def coco_ready(root, splits=None):
    splits = splits or DATASETS["visdrone"]["splits"]
    for img_sub, ann_sub in splits.values():
        ann, img = os.path.join(root, ann_sub), os.path.join(root, img_sub)
        if not (os.path.isfile(ann) and os.path.isdir(img) and os.listdir(img)):
            return False
    return True


def find_visdrone_split(root, split):
    """Return (images_dir, annotations_dir) for a raw VisDrone split under root, if present."""
    for base in (os.path.join(root, VISDRONE_DIRNAMES[split]), os.path.join(root, split)):
        imgs, anns = os.path.join(base, "images"), os.path.join(base, "annotations")
        if os.path.isdir(imgs) and os.path.isdir(anns):
            return imgs, anns
    return None


def download(url, dest, attempts=8):
    """Download with retries; a dropped connection resumes from the bytes already on disk."""
    tmp = dest + ".part"
    log(f"Downloading {url}")
    total = 0
    for attempt in range(1, attempts + 1):
        done = os.path.getsize(tmp) if os.path.exists(tmp) else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={done}-"} if done else {})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if done and r.status != 206:  # server ignored Range: start over
                    done = 0
                length = int(r.headers.get("Content-Length", 0))
                total = done + length if length else total
                last = time.time()
                with open(tmp, "ab" if done else "wb") as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        done += len(chunk)
                        if time.time() - last > 10:
                            pct = f" ({100 * done / total:.0f}%)" if total else ""
                            log(f"  {done / 1e6:.0f} MB{pct}")
                            last = time.time()
            if total and done < total:
                raise OSError(f"connection closed at {done}/{total} bytes")
            os.replace(tmp, dest)
            return
        except (OSError, urllib.error.URLError) as e:
            if attempt == attempts:
                raise LaunchError(f"Download of {url} failed after {attempts} attempts: {e}")
            wait = min(60, 5 * attempt)
            log(f"  download interrupted ({e}); resuming in {wait}s (attempt {attempt + 1}/{attempts})")
            time.sleep(wait)


def prepare_dataset(args, state):
    if args.dataset == "dota1.0":
        return prepare_dota(args, state)
    coco_root = os.path.join(REPO, "data", "coco")
    # Splits this run cannot do without. Evaluation-only runs skip train; test is required
    # when evaluating on it, otherwise it is fetched opportunistically (unless --skip-test-split).
    required = [] if args.eval_split else ["train", "val"]
    for sp in (args.eval_split, args.eval_after_train):
        if sp and sp not in required:
            required.append(sp)
    need = {sp: (COCO_SPLITS[sp], f"annotations/instances_{COCO_SPLITS[sp]}.json") for sp in required}
    if coco_ready(coco_root, need) and not args.rebuild_annotations:
        log(f"Dataset already prepared at {coco_root} ({', '.join(required)})")
        return
    raw_root = os.path.abspath(os.path.expanduser(args.data_dir))
    os.makedirs(raw_root, exist_ok=True)

    wanted = required if args.eval_split else ["train", "val", "test"]
    for split in wanted:
        if find_visdrone_split(raw_root, split):
            continue
        if split == "test" and args.skip_test_split and "test" not in required:
            continue
        zpath = os.path.join(raw_root, os.path.basename(VISDRONE_URLS[split]))
        if not (os.path.exists(zpath) and zipfile.is_zipfile(zpath)):
            download(VISDRONE_URLS[split], zpath)
        log(f"Extracting {os.path.basename(zpath)}")
        with zipfile.ZipFile(zpath) as z:
            z.extractall(raw_root)
        if not find_visdrone_split(raw_root, split):
            raise LaunchError(f"Extracted {zpath} but could not find images/ and annotations/ for {split}.")
        if not args.keep_zips:
            os.remove(zpath)

    os.makedirs(os.path.join(coco_root, "annotations"), exist_ok=True)
    py = venv_python(state["venv"])
    for split in ("train", "val", "test"):
        found = find_visdrone_split(raw_root, split)
        if not found:
            continue
        imgs, anns = found
        link = os.path.join(coco_root, COCO_SPLITS[split])
        if os.path.islink(link) and os.path.realpath(link) != os.path.realpath(imgs):
            os.remove(link)
        if not os.path.exists(link):
            os.symlink(imgs, link)
        out = os.path.join(coco_root, "annotations", f"instances_{COCO_SPLITS[split]}.json")
        if not os.path.exists(out) or args.rebuild_annotations:
            # Uses the venv's Pillow to read image sizes.
            run([py, os.path.abspath(__file__), "_convert", imgs, anns, out], env=build_env(state))
    if not coco_ready(coco_root, need):
        raise LaunchError(f"Dataset preparation finished but {coco_root} is still incomplete "
                          f"(needs {', '.join(required)}).")
    log(f"Dataset ready at {coco_root} (images symlinked from {raw_root})")


def convert_visdrone_to_coco(img_dir, ann_dir, out_json):
    """VisDrone-DET txt -> COCO json. Same rules as setup_uavdet_server.py so results stay
    comparable: classes 1-10 kept, 0 (ignored regions) and 11 (others) dropped."""
    from PIL import Image  # only available inside the venv
    images, annotations, ann_id = [], [], 1
    files = sorted(f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".png")))
    for img_id, fn in enumerate(files, start=1):
        with Image.open(os.path.join(img_dir, fn)) as im:
            w_img, h_img = im.size
        images.append({"id": img_id, "file_name": fn, "width": w_img, "height": h_img})
        txt = os.path.join(ann_dir, os.path.splitext(fn)[0] + ".txt")
        if not os.path.exists(txt):
            continue
        with open(txt, encoding="utf-8") as f:
            for line in f:
                p = line.strip().rstrip(",").split(",")
                if len(p) < 6:
                    continue
                try:
                    x, y, w, h = map(float, p[:4])
                    cat = int(p[5])
                except ValueError:
                    continue
                if 1 <= cat <= 10 and w > 0 and h > 0:
                    annotations.append({"id": ann_id, "image_id": img_id, "category_id": cat,
                                        "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0, "ignore": 0})
                    ann_id += 1
    cats = [{"id": i + 1, "name": n} for i, n in enumerate(VISDRONE_CLASSES)]
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json + ".tmp", "w", encoding="utf-8") as f:
        json.dump({"images": images, "annotations": annotations, "categories": cats}, f)
    os.replace(out_json + ".tmp", out_json)
    print(f"[convert] {out_json}: {len(images)} images, {len(annotations)} boxes", flush=True)


# ── DOTA v1.0 ────────────────────────────────────────────────────────────────
def find_dota_split(raw_root, split):
    """Return (images_dir, original_labels_dir) for a DOTA split, if present."""
    for base in (os.path.join(raw_root, "DOTAv1"), raw_root):
        imgs = os.path.join(base, "images", split)
        for lab in ("labelTxt", f"{split}_original"):
            lbl = os.path.join(base, "labels", lab) if lab != "labelTxt" else os.path.join(base, split, "labelTxt")
            if os.path.isdir(imgs) and os.path.isdir(lbl):
                return imgs, lbl
        # Official layout: <split>/images + <split>/labelTxt
        imgs2, lbl2 = os.path.join(base, split, "images"), os.path.join(base, split, "labelTxt")
        if os.path.isdir(imgs2) and os.path.isdir(lbl2):
            return imgs2, lbl2
    return None


def find_dota_test_images(raw_root):
    for base in (os.path.join(raw_root, "DOTAv1"), raw_root):
        for d in (os.path.join(base, "images", "test"), os.path.join(base, "test", "images")):
            if os.path.isdir(d) and any(f.lower().endswith((".png", ".jpg", ".tif")) for f in os.listdir(d)):
                return d
    return None


def prepare_dota(args, state):
    """Cut DOTA into tiles. Training needs train + val; evaluation only the split it scores.
    test has no public labels: its tiles are all kept and the json lists images only."""
    info = DATASETS["dota1.0"]
    coco_root = os.path.join(REPO, info["coco_root"])
    needed = [] if args.eval_split else ["train", "val"]
    for sp in (args.eval_split, args.eval_after_train):
        if sp and sp not in needed:
            needed.append(sp)
    need = {sp: (sp, f"annotations/instances_{sp}.json") for sp in needed}
    if coco_ready(coco_root, need) and not args.rebuild_annotations:
        log(f"DOTA tiles already prepared at {coco_root} ({', '.join(needed)})")
        return
    raw_root = os.path.abspath(os.path.expanduser(args.data_dir))
    os.makedirs(raw_root, exist_ok=True)
    zpath = os.path.join(raw_root, "DOTAv1.zip")

    def get_zip():
        if not (os.path.exists(zpath) and zipfile.is_zipfile(zpath)):
            download(DOTA_URL, zpath)

    labeled = [sp for sp in ("train", "val") if sp in needed]
    if any(not find_dota_split(raw_root, sp) for sp in labeled):
        get_zip()
        log("Extracting DOTAv1.zip (~2 GB)...")
        with zipfile.ZipFile(zpath) as z:
            members = [m for m in z.namelist() if "/images/test/" not in m]  # test has no labels
            z.extractall(raw_root, members)
    if "test" in needed and not find_dota_test_images(raw_root):
        get_zip()
        log("Extracting the DOTA test images from DOTAv1.zip (937 images, no labels)...")
        with zipfile.ZipFile(zpath) as z:
            z.extractall(raw_root, [m for m in z.namelist() if "/images/test/" in m or "/test/images/" in m])
        if not find_dota_test_images(raw_root):
            raise LaunchError(f"DOTAv1.zip has no test images (looked for images/test under {raw_root}).")
    if os.path.exists(zpath) and not args.keep_zips:
        os.remove(zpath)
    tiles_root = os.path.join(raw_root, f"tiles_{args.dota_tile}_gap{args.dota_gap}")
    os.makedirs(os.path.join(tiles_root, "annotations"), exist_ok=True)
    py = venv_python(state["venv"])
    for split in needed:
        if split == "test":
            found = (find_dota_test_images(raw_root), os.path.join(raw_root, "_no_labels"))
        else:
            found = find_dota_split(raw_root, split)
        if not found or not found[0]:
            raise LaunchError(f"Could not find DOTA {split} images/labels under {raw_root}.")
        out_json = os.path.join(tiles_root, "annotations", f"instances_{split}.json")
        if os.path.exists(out_json) and not args.rebuild_annotations:
            continue
        log(f"Cutting DOTA {split} into {args.dota_tile}px tiles (overlap {args.dota_gap}px)...")
        run([py, os.path.abspath(__file__), "_split_dota", found[0], found[1],
             os.path.join(tiles_root, split), out_json, str(args.dota_tile), str(args.dota_gap),
             "0" if split == "train" else "1"], env=build_env(state))
    if os.path.islink(coco_root):
        if os.path.realpath(coco_root) != os.path.realpath(tiles_root):
            os.remove(coco_root)
    elif os.path.exists(coco_root):
        raise LaunchError(f"{coco_root} exists and is not a symlink; move it away and re-run.")
    if not os.path.islink(coco_root):
        os.makedirs(os.path.dirname(coco_root), exist_ok=True)
        os.symlink(tiles_root, coco_root)
    if not coco_ready(coco_root, need):
        raise LaunchError(f"DOTA preparation finished but {coco_root} is incomplete.")
    log(f"DOTA ready at {coco_root} -> {tiles_root}")


def dota_raw_dirs(args, split):
    """(original images dir, original labels dir or None) for a DOTA split, for full-image scoring."""
    raw_root = os.path.abspath(os.path.expanduser(args.data_dir))
    if split == "test":
        d = find_dota_test_images(raw_root)
        if not d:
            raise LaunchError(f"DOTA test images not found under {raw_root}.")
        return d, None
    found = find_dota_split(raw_root, split)
    if not found:
        raise LaunchError(f"Original DOTA {split} images/labels not found under {raw_root} "
                          f"(needed to score full images). Pass --data-dir.")
    return found


def _tile_one(job):
    img_path, lbl_path, out_dir, tile, gap, keep_empty = job
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    objs = []
    if os.path.exists(lbl_path):
        with open(lbl_path, encoding="utf-8", errors="ignore") as f:
            for line in f:
                p = line.split()
                if len(p) < 9 or p[8] not in DOTA_CLASSES:
                    continue  # header lines (imagesource:, gsd:) and unknown classes
                try:
                    xy = list(map(float, p[:8]))
                except ValueError:
                    continue
                xs, ys = xy[0::2], xy[1::2]
                difficult = len(p) > 9 and p[9].strip() == "1"
                objs.append((min(xs), min(ys), max(xs), max(ys), DOTA_CLASSES.index(p[8]) + 1, difficult))
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        W, H = im.size
        stride = tile - gap

        def starts(n):
            if n <= tile:
                return [0]
            s = list(range(0, n - tile + 1, stride))
            if s[-1] + tile < n:
                s.append(n - tile)
            return s

        stem = os.path.splitext(os.path.basename(img_path))[0]
        results = []
        for y0 in starts(H):
            for x0 in starts(W):
                x1, y1 = min(x0 + tile, W), min(y0 + tile, H)
                anns = []
                for bx0, by0, bx1, by1, cat, diff in objs:
                    area = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
                    ix0, iy0, ix1, iy1 = max(bx0, x0), max(by0, y0), min(bx1, x1), min(by1, y1)
                    iw, ih = ix1 - ix0, iy1 - iy0
                    if iw < 2 or ih < 2 or area <= 0 or iw * ih / area < 0.7:
                        continue
                    anns.append(([ix0 - x0, iy0 - y0, iw, ih], cat, diff))
                if not anns and not keep_empty:
                    continue
                name = f"{stem}__{x0}__{y0}.jpg"
                im.crop((x0, y0, x1, y1)).save(os.path.join(out_dir, name), quality=95)
                results.append((name, x1 - x0, y1 - y0, anns))
    return results


def split_dota(img_dir, lbl_dir, out_dir, out_json, tile, gap, keep_empty):
    import multiprocessing as mp
    tile, gap, keep_empty = int(tile), int(gap), keep_empty == "1"
    os.makedirs(out_dir, exist_ok=True)
    jobs = []
    for fn in sorted(os.listdir(img_dir)):
        if fn.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".bmp")):
            stem = os.path.splitext(fn)[0]
            jobs.append((os.path.join(img_dir, fn), os.path.join(lbl_dir, stem + ".txt"),
                         out_dir, tile, gap, keep_empty))
    images, annotations, ann_id = [], [], 1
    t0 = time.time()
    with mp.Pool(max(1, min(cpu_budget(), 16))) as pool:
        for k, res in enumerate(pool.imap(_tile_one, jobs, chunksize=4), start=1):
            for name, w, h, anns in res:
                img_id = len(images) + 1
                images.append({"id": img_id, "file_name": name, "width": w, "height": h})
                for box, cat, diff in anns:
                    annotations.append({"id": ann_id, "image_id": img_id, "category_id": cat, "bbox": box,
                                        "area": box[2] * box[3], "iscrowd": int(diff), "ignore": int(diff)})
                    ann_id += 1
            if k % 100 == 0:
                print(f"[split] {k}/{len(jobs)} images, {len(images)} tiles, {time.time() - t0:.0f}s", flush=True)
    cats = [{"id": i + 1, "name": n} for i, n in enumerate(DOTA_CLASSES)]
    with open(out_json + ".tmp", "w", encoding="utf-8") as f:
        json.dump({"images": images, "annotations": annotations, "categories": cats}, f)
    os.replace(out_json + ".tmp", out_json)
    print(f"[split] {out_json}: {len(jobs)} images -> {len(images)} tiles, {len(annotations)} boxes", flush=True)


# ── Automatic batch size ─────────────────────────────────────────────────────
def gt_per_image_p99(ann_json):
    """99th-percentile number of boxes per training image (memory of the label assigner grows with it)."""
    try:
        with open(ann_json, encoding="utf-8") as f:
            d = json.load(f)
        counts = collections.Counter(a["image_id"] for a in d["annotations"])
        vals = sorted(counts.values())
        return vals[int(0.99 * (len(vals) - 1))] if vals else 100
    except Exception:  # noqa: BLE001
        return 300


def auto_batch_size(args, state, gpus, ngpu):
    """Largest power-of-two batch per GPU that fits with a safety margin, measured with real
    forward+backward+optimizer steps at the training input size under AMP. Cached per GPU model."""
    ds = DATASETS[args.dataset]
    side = 1024 if args.dataset == "dota1.0" else 640
    max_bs = max(1, args.max_batch or args.effective_batch // ngpu)  # never exceed the effective batch
    ann = os.path.join(REPO, ds["coco_root"], ds["splits"]["train"][1])
    n_gt = int(min(1500, max(50, gt_per_image_p99(ann) * 1.5)))  # Mosaic can pack more objects
    cfg_path = os.path.join(REPO, args.config)
    key = "|".join([state["gpu_names"].get(str(gpus[0]), "GPU"), f"{state.get('vram_gb', 0):.0f}GB",
                    args.dataset, args.config, str(int(os.path.getmtime(cfg_path))), f"gt{n_gt}",
                    f"scan={'cuda' if state.get('scan_kernel') else 'torch'}", f"margin={args.batch_margin}"])
    cache_file = os.path.join(ROOT, ".cache", "batch_probe.json")
    state["batch_key"] = key
    cache = {}
    if os.path.exists(cache_file):
        try:
            with open(cache_file) as f:
                cache = json.load(f)
        except Exception:  # noqa: BLE001
            cache = {}
    if key in cache and not args.reprobe_batch:
        bs = min(cache[key]["batch_size"], max_bs)
        log(f"Auto batch size (cached for this GPU/config): {bs}/GPU. --reprobe-batch to measure again.")
        return bs

    log(f"Measuring the largest batch that fits on GPU {gpus[0]} ({side}px, AMP, {n_gt} boxes/image, "
        f"{int(args.batch_margin * 100)}% memory margin, max {max_bs})... ~1-3 min")
    out = os.path.join(ROOT, ".cache", "tmp", f"probe_{os.getpid()}.json")
    env = build_env(state)
    env.update({"CUDA_VISIBLE_DEVICES": str(gpus[0]), "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    res = run([venv_python(state["venv"]), os.path.abspath(__file__), "_probe_batch", cfg_path, str(side),
               str(max_bs), str(n_gt), str(args.batch_margin), out], env=env, cwd=REPO, check=False,
              capture=True, timeout=1800)
    for line in res.stdout.splitlines():
        if line.startswith("[probe]"):
            log(line)
    try:
        with open(out) as f:
            result = json.load(f)
        os.remove(out)
        bs = int(result["batch_size"])
    except Exception:  # noqa: BLE001
        log("Batch probe failed; using the default batch size.\n" +
            "\n".join((res.stdout + res.stderr).strip().splitlines()[-12:]))
        return None
    if bs < 1:
        log("Even batch 1 did not fit in the probe; using 1.")
        bs = 1
    cache[key] = {"batch_size": bs, "measured": time.strftime("%Y-%m-%d %H:%M"), "trials": result.get("trials")}
    with open(cache_file, "w") as f:
        json.dump(cache, f, indent=1)
    return bs


def remember_oom_batch(args, state, bs):
    """After a real OOM, lower the cached value so the next run starts from what worked."""
    cache_file = os.path.join(ROOT, ".cache", "batch_probe.json")
    try:
        with open(cache_file) as f:
            cache = json.load(f)
        v = cache.get(state.get("batch_key"), {})
        if v.get("batch_size", 0) > bs:
            v["batch_size"] = bs
        with open(cache_file, "w") as f:
            json.dump(cache, f, indent=1)
    except Exception:  # noqa: BLE001
        pass


def probe_batch(cfg_path, side, max_bs, n_gt, margin, out_json):
    """Runs inside the venv on one GPU (subcommand _probe_batch)."""
    import copy
    import torch
    from mmengine.config import Config
    from mmengine.structures import InstanceData
    from mmdet.registry import MODELS
    from mmdet.structures import DetDataSample
    from mmdet.utils import register_all_modules

    side, max_bs, n_gt, margin = int(side), int(max_bs), int(n_gt), float(margin)
    register_all_modules(init_default_scope=True)
    cfg = Config.fromfile(cfg_path)
    mcfg = copy.deepcopy(cfg.model.to_dict() if hasattr(cfg.model, "to_dict") else dict(cfg.model))

    def no_syncbn(o):
        if isinstance(o, dict):
            for k, v in list(o.items()):
                if k == "type" and v == "SyncBN":
                    o[k] = "BN"
                else:
                    no_syncbn(v)
        elif isinstance(o, (list, tuple)):
            for v in o:
                no_syncbn(v)
    no_syncbn(mcfg)
    num_classes = mcfg.get("bbox_head", {}).get("num_classes", 10)
    torch.backends.cudnn.benchmark = True
    model = MODELS.build(mcfg).cuda().train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    scaler = torch.cuda.amp.GradScaler()
    free0, total = torch.cuda.mem_get_info()
    budget = free0 * (1 - margin)
    print(f"[probe] GPU free {free0 / 2**30:.1f} / {total / 2**30:.1f} GiB, budget {budget / 2**30:.1f} GiB",
          flush=True)

    def samples(bs):
        out = []
        for _ in range(bs):
            s = DetDataSample(metainfo=dict(img_shape=(side, side), pad_shape=(side, side),
                                            ori_shape=(side, side), batch_input_shape=(side, side),
                                            scale_factor=(1.0, 1.0)))
            xy = torch.rand(n_gt, 2, device="cuda") * (side - 64)
            wh = torch.rand(n_gt, 2, device="cuda") * 56 + 4
            gi = InstanceData()
            gi.bboxes = torch.cat([xy, xy + wh], 1)
            gi.labels = torch.randint(0, num_classes, (n_gt,), device="cuda")
            s.gt_instances = gi
            s.ignored_instances = InstanceData(bboxes=torch.zeros(0, 4, device="cuda"),
                                               labels=torch.zeros(0, dtype=torch.long, device="cuda"))
            out.append(s)
        return out

    def trial(bs):
        imgs = torch.randn(bs, 3, side, side, device="cuda")
        data = samples(bs)
        torch.cuda.reset_peak_memory_stats()
        for _ in range(2):  # 2nd step includes optimizer state
            with torch.autocast("cuda", dtype=torch.float16):
                losses = model(imgs, data, mode="loss")
            loss = 0
            for k, v in losses.items():
                if "loss" in k:
                    loss = loss + (sum(x.sum() for x in v) if isinstance(v, (list, tuple)) else v.sum())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        torch.cuda.synchronize()
        return torch.cuda.max_memory_reserved()

    trials, best, bs = [], 0, 1
    while bs <= max_bs:
        try:
            peak = trial(bs)
            ok = peak <= budget
            trials.append([bs, round(peak / 2**30, 2), ok])
            print(f"[probe] batch {bs:>3}: peak {peak / 2**30:6.1f} GiB {'ok' if ok else 'over budget'}", flush=True)
            if not ok:
                break
            best = bs
        except torch.cuda.OutOfMemoryError:
            trials.append([bs, None, False])
            print(f"[probe] batch {bs:>3}: out of memory", flush=True)
            break
        finally:
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
        bs *= 2
    print(f"[probe] chosen batch {best}/GPU", flush=True)
    with open(out_json, "w") as f:
        json.dump({"batch_size": best, "trials": trials}, f)


# ─────────────────────────────────────────────────────────────────────────────
# Step 8: training + supervision
# ─────────────────────────────────────────────────────────────────────────────
RE_TRAIN = re.compile(r"Epoch\(train\)\s*\[(\d+)\]\s*\[\s*(\d+)/(\d+)\]")
RE_ETA = re.compile(r"eta:\s*((?:\d+ days?, )?\d+:\d{2}:\d{2})")
RE_VAL_MAP = re.compile(r"Epoch\(val\)\s*\[(\d+)\].*?coco/bbox_mAP:\s*([0-9.]+)")
RE_VAL_MAP50 = re.compile(r"coco/bbox_mAP_50:\s*([0-9.]+)")
RE_VAL_MAPS = re.compile(r"coco/bbox_mAP_s:\s*([0-9.]+)")
RE_LOSS = re.compile(r"\bloss:\s*([0-9.]+)")
OOM_MARKERS = ("CUDA out of memory", "OutOfMemoryError", "[UAVDET_OOM_DETECTED]", "[UAVDET_OOM_RETRY]")
WORKER_MARKERS = ("DataLoader worker (pid", "Bus error", "unable to write to file </torch_",
                  "Too many open files", "No space left on device", "ConnectionResetError")


def read_max_epochs(state, config, cfg_options):
    code = ("import sys;from mmengine.config import Config;c=Config.fromfile(sys.argv[1]);"
            "o=[a for a in sys.argv[2:]];"
            "from mmengine.config import DictAction;import argparse;"
            "p=argparse.ArgumentParser();p.add_argument('--o',nargs='+',action=DictAction);"
            "c.merge_from_dict(p.parse_args(['--o']+o).o if o else {});"
            "print('MAXEP', c.train_cfg.get('max_epochs', 0)); print('WD', c.get('work_dir',''))")
    res = run([venv_python(state["venv"]), "-c", code, config] + cfg_options, capture=True, check=False,
              env=build_env(state), cwd=REPO)
    ep, wd = 0, ""
    for line in res.stdout.splitlines():
        if line.startswith("MAXEP"):
            ep = int(line.split()[1])
        elif line.startswith("WD"):
            wd = line[3:].strip()
    return ep, wd


RE_SANITY = re.compile(r"\[Validation Output @ Iter (\d+) \(Epoch (\d+)\)\]")
RE_SANITY_DET = re.compile(r"Detections\s*:\s*GT Objects=(\d+).*?Preds\(>=[0-9.]+\)=(\d+)")
RE_SANITY_PR = re.compile(r"Precision=([0-9.]+)%, Recall=([0-9.]+)%")
RE_SANITY_CONF = re.compile(r"Confidence\s*:\s*max=([0-9.]+)")
RE_SANITY_SAVED = re.compile(r"Saved PNGs\s*:\s*(\S+)/\*_iter(\d+)_")


class Monitor:
    """Parses training output and sends one notification per finished epoch."""

    def __init__(self, args, notifier, max_epochs, label="UAVDet"):
        self.args, self.n, self.max_epochs, self.label = args, notifier, max_epochs, label
        self.epoch = 0
        self.iter = 0
        self.iters_per_epoch = 0
        self.eta = None
        self.loss = None
        self.best = None    # (mAP, epoch, mAP50, mAP_s)
        self.latest = None  # same shape, most recent validation
        self.last_sent = 0
        self.epoch_started = time.time()
        self.last_output = time.time()
        self.stall_alerted = False
        self.tail = collections.deque(maxlen=60)
        self.oom = False
        self.worker_crash = False
        self.gpus = ""
        self.sanity = {}
        self.lock = threading.Lock()

    def feed(self, line):
        with self.lock:
            self.last_output = time.time()
            if self.stall_alerted:
                self.stall_alerted = False
                self.n.send(f"{self.label}: output resumed", f"Epoch {self.epoch}. Output resumed after a stall.",
                            priority="low", tags=("arrows_counterclockwise",))
        self.tail.append(line.rstrip())
        if any(m in line for m in OOM_MARKERS):
            self.oom = True
        if any(m in line for m in WORKER_MARKERS):
            self.worker_crash = True
        m = RE_TRAIN.search(line)
        if m:
            ep = int(m.group(1))
            if self.last_sent == 0 and self.epoch == 0:
                self.last_sent = ep - 1  # after a resume, start counting from here
            elif ep > self.epoch and self.epoch > self.last_sent:
                self._send_epoch(self.epoch)  # previous epoch had no validation
            if ep != self.epoch:
                self.epoch_started = time.time() if self.epoch else self.epoch_started
            self.epoch, self.iter, self.iters_per_epoch = ep, int(m.group(2)), int(m.group(3))
            e = RE_ETA.search(line)
            if e:
                self.eta = e.group(1)
            lm = RE_LOSS.search(line)
            if lm:
                self.loss = float(lm.group(1))
        self._sanity(line)
        m = RE_VAL_MAP.search(line)
        if m:
            ep, mAP = int(m.group(1)), float(m.group(2))
            m50 = RE_VAL_MAP50.search(line)
            ms = RE_VAL_MAPS.search(line)
            self.latest = (mAP, ep, float(m50.group(1)) if m50 else None, float(ms.group(1)) if ms else None)
            if self.best is None or mAP > self.best[0]:
                self.best = self.latest
            if ep > self.last_sent:
                self._send_epoch(ep)

    def _sanity(self, line):
        """Early sanity-check images from PeriodicBatchVisualizationHook -> phone."""
        m = RE_SANITY.search(line)
        if m:
            self.sanity = {"iter": int(m.group(1)), "epoch": int(m.group(2))}
            return
        if not self.sanity:
            return
        for rx, keys in ((RE_SANITY_DET, ("gt", "preds")), (RE_SANITY_PR, ("prec", "rec")),
                         (RE_SANITY_CONF, ("conf",))):
            mm = rx.search(line)
            if mm:
                self.sanity.update(zip(keys, mm.groups()))
        mm = RE_SANITY_SAVED.search(line)
        if mm:
            d = mm.group(1)
            d = os.path.normpath(d if os.path.isabs(d) else os.path.join(REPO, d))
            it = int(mm.group(2))
            sv = self.sanity
            msg = (f"Iter {it} (epoch {sv.get('epoch', '?')}): {sv.get('preds', '?')} confident boxes vs "
                   f"{sv.get('gt', '?')} ground-truth objects on 4 fixed val images. "
                   f"Precision {sv.get('prec', '?')}%, recall {sv.get('rec', '?')}%, max score "
                   f"{sv.get('conf', '?')}. Panels: GT | LoG prior | predictions | errors | Mamba route. "
                   f"Full PNGs: {d}")
            self.n.send_file(f"{self.label} sanity check, iter {it}", msg,
                             os.path.join(d, f"preview_iter{it}.jpg"), priority="low", tags=("framed_picture",))
            self.sanity = {}

    @staticmethod
    def fmt(r):
        mAP, ep, m50, ms = r
        s = f"mAP {mAP * 100:.1f}"
        if m50 is not None:
            s += f" | mAP50 {m50 * 100:.1f}"
        if ms is not None:
            s += f" | mAP_small {ms * 100:.1f}"
        return s + f" (epoch {ep})"

    def best_str(self):
        return ("best " + self.fmt(self.best)) if self.best else "no validation yet"

    def _eta_text(self):
        if not self.eta:
            return "unknown"
        m = re.match(r"(?:(\d+) days?, )?(\d+):(\d{2}):(\d{2})", self.eta)
        if not m:
            return self.eta
        secs = int(m.group(1) or 0) * 86400 + int(m.group(2)) * 3600 + int(m.group(3)) * 60 + int(m.group(4))
        done = _dt.datetime.now() + _dt.timedelta(seconds=secs)
        return f"{human_duration(secs)} (around {done.strftime('%a %H:%M')} server time)"

    def _send_epoch(self, ep):
        self.last_sent = ep
        took = time.time() - self.epoch_started
        total = self.max_epochs or "?"
        pct = f" ({100 * ep / self.max_epochs:.0f}%)" if self.max_epochs else ""
        lines = [f"Status: training, epoch {ep}/{total} done{pct}, epoch took {human_duration(took)}"]
        if self.loss is not None:
            lines.append(f"Train loss: {self.loss:.4f}")
        if self.latest and self.latest[1] == ep:
            lines.append("Val now: " + self.fmt(self.latest))
        elif self.latest:
            lines.append("Last val: " + self.fmt(self.latest))
        else:
            lines.append("Val: not run yet")
        if self.best:
            lines.append("Best: " + self.fmt(self.best))
        lines.append(f"ETA: {self._eta_text()}")
        if self.gpus:
            lines.append(f"GPUs: {self.gpus}")
        score = f" | mAP {self.latest[0] * 100:.1f}" if self.latest else ""
        self.n.send(f"{self.label} epoch {ep}/{total}{score}", "\n".join(lines),
                    priority=self.args.epoch_priority, tags=("bar_chart",))

    def watchdog(self, proc, stop_event):
        limit = self.args.stall_minutes * 60
        while not stop_event.wait(30):
            if proc.poll() is not None:
                return
            with self.lock:
                idle = time.time() - self.last_output
                if idle > limit and not self.stall_alerted:
                    self.stall_alerted = True
                    self.n.send(f"{self.label} looks stuck",
                                f"No training output for {int(idle // 60)} min (epoch {self.epoch}, "
                                f"iter {self.iter}/{self.iters_per_epoch}). Possible NCCL hang or a full disk. "
                                f"Process still alive; check the log.",
                                priority="high", tags=("warning",))


def launch_training(args, state, notifier):
    cfg_path = os.path.join(REPO, args.config)
    ds = DATASETS[args.dataset]
    bs = args.batch_size  # manual override; otherwise measured (or default) after the GPUs are picked
    cpus = cpu_budget()

    attempt, max_attempts = 0, args.max_retries + 1
    resume = args.resume
    mon = None  # one monitor across retries so milestones / best-mAP state carry over
    t0 = time.time()
    gpu_table = state.get("gpu_table", "")

    while attempt < max_attempts:
        attempt += 1
        # Re-check the GPUs right before launching: setup can take a long time on a shared box.
        if attempt == 1 or args.repick_on_retry:
            gpus, gpu_table = pick_gpus(args)
            state["gpus"] = gpus
        gpus = state["gpus"]
        ngpu = len(gpus)
        if attempt == 1:
            if bs is None and args.auto_batch and not args.dry_run:
                bs = auto_batch_size(args, state, gpus, ngpu)
            if bs is None:
                # Defaults were tuned on 48 GB cards; use the extra memory of 80 GB+ GPUs (A100/H100/H200).
                vram = state.get("vram_gb", 48)
                bs = ds["batch_size"] * (4 if vram >= 160 else 2 if vram >= 80 else 1)
            accum = max(1, -(-args.effective_batch // (bs * ngpu)))
            workers = args.workers if args.workers is not None else max(2, min(10, cpus // ngpu - 1))
            shm = state.get("shm_bytes", 0)
            if args.workers is None and 0 < shm < 2 * 1024 ** 3:
                # Each worker keeps ~prefetch_factor batches of uint8 images in /dev/shm.
                side = 1024 if args.dataset == "dota1.0" else 640
                per_worker = 2 * bs * side * side * 3 * 1.5
                workers = max(0, min(workers, int(shm * 0.5 // (per_worker * ngpu))))
                log(f"/dev/shm is {shm / 1024 ** 2:.0f} MB -> {workers} DataLoader worker(s) per GPU.")
        cfg_opts = [
            f"train_dataloader.batch_size={bs}",
            f"val_dataloader.batch_size={bs}",
            f"test_dataloader.batch_size={bs}",
            f"optim_wrapper.accumulative_counts={accum}",
            f"train_dataloader.num_workers={workers}",
            f"train_dataloader.persistent_workers={'True' if workers > 0 else 'False'}",
            f"val_dataloader.num_workers={min(workers, 4)}",
            f"val_dataloader.persistent_workers={'True' if workers > 0 else 'False'}",
        ]
        if workers == 0:
            cfg_opts.append("train_dataloader.prefetch_factor=None")
        else:
            cfg_opts.append("train_dataloader.prefetch_factor=2")
        if args.epochs:
            cfg_opts.append(f"train_cfg.max_epochs={args.epochs}")
        if args.val_interval:
            cfg_opts.append(f"train_cfg.val_interval={args.val_interval}")
        cfg_opts += args.cfg_options or []

        max_epochs, work_dir = read_max_epochs(state, cfg_path, cfg_opts)
        if args.work_dir:
            work_dir = args.work_dir

        env = build_env(state)
        env["NCCL_SHM_DISABLE"] = env.get("NCCL_SHM_DISABLE", "1" if state.get("shm_bytes", 1 << 40) < (1 << 30) else "0")
        env.update({
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",  # make CUDA ids match nvidia-smi ids
            "CUDA_VISIBLE_DEVICES": ",".join(map(str, gpus)),
            "OMP_NUM_THREADS": str(max(1, min(4, cpus // ngpu // 2))),
            "MKL_NUM_THREADS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",  # turn NCCL hangs into errors
            "NCCL_ASYNC_ERROR_HANDLING": "1",
            "UAVDET_SKIP_BS_PROBE": "1",  # batch size is set explicitly below
            "PYTHONUNBUFFERED": "1",
        })
        torchrun = os.path.join(state["venv"], "bin", "torchrun")
        if ngpu > 1:
            # --standalone picks a free rendezvous port, so several jobs can share the server.
            cmd = [torchrun, "--standalone", f"--nproc_per_node={ngpu}",
                   "tools/train.py", cfg_path, "--launcher", "pytorch"]
        else:
            cmd = [venv_python(state["venv"]), "tools/train.py", cfg_path]
        if args.work_dir:
            cmd += ["--work-dir", args.work_dir]
        if resume:
            cmd.append("--resume")
        cmd += ["--cfg-options"] + cfg_opts

        summary = (f"{DATASETS[args.dataset]['label']}, {args.config}. GPUs {','.join(map(str, gpus))} ({state['gpu_names'].get(str(gpus[0]), 'GPU')}), "
                   f"batch {bs}/GPU x {ngpu} x accum {accum} = {bs * ngpu * accum}, "
                   f"{workers} workers/GPU, {max_epochs or '?'} epochs, "
                   f"Mamba kernel {'CUDA' if state.get('scan_kernel') else 'PyTorch fallback (slower)'}"
                   f"{'' if state.get('mmcv_ops', True) else ', mmcv-lite'}"
                   f"{', resuming' if resume else ''}. Work dir: {work_dir}")
        log("Launching:\n  " + " ".join(cmd) + "\n  " + summary)
        if attempt == 1:
            notifier.send(f"{LABEL} training started", summary, priority="default", tags=("rocket",))

        if args.dry_run:
            log("--dry-run: not starting training.")
            return 0

        if mon is None:
            mon = Monitor(args, notifier, max_epochs, label=LABEL)
        mon.max_epochs = max_epochs
        mon.gpus = ",".join(map(str, gpus))
        mon.tail.clear()
        mon.oom = mon.worker_crash = mon.stall_alerted = False
        mon.last_output = time.time()
        proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1, errors="replace", start_new_session=True)
        state["proc"] = proc
        stop = threading.Event()
        threading.Thread(target=mon.watchdog, args=(proc, stop), daemon=True).start()
        for line in proc.stdout:
            sys.stdout.write(line)
            mon.feed(line)
        rc = proc.wait()
        stop.set()
        state["proc"] = None

        if rc == 0:
            notifier.send(f"{LABEL} training finished",
                          f"Done in {human_duration(time.time() - t0)}. {mon.best_str()}. "
                          f"Checkpoints: {work_dir}", priority="default", tags=("white_check_mark",))
            log(f"Training finished. {mon.best_str()}")
            return 0

        if state.get("stopping"):
            return rc

        last_err = next((l for l in reversed(mon.tail) if re.search(r"Error|error:|Exception", l)),
                        mon.tail[-1] if mon.tail else "no output")
        if attempt < max_attempts and (mon.oom or rc == 88) and bs > 1:
            bs = max(1, bs // 2)
            remember_oom_batch(args, state, bs)
            accum = max(1, -(-args.effective_batch // (bs * ngpu)))
            reason = f"out of GPU memory; retrying with batch {bs}/GPU x accum {accum} (same effective batch)"
        elif attempt < max_attempts and mon.worker_crash and workers > 0:
            workers = workers // 2
            reason = f"DataLoader worker crash; retrying with {workers} workers/GPU"
        elif attempt < max_attempts and mon.epoch >= 1 and args.retry_on_crash:
            reason = "crashed; resuming from the last checkpoint"
        else:
            notifier.send(f"{LABEL} training FAILED",
                          f"Exit code {rc} at epoch {mon.epoch} after {human_duration(time.time() - t0)}. "
                          f"{mon.best_str()}.\nLast error: {last_err[-400:]}",
                          priority="high", tags=("x",))
            log(f"Training failed with exit code {rc}. Last error: {last_err}")
            return rc
        resume = True
        log(f"Training {reason}.")
        notifier.send(f"{LABEL} auto-retry", f"Epoch {mon.epoch}: {reason}. Last error: {last_err[-200:]}",
                      priority="low", tags=("repeat",))
        time.sleep(10)
    return 1


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation only: --eval-split val|test (and --eval-after-train)
# ─────────────────────────────────────────────────────────────────────────────
SPLIT_NAMES = {
    "visdrone": {"test": "VisDrone2019-DET test-dev (1,610 images)", "val": "VisDrone2019-DET val (548 images)"},
    "dota1.0": {"test": "DOTA v1.0 test (937 images, Task 2 submission)", "val": "DOTA v1.0 val (458 images)"},
}


def split_name(args, split):
    return SPLIT_NAMES[args.dataset][split]


def eval_output_flags(args):
    """Pass-through flags shared by both eval scripts."""
    flags = []
    if args.zip_results:
        flags.append("--zip-results")  # draw boxes on every image of the split + zip (test does this anyway)
    if args.reuse_predictions:
        flags.append("--from-pkl")  # reuse predictions_<split>.pkl from an earlier run; infers if it is missing
    return flags


def resolve_work_dir(args, state):
    wd = args.work_dir or read_max_epochs(state, os.path.join(REPO, args.config), [])[1]
    if not wd:
        wd = os.path.join("work_dirs", os.path.splitext(os.path.basename(args.config))[0])
    return wd if os.path.isabs(wd) else os.path.join(REPO, wd)


def find_eval_checkpoint(args, state, work_dir):
    """--checkpoint if given, else the latest checkpoint the training wrote: mmengine's
    `last_checkpoint` pointer in the work dir, else the newest *.pth there."""
    if args.checkpoint:
        ck = os.path.abspath(os.path.expanduser(args.checkpoint))
        if not os.path.isfile(ck):
            raise LaunchError(f"--checkpoint {args.checkpoint} does not exist.")
        return ck
    ptr = os.path.join(work_dir, "last_checkpoint")
    if os.path.isfile(ptr):
        with open(ptr) as f:
            path = f.read().strip()
        for cand in (path, os.path.join(work_dir, os.path.basename(path))):
            if cand and os.path.isfile(cand):
                return os.path.abspath(cand)
    pths = glob.glob(os.path.join(work_dir, "*.pth"))
    if pths:
        return max(pths, key=os.path.getmtime)
    raise LaunchError(f"No checkpoint found in {work_dir}. Pass --checkpoint PATH or --work-dir DIR.")


class ProgressSender:
    """Background ntfy sender for evaluation progress, so inference never waits on HTTP.
    Images are queued and all sent; progress messages are coalesced: if a new one arrives
    before --progress-min-interval has passed, it replaces the unsent one (ntfy.sh rate-limits)."""

    def __init__(self, notifier, min_interval, priority):
        self.n, self.min, self.priority = notifier, min_interval, priority
        self.latest, self.files = None, collections.deque()
        self.cv = threading.Condition()
        self.closing, self.last, self.last_kind = False, 0.0, "text"
        self.sent = self.dropped = 0
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def progress(self, title, body):
        with self.cv:
            if self.latest:
                self.dropped += 1
            self.latest = (title, body)
            self.cv.notify()

    def image(self, title, msg, path):
        with self.cv:
            self.files.append((title, msg, path))
            self.cv.notify()

    def _run(self):
        while True:
            with self.cv:
                while not self.closing and not self.latest and not self.files:
                    self.cv.wait()
                if self.closing and not self.files:
                    return
                wait = self.min - (time.time() - self.last)
                if wait > 0:
                    self.cv.wait(wait)
                    continue
                # alternate when both are waiting, so neither images nor progress starve
                if self.files and (not self.latest or self.closing or self.last_kind == "text"):
                    kind, item = "file", self.files.popleft()
                else:
                    kind, item, self.latest = "text", self.latest, None
                self.last_kind = kind
            if kind == "file":
                self.n.send_file(item[0], item[1], item[2], priority=self.priority, tags=("framed_picture",))
            else:
                self.n.send(item[0], item[1], priority=self.priority, tags=("hourglass_flowing_sand",))
            self.last = time.time()
            self.sent += 1

    def close(self, timeout=600):
        """Drop the unsent progress text (the final result supersedes it), finish queued images."""
        with self.cv:
            if self.latest:
                self.dropped += 1
            self.latest, self.closing = None, True
            self.cv.notify()
        self.th.join(timeout)


RE_EVAL_PROGRESS = re.compile(r"\[EvalProgress\] (\{.*\})")
RE_EVAL_PREVIEW = re.compile(r"\[EvalPreview\] (\{.*\})")


def _progress_text(d):
    eta = f"{human_duration(d['eta_s'])}" if d.get("eta_s") is not None else "?"
    u = d.get("unit", "images")
    if d.get("ap50") is None:  # unlabeled split (DOTA test)
        return (f"No public labels for this split: no running accuracy.\n"
                f"Detections/{u[:-1]} (last {d['window']}): {d['dets_per_img']} | {d['img_per_s']} {u}/s | ETA {eta}")
    return (f"Running AP50 {d['ap50']} | AP75 {d['ap75']} (all {d['done']} {u} so far, approx.)\n"
            f"Last {d['window']} {u} @score thr: P {d['precision']} R {d['recall']} F1 {d['f1']} | "
            f"small-object recall {d['small_recall']}\n"
            f"GT/{u[:-1]} {d['gt_per_img']} | dets/{u[:-1]} {d['dets_per_img']} | {d['img_per_s']} {u}/s | ETA {eta}")


def _stream_eval(cmd, args, state, notifier, split, summary):
    """Run an evaluator, echo its output, turn its [EvalProgress] / [EvalPreview] lines into ntfy
    (via ProgressSender), watch for stalls. Returns (rc, t0, mon, live); live is still open."""
    log("Evaluating:\n  " + " ".join(cmd) + "\n  " + summary)
    notifier.send(f"{LABEL} {split} evaluation started", summary, priority="low", tags=("mag",))
    env = build_env(state)
    env.update({"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(state["gpus"][0]),
                "UAVDET_SKIP_BS_PROBE": "1", "PYTHONUNBUFFERED": "1"})
    t0 = time.time()
    mon = Monitor(args, notifier, 0, label=f"{LABEL} {split} eval")
    live = ProgressSender(notifier, args.progress_min_interval, args.progress_priority)
    pct = lambda d: f"{d['done']}/{d['total']} {d.get('unit', '')} ({100 * d['done'] / max(d['total'], 1):.0f}%)".replace("  ", " ")
    proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1, errors="replace", start_new_session=True)
    state["proc"] = proc
    stop = threading.Event()
    threading.Thread(target=mon.watchdog, args=(proc, stop), daemon=True).start()
    for line in proc.stdout:
        sys.stdout.write(line)
        mon.tail.append(line.rstrip())
        with mon.lock:
            mon.last_output = time.time()
        m = RE_EVAL_PROGRESS.search(line)
        if m:
            try:
                d = json.loads(m.group(1))
                acc = f" | AP50~{d['ap50']}" if d.get("ap50") is not None else f" | {d['dets_per_img']} dets/{d.get('unit', 'images')[:-1]}"
                live.progress(f"{LABEL} {split} {pct(d)}{acc}", _progress_text(d))
            except (ValueError, KeyError):
                pass
            continue
        m = RE_EVAL_PREVIEW.search(line)
        if m:
            try:
                d = json.loads(m.group(1))
                if d.get("has_gt", True):
                    msg = (f"{d['file']}: green = correct, red = false positive, orange = missed. "
                           f"Running AP50 {d['ap50']}, last {d['window']} P {d['precision']} R {d['recall']}")
                else:
                    msg = f"{d['file']}: detections (no public labels for this split)"
                live.image(f"{LABEL} {split} {d.get('unit', 'images')[:-1]} {pct(d)}", msg, d["path"])
            except (ValueError, KeyError):
                pass
    rc = proc.wait()
    stop.set()
    state["proc"] = None
    return rc, t0, mon, live


def _eval_failed(notifier, live, mon, rc, t0, summary, split):
    last_err = next((l for l in reversed(mon.tail) if re.search(r"Error|error:|Exception", l)),
                    mon.tail[-1] if mon.tail else "no output")
    live.close(timeout=30)
    notifier.send(f"{LABEL} {split} evaluation FAILED",
                  f"Exit code {rc} after {human_duration(time.time() - t0)}. {summary}\n"
                  f"Last error: {last_err[-400:]}", priority="high", tags=("x",))
    log(f"Evaluation failed (exit {rc}). Last error: {last_err}")
    return rc or 1


def eval_workers(args, state, img_px, bs):
    """DataLoader workers for evaluation: each keeps ~2 batches of uint8 images in /dev/shm."""
    if args.workers is not None:
        return args.workers
    shm = state.get("shm_bytes", 0)
    per_worker = 2 * bs * img_px * img_px * 3 * 2  # 2 prefetched batches, x2 margin
    w = 4 if not shm else max(0, min(4, int(shm * 0.5 // per_worker)))
    if w < 4:
        log(f"/dev/shm is {shm / 1024 ** 2:.0f} MB -> {w} DataLoader worker(s) for evaluation"
            f"{' (images load in the main process)' if w == 0 else ''}.")
    return w


def _ckpt_label(ckpt):
    return os.path.relpath(ckpt, REPO) if ckpt.startswith(REPO + os.sep) else ckpt


def run_evaluation(args, state, notifier, split):
    if args.dataset == "dota1.0":
        return run_evaluation_dota(args, state, notifier, split)
    return run_evaluation_visdrone(args, state, notifier, split)


def run_evaluation_visdrone(args, state, notifier, split):
    """Evaluate one checkpoint on one VisDrone split with tools/deep_eval_visdrone.py, which scores
    every metric at maxDets=500 (the VisDrone / UAVDet Table 3 protocol), then push the numbers."""
    work_dir = resolve_work_dir(args, state)
    ckpt = find_eval_checkpoint(args, state, work_dir)
    gpu = state["gpus"][0]
    mode = "multi-scale + flip TTA" if args.tta else "single-scale"
    density = "density map multiplied into the score" if args.density_score_at_test else "plain class score"
    bs = args.batch_size or 8
    cmd = [venv_python(state["venv"]), "tools/deep_eval_visdrone.py",
           "--config", os.path.join(REPO, args.config), "--work-dir", work_dir, "--checkpoint", ckpt,
           "--split", split, "--batch-size", str(bs), "--data-dir", args.data_dir]
    if not args.density_score_at_test:
        cmd.append("--no-density-mul")
    if args.tta:
        cmd += ["--tta", "--tta-max-dets", str(args.tta_max_dets)]
    cmd += ["--progress-every", str(args.progress_every), "--images-every", str(args.images_every),
            "--gallery", str(args.gallery), "--workers", str(eval_workers(args, state, 640, bs))]
    cmd += eval_output_flags(args)
    suffix = ("" if args.density_score_at_test else "_nodensmul") + ("_tta" if args.tta else "")
    out_dir = os.path.join(work_dir, "deep_evaluation", split)

    summary = (f"{split_name(args, split)}, {mode}, {density}. Checkpoint {_ckpt_label(ckpt)}, "
               f"GPU {gpu} ({state.get('gpu_names', {}).get(str(gpu), 'GPU')}). Results: {out_dir}")
    rc, t0, mon, live = _stream_eval(cmd, args, state, notifier, split, summary)
    if state.get("stopping"):
        live.close(timeout=5)
        return rc
    report = os.path.join(out_dir, f"deep_analysis_{split}{suffix}.json")
    if rc != 0 or not os.path.isfile(report):
        return _eval_failed(notifier, live, mon, rc, t0, summary, split)

    with open(report) as f:
        rep_json = json.load(f)
    g = rep_json["global_metrics"]
    paper = {"AP": g["AP"], "AP50": g["AP50"], "AP75": g["AP75"], "APs": g["AP_s"], "APm": g["AP_m"],
             "APl": g["AP_l"], "AR500": g["AR_500"]}
    paper = {k: round(v, 1) for k, v in paper.items()}
    params = rep_json.get("params_m")
    live.close()  # queued preview images first, so the result and the plots arrive last
    log(f"Live progress: {live.sent} ntfy messages sent, {live.dropped} superseded by newer ones.")
    paper_file = os.path.join(out_dir, f"paper_metrics_{split}{suffix}.json")
    with open(paper_file, "w") as f:
        json.dump(dict(split=split, tta=args.tta, density_score_at_test=args.density_score_at_test,
                       checkpoint=ckpt, params_M=round(params, 2) if params else None,
                       protocol="COCO bbox, maxDets=500 for every metric", **paper), f, indent=2)

    ext = rep_json.get("extended_metrics") or {}
    table = (f"AP {paper['AP']:.1f} | AP50 {paper['AP50']:.1f} | AP75 {paper['AP75']:.1f}\n"
             f"AP_s {paper['APs']:.1f} | AP_m {paper['APm']:.1f} | AP_l {paper['APl']:.1f}\n"
             f"AR@10 {g.get('AR_10', 0):.1f} | AR@100 {g.get('AR_100', 0):.1f} | AR@500 {paper['AR500']:.1f}\n"
             f"AP@100 dets {g.get('AP_100', 0):.1f}" + (f" | params {params:.2f} M" if params else ""))
    if ext.get("operating_point"):
        op, bf = ext["operating_point"], ext["best_f1"]
        table += (f"\n@score {op['score_thr']:.2f}: P {op['precision']:.1f} R {op['recall']:.1f} F1 {op['f1']:.1f}"
                  f" | best F1 {bf['f1']:.1f} @ {bf['score_thr']:.2f}")
    if ext.get("speed"):
        sp = ext["speed"]
        table += f"\nSpeed {sp['fps']:.1f} FPS ({sp['ms_per_img']:.1f} ms/img, batch {sp['batch']}), {sp['peak_mem_gb']:.2f} GB"
    rz = os.path.join(out_dir, f"results_visdrone_{split}{suffix}.zip")
    if os.path.isfile(rz):
        table += f"\nAll images + boxes + metrics: {rz} ({os.path.getsize(rz) / 1e6:.0f} MB)"
    log(f"{split_name(args, split)}, {mode}:\n{table}\n  Paper numbers: {paper_file}\n"
        f"  Full report:   {report[:-5]}.txt")
    notifier.send(f"{LABEL} {split} | AP {paper['AP']:.1f}" + (" (TTA)" if args.tta else ""),
                  f"{split_name(args, split)}, {mode}, maxDets 500.\n{table}\n"
                  f"Checkpoint: {os.path.basename(ckpt)}. Took {human_duration(time.time() - t0)}.\n"
                  f"Numbers: {paper_file}", priority="default", tags=("white_check_mark", "bar_chart"))
    plots = ext.get("plots") or {}
    finals = [("detections", plots.get("gallery"), "16 test images: green correct, red false positive, orange missed"),
              ("PR curves", plots.get("pr_curves"), "precision-recall per class at IoU 0.5"),
              ("per-class AP", plots.get("per_class_ap"), "AP and AP50 per class"),
              ("AP vs IoU / F1", plots.get("ap_iou_f1"), "AP at each IoU threshold; F1 vs score threshold"),
              ("confusion matrix", os.path.join(out_dir, f"confusion_matrix_{split}{suffix}.png"), mode)]
    for name, path, msg in finals:
        if path and os.path.isfile(path):
            notifier.send_file(f"{LABEL} {split} {name}", f"{split_name(args, split)}: {msg}", path,
                               priority="low", tags=("framed_picture",))
    return 0


def run_evaluation_dota(args, state, notifier, split):
    """DOTA v1.0 with tools/eval_dota.py: tiles -> merged full images. val is scored like the
    official Task 2 server (VOC07 mAP50); test writes the Task 2 submission zip to upload."""
    work_dir = resolve_work_dir(args, state)
    ckpt = find_eval_checkpoint(args, state, work_dir)
    gpu = state["gpus"][0]
    raw_imgs, raw_lbls = dota_raw_dirs(args, split)
    cmd = [venv_python(state["venv"]), "tools/eval_dota.py", "--config", os.path.join(REPO, args.config),
           "--work-dir", work_dir, "--checkpoint", ckpt, "--split", split,
           "--tiles-root", os.path.join(REPO, DATASETS["dota1.0"]["coco_root"]), "--raw-images", raw_imgs,
           "--batch-size", str(args.batch_size or 8), "--progress-every", str(args.progress_every),
           "--images-every", str(args.images_every), "--gallery", str(args.gallery),
           "--workers", str(eval_workers(args, state, 1024, args.batch_size or 8))]
    if raw_lbls:
        cmd += ["--raw-labels", raw_lbls]
    cmd += eval_output_flags(args)
    if args.density_score_at_test:
        cmd.append("--density-mul")
    tag = f"dota_{split}"
    out_dir = os.path.join(work_dir, "deep_evaluation", tag)
    summary = (f"{split_name(args, split)}, 1024 px tiles merged to full images. Checkpoint {_ckpt_label(ckpt)}, "
               f"GPU {gpu}. Results: {out_dir}")
    rc, t0, mon, live = _stream_eval(cmd, args, state, notifier, split, summary)
    if state.get("stopping"):
        live.close(timeout=5)
        return rc
    report = os.path.join(out_dir, f"{tag}_report.json")
    if rc != 0 or not os.path.isfile(report):
        return _eval_failed(notifier, live, mon, rc, t0, summary, split)
    with open(report) as f:
        r = json.load(f)
    live.close()
    log(f"Live progress: {live.sent} ntfy messages sent, {live.dropped} superseded by newer ones.")
    params = r.get("params_m")
    zips = f"Submission (upload, Task 2): {r['submission_zip']} ({r['submission_zip_mb']} MB)"
    if r.get("results_zip"):
        zips += f"\nAll images + boxes + metrics: {r['results_zip']} ({r['results_zip_mb']} MB)"
    if split == "val":
        paper = dict(mAP50=r["mAP50_voc07"], mAP50_allpoint=r["mAP50"], mAP75=r["mAP75_voc07"], mAP50_95=r["mAP50_95"],
                     per_class_AP50={k: v["ap50_voc07"] for k, v in r["per_class"].items()})
        op = r["operating_point"]
        table = (f"mAP50 {r['mAP50_voc07']:.1f} (VOC07, devkit) | all-point {r['mAP50']:.1f}\n"
                 f"mAP75 {r['mAP75_voc07']:.1f} | mAP50:95 {r['mAP50_95']:.1f}\n"
                 f"@score {op['score_thr']:.2f}: P {op['precision']:.1f} R {op['recall']:.1f} F1 {op['f1']:.1f}\n"
                 + " ".join(f"{k[:6]} {v['ap50_voc07']:.0f}" for k, v in r["per_class"].items()))
        title = f"{LABEL} DOTA val | mAP50 {r['mAP50_voc07']:.1f}"
    else:
        paper = {}
        table = (f"{r['images']} images, {r['detections']} boxes, {r['images_without_detections']} images without boxes.\n"
                 f"Upload the submission zip to the DOTA server: DOTA-v1.0, Task 2 (horizontal boxes).")
        title = f"{LABEL} DOTA test | submission ready"
    if r.get("speed"):
        sp = r["speed"]
        table += f"\nSpeed {sp['fps']:.1f} tiles/s ({sp['ms_per_img']:.1f} ms/tile), {sp['peak_mem_gb']:.2f} GB"
    paper_file = os.path.join(out_dir, f"paper_metrics_{tag}.json")
    with open(paper_file, "w") as f:
        json.dump(dict(split=split, checkpoint=ckpt, params_M=round(params, 2) if params else None,
                       protocol=r["protocol"], submission_zip=r["submission_zip"],
                       results_zip=r.get("results_zip"), **paper), f, indent=2)
    log(f"{split_name(args, split)}:\n{table}\n{zips}\n  Numbers: {paper_file}")
    notifier.send(title, f"{split_name(args, split)}.\n{table}\n{zips}\nCheckpoint {os.path.basename(ckpt)}. "
                  f"Took {human_duration(time.time() - t0)}.", priority="default", tags=("white_check_mark", "bar_chart"))
    plots = r.get("plots") or {}
    for name, key, msg in [("detections", "gallery", "full images, tiles merged"),
                           ("per-class AP", "per_class_ap", "AP50 per class (VOC07 and all-point)"),
                           ("PR curves", "pr_curves", "precision-recall per class, IoU 0.5")]:
        if plots.get(key) and os.path.isfile(plots[key]):
            notifier.send_file(f"{LABEL} DOTA {split} {name}", msg, plots[key], priority="low", tags=("framed_picture",))
    return 0


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Set up and launch UAVDet multi-GPU training in one go.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    g = p.add_argument_group("GPUs")
    g.add_argument("--num-gpus", type=int, default=None,
                   help="how many GPUs to use (default: 4 for training, 1 for --eval-split)")
    g.add_argument("--gpus", default=None,
                   help="comma-separated GPU ids to choose from (default: any of them)")
    g.add_argument("--max-mem-used", type=int, default=1500,
                   help="a GPU counts as free if it uses at most this many MiB")
    g.add_argument("--max-util", type=int, default=10, help="...and at most this %% utilisation")
    g.add_argument("--allow-fewer-gpus", action="store_true",
                   help="if fewer GPUs exist or are free than --num-gpus, train on the ones available")
    g.add_argument("--wait-for-gpus", type=float, default=0,
                   help="minutes to wait for enough free GPUs before giving up")

    t = p.add_argument_group("training")
    t.add_argument("--dataset", choices=sorted(DATASETS), default="visdrone",
                   help="which dataset to train on (sets the default config, data dir and batch size)")
    t.add_argument("--config", default=None, help="override the dataset's default config")
    t.add_argument("--work-dir", default=None)
    t.add_argument("--batch-size", type=int, default=None,
                   help="images per GPU per step; skips the automatic measurement")
    t.add_argument("--no-auto-batch", dest="auto_batch", action="store_false",
                   help="don't measure the batch size; use 8 (VisDrone) / 4 (DOTA), doubled on 80 GB+ GPUs")
    t.add_argument("--batch-margin", type=float, default=0.15, help="GPU memory kept free by the batch probe")
    t.add_argument("--max-batch", type=int, default=None,
                   help="upper limit for the measured batch per GPU (default: effective batch / GPUs)")
    t.add_argument("--reprobe-batch", action="store_true", help="ignore the cached batch measurement")
    t.add_argument("--effective-batch", type=int, default=EFFECTIVE_BATCH,
                   help="batch x GPUs x grad-accumulation; 64 matches the reported runs")
    t.add_argument("--workers", type=int, default=None, help="DataLoader workers per GPU (default: from CPU count)")
    t.add_argument("--epochs", type=int, default=None, help="override max_epochs")
    t.add_argument("--val-interval", type=int, default=None, help="override validation interval (epochs)")
    t.add_argument("--resume", action="store_true", help="resume from the latest checkpoint in the work dir")
    t.add_argument("--max-retries", type=int, default=3, help="automatic restarts after OOM / worker crashes")
    t.add_argument("--retry-on-crash", action="store_true",
                   help="also auto-resume after other crashes (e.g. a transient NCCL error)")
    t.add_argument("--repick-on-retry", action="store_true", help="re-select GPUs on each retry")
    t.add_argument("--cfg-options", nargs="+", default=None, help="extra mmengine overrides, key=value")

    s = p.add_argument_group("setup")
    s.add_argument("--venv", default=None, help="virtualenv to use/create (default: <repo>/.venv)")
    s.add_argument("--data-dir", default=None,
                   help="where the raw dataset lives / is downloaded to (default <repo>/datasets/VisDrone or <repo>/datasets/DOTAv1)")
    s.add_argument("--dota-tile", type=int, default=1024, help="DOTA tile size in px")
    s.add_argument("--dota-gap", type=int, default=200, help="DOTA tile overlap in px")
    s.add_argument("--skip-test-split", action="store_true", help="don't download the test-dev split")
    s.add_argument("--keep-zips", action="store_true")
    s.add_argument("--rebuild-annotations", action="store_true")
    s.add_argument("--skip-tests", action="store_true", help="skip the V1 unit tests")
    s.add_argument("--data-root", default=None,
                   help="put the venv, datasets, caches, work_dirs and logs here instead of the repo folder "
                        "(e.g. a bigger disk)")
    s.add_argument("--no-cuda-install", action="store_true",
                   help="don't install a CUDA toolkit with conda when nvcc is missing")
    s.add_argument("--require-scan-kernel", action="store_true",
                   help="stop instead of using the slower PyTorch scan when the CUDA kernel can't be built")
    s.add_argument("--allow-scan-fallback", action="store_true", help=argparse.SUPPRESS)  # now the default
    s.add_argument("--setup-only", action="store_true", help="do everything except start training")
    s.add_argument("--dry-run", action="store_true",
                   help="only run the checks and GPU selection and print the launch command")

    e = p.add_argument_group("evaluation (VisDrone: COCO maxDets=500; DOTA: Task 2 HBB on merged full images)")
    e.add_argument("--eval-split", choices=["test", "val"], default=None,
                   help="don't train: evaluate a checkpoint on this split. test = VisDrone2019-DET "
                        "test-dev (1,610 images), the split other papers report")
    e.add_argument("--eval-after-train", choices=["test", "val"], default=None,
                   help="after training finishes, evaluate the final checkpoint on this split")
    e.add_argument("--checkpoint", default=None,
                   help="checkpoint to evaluate (default: the latest one written to the work dir)")
    e.add_argument("--tta", action="store_true",
                   help="multi-scale (320/640/960) + horizontal-flip test-time augmentation")
    e.add_argument("--tta-max-dets", type=int, default=500,
                   help="boxes kept per image after merging the TTA views")
    e.add_argument("--progress-every", type=int, default=10,
                   help="ntfy progress with running metrics every N images (0 = off)")
    e.add_argument("--images-every", type=int, default=None,
                   help="ntfy an image with drawn boxes every N images, DOTA: tiles (default 100, DOTA 500; 0 = off)")
    e.add_argument("--gallery", type=int, default=None, help="detection images drawn after evaluation (16, DOTA 12)")
    e.add_argument("--progress-min-interval", type=float, default=None,
                   help="minimum seconds between progress pushes (default 2, DOTA 10); faster updates "
                        "are coalesced (ntfy.sh rate-limits bursts)")
    e.add_argument("--progress-priority", default="low", choices=sorted(Notifier.PRIORITY),
                   help="ntfy priority of progress messages and images ('low' = no sound)")
    e.add_argument("--zip-results", action="store_true",
                   help="also draw boxes on every val image and zip them with the predictions and metrics "
                        "(test always does this)")
    e.add_argument("--reuse-predictions", action="store_true",
                   help="skip inference and reuse the predictions saved by an earlier eval of the same split "
                        "(re-scores, redraws and re-zips in minutes)")
    e.add_argument("--density-score-at-test", action="store_true",
                   help="multiply the density map into the class score (ablation A6; off in the paper)")

    n = p.add_argument_group("notifications")
    n.add_argument("--ntfy-topic", default="UAVDET-TRAIN-2026")
    n.add_argument("--ntfy-server", default="https://ntfy.sh")
    n.add_argument("--no-notify", action="store_true")
    n.add_argument("--stall-minutes", type=int, default=45, help="alert if no output for this long")
    n.add_argument("--epoch-priority", default="default", choices=sorted(Notifier.PRIORITY),
                   help="ntfy priority of the per-epoch message ('low' = silent, still listed)")

    p.add_argument("--background", action="store_true",
                   help="detach from the terminal (safe to log out); output goes to logs/launch_*.log")
    args = p.parse_args(argv)
    global ROOT
    if args.data_root:
        ROOT = os.path.abspath(os.path.expanduser(args.data_root))
        if not args.work_dir:
            cfg_name = os.path.splitext(os.path.basename(args.config or DATASETS[args.dataset]["config"]))[0]
            args.work_dir = os.path.join(ROOT, "work_dirs", cfg_name)
    if args.tta and args.dataset != "visdrone":
        p.error("--tta is VisDrone only")
    dota = args.dataset == "dota1.0"
    if args.images_every is None:
        args.images_every = 500 if dota else 100  # DOTA counts tiles: ~5.3k val, ~10.8k test
    if args.progress_min_interval is None:
        args.progress_min_interval = 10.0 if dota else 2.0  # DOTA runs longer; stay under ntfy.sh limits
    if args.gallery is None:
        args.gallery = 12 if dota else 16
    if args.eval_split and args.eval_after_train:
        p.error("use either --eval-split (no training) or --eval-after-train, not both")
    if args.tta and not (args.eval_split or args.eval_after_train):
        p.error("--tta needs --eval-split or --eval-after-train")
    if args.num_gpus is None:
        args.num_gpus = 1 if args.eval_split else 4
    ds = DATASETS[args.dataset]
    args.config = args.config or ds["config"]
    args.data_dir = args.data_dir or ds["data_dir"]
    if not os.path.isabs(os.path.expanduser(args.data_dir)):
        args.data_dir = os.path.join(ROOT, args.data_dir)
    return args


def go_background():
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    logfile = os.path.join(ROOT, "logs", f"launch_{time.strftime('%Y%m%d_%H%M%S')}.log")
    argv = [a for a in sys.argv[1:] if a != "--background"]
    with open(logfile, "ab") as f:
        proc = subprocess.Popen([sys.executable, os.path.abspath(__file__)] + argv, cwd=REPO,
                                stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True)
    print(f"Launched in the background (pid {proc.pid}).\n"
          f"  Follow the log:  tail -f {logfile}\n"
          f"  Stop it:         kill {proc.pid}")
    return 0


def main(argv=None):
    if len(sys.argv) > 1 and sys.argv[1] == "_convert":
        convert_visdrone_to_coco(*sys.argv[2:5])
        return 0
    if len(sys.argv) > 1 and sys.argv[1] == "_probe_batch":
        probe_batch(*sys.argv[2:8])
        return 0
    if len(sys.argv) > 1 and sys.argv[1] == "_split_dota":
        split_dota(*sys.argv[2:9])
        return 0
    args = parse_args(argv)
    keep_everything_in_repo()  # after parse_args: --data-root decides where
    if args.background:
        return go_background()

    os.chdir(REPO)
    global LABEL
    LABEL = f"UAVDet {DATASETS[args.dataset]['label']}"
    if not os.path.isabs(args.config):
        args.config = os.path.normpath(args.config)
    notifier = Notifier(args.ntfy_server, args.ntfy_topic, enabled=not args.no_notify and not args.dry_run)
    state = {}

    def on_signal(signum, _frame):
        state["stopping"] = True
        proc = state.get("proc")
        log(f"Received signal {signum}; stopping training...")
        if proc and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGINT)  # train.py saves an emergency checkpoint on Ctrl+C
                proc.wait(timeout=120)
            except Exception:  # noqa: BLE001
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:  # noqa: BLE001
                    pass
        notifier.send(f"{LABEL} stopped", f"{'Evaluation' if args.eval_split else 'Training'} was stopped "
                      f"by a signal (Ctrl+C / kill).",
                      priority="low", tags=("stop_sign",))
        sys.exit(130)

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    steps = [
        ("Pre-flight checks", lambda: preflight(args, state)),
        ("Selecting GPUs", lambda: state.update(zip(("gpus", "gpu_table"), pick_gpus(args)))),
        ("Virtual environment", lambda: setup_venv(args, state)),
        ("Python dependencies", lambda: install_deps(args, state)),
        ("selective_scan CUDA kernel", lambda: build_scan_kernel(args, state)),
        ("V1 unit tests", lambda: (log("skipped (--skip-tests)") if args.skip_tests
                                   else run_unit_tests(args, state))),
        (f"{DATASETS[args.dataset]['label']} dataset", lambda: prepare_dataset(args, state)),
    ]
    if args.dry_run:
        steps = steps[:2]
    t_setup = time.time()
    current = None
    try:
        for i, (title, fn) in enumerate(steps, start=1):
            current = title
            header(i, len(steps) + 1, title)
            fn()
    except (LaunchError, subprocess.SubprocessError, OSError, urllib.error.URLError) as e:
        log(f"SETUP FAILED during '{current}': {e}")
        notifier.send(f"{LABEL} setup FAILED", f"Step '{current}': {str(e)[-600:]}", priority="high", tags=("x",))
        return 1
    log(f"Setup finished in {human_duration(time.time() - t_setup)}.")

    if args.setup_only:
        log("--setup-only: not starting " + ("evaluation." if args.eval_split else "training."))
        return 0
    if args.dry_run:
        state.setdefault("gpu_names", {})
        if args.eval_split:
            log(f"--dry-run: would evaluate on {split_name(args, args.eval_split)} "
                f"({'TTA' if args.tta else 'single-scale'}) on GPU {state['gpus'][0]}")
        else:
            log(f"--dry-run: would train on GPUs {state['gpus']}"
                + (f", then evaluate on {args.eval_after_train}" if args.eval_after_train else ""))
        return 0

    try:
        if args.eval_split:
            header(len(steps) + 1, len(steps) + 1, f"Evaluation on {args.eval_split}")
            return run_evaluation(args, state, notifier, args.eval_split)
        header(len(steps) + 1, len(steps) + 1, "Training")
        rc = launch_training(args, state, notifier)
        if rc == 0 and args.eval_after_train and not state.get("stopping"):
            header(len(steps) + 1, len(steps) + 1, f"Evaluation on {args.eval_after_train}")
            return run_evaluation(args, state, notifier, args.eval_after_train)
        return rc
    except LaunchError as e:
        log(f"FAILED: {e}")
        notifier.send(f"{LABEL} launch FAILED", str(e)[-600:], priority="high", tags=("x",))
        return 1


if __name__ == "__main__":
    sys.exit(main())
