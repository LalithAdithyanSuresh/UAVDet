"""Extras for tools/deep_eval_visdrone.py: live progress, box visualisations, extended metrics.

* EvalProgressHook (mmengine hook): during inference, every `every` images prints one
  `[EvalProgress] {json}` line with running AP50/AP75 over all images so far and rolling
  precision / recall / F1 over the last `window` images; every `images_every` images it draws
  the current image (GT vs predictions) and prints `[EvalPreview] {json}`. launch_train.py turns
  these lines into ntfy notifications; standalone they are just log lines.
* draw_detections / make_gallery: GT vs prediction images, TP green, FP red, missed GT orange.
* extended_metrics: AP at every IoU threshold, per-class PR curves, per-class AP bars,
  precision/recall/F1 at the operating threshold and at the best-F1 threshold.
* benchmark_speed: forward + post-processing latency / FPS / peak memory, no data loading.

Running numbers are an online approximation (greedy matching, detections with score >= 0.05).
The exact numbers are the COCOeval ones computed at the end (maxDets=500).
"""
import collections
import json
import os
import os.path as osp
import time

import numpy as np

from PIL import Image, ImageDraw, ImageFont

try:
    from mmengine.hooks import Hook
except ImportError:  # allows importing the pure-numpy parts without mmengine
    Hook = object

COL_TP, COL_FP, COL_FN = (60, 200, 60), (230, 40, 40), (255, 165, 0)  # RGB
COL_DET = (0, 200, 255)  # detections on unlabeled images (DOTA test)
Image.MAX_IMAGE_PIXELS = None  # DOTA images reach ~20000 px


def _font(size):
    try:
        return ImageFont.load_default(size=size)  # Pillow >= 10.1
    except TypeError:
        return ImageFont.load_default()
SMALL_AREA = 32 * 32


# ----------------------------------------------------------------------------- checkpoints
def latest_checkpoint(work_dir):
    """Most recently written checkpoint: mmengine's `last_checkpoint` pointer, else newest *.pth."""
    ptr = osp.join(work_dir, "last_checkpoint")
    if osp.isfile(ptr):
        with open(ptr) as f:
            path = f.read().strip()
        for cand in (path, osp.join(work_dir, osp.basename(path))):
            if cand and osp.isfile(cand):
                return osp.abspath(cand)
    pths = [osp.join(work_dir, f) for f in os.listdir(work_dir) if f.endswith(".pth")] if osp.isdir(work_dir) else []
    return osp.abspath(max(pths, key=osp.getmtime)) if pths else None


# ----------------------------------------------------------------------------- matching
def iou_matrix(a, b):
    """IoU between xyxy boxes a (N,4) and b (M,4)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def match(pb, ps, pl, gb, gl, iou_thr=0.5):
    """Greedy same-class matching in score order. Returns (det_is_tp, gt_is_hit)."""
    tp = np.zeros(len(pb), dtype=bool)
    hit = np.zeros(len(gb), dtype=bool)
    if len(pb) == 0 or len(gb) == 0:
        return tp, hit
    for c in np.unique(pl):
        di = np.where(pl == c)[0]
        gi = np.where(gl == c)[0]
        if len(gi) == 0:
            continue
        di = di[np.argsort(-ps[di], kind="stable")]
        ious = iou_matrix(pb[di], gb[gi])
        taken = np.zeros(len(gi), dtype=bool)
        for r, d in enumerate(di):
            row = np.where(taken, -1.0, ious[r])
            j = int(np.argmax(row))
            if row[j] >= iou_thr:
                taken[j] = True
                tp[d] = True
        hit[gi] = taken
    return tp, hit


def coco_ap(scores, tps, n_gt):
    """COCO-style 101-point interpolated AP from per-detection (score, is_tp)."""
    if n_gt == 0:
        return None
    if len(scores) == 0:
        return 0.0
    order = np.argsort(-np.asarray(scores), kind="mergesort")
    t = np.asarray(tps, dtype=np.float64)[order]
    ctp, cfp = np.cumsum(t), np.cumsum(1 - t)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    idx = np.searchsorted(rec, np.linspace(0, 1, 101), side="left")
    return float(np.mean(np.where(idx < len(prec), prec[np.minimum(idx, len(prec) - 1)], 0.0)))


class GroundTruth:
    """Per-image GT boxes (xyxy) and 0-based labels from a COCO json, in the label order used
    by deep_eval_visdrone.compute_detailed_coco_metrics (sorted category ids)."""

    def __init__(self, coco):
        self.coco = coco
        self.cat2label = {c: i for i, c in enumerate(sorted(coco.getCatIds()))}
        self.names = [coco.cats[c]["name"] for c in sorted(coco.getCatIds())]

    def get(self, img_id):
        anns = [a for a in self.coco.imgToAnns.get(int(img_id), []) if not a.get("iscrowd", 0)
                and a["category_id"] in self.cat2label]
        if not anns:
            return np.zeros((0, 4), np.float32), np.zeros(0, np.int64)
        b = np.array([a["bbox"] for a in anns], np.float32)
        b[:, 2:] += b[:, :2]
        return b, np.array([self.cat2label[a["category_id"]] for a in anns], np.int64)

    def path(self, img_id, img_dir):
        return osp.join(img_dir, self.coco.imgs[int(img_id)]["file_name"])


def _np(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def preds_of(sample):
    """(boxes, scores, labels, img_id, img_path) from a DetDataSample or its dict dump."""
    if isinstance(sample, dict):
        p = sample["pred_instances"]
        return (_np(p["bboxes"]), _np(p["scores"]), _np(p["labels"]).astype(np.int64),
                sample.get("img_id"), sample.get("img_path"))
    p = sample.pred_instances
    return (_np(p.bboxes), _np(p.scores), _np(p.labels).astype(np.int64),
            sample.metainfo.get("img_id"), sample.metainfo.get("img_path"))


# ----------------------------------------------------------------------------- running stats
class RunningStats:
    def __init__(self, num_classes, score_thr=0.3, window=100, min_score=0.05):
        self.k, self.thr, self.min_score = num_classes, score_thr, min_score
        self.rec = {t: [[[], []] for _ in range(num_classes)] for t in (0.5, 0.75)}
        self.n_gt = np.zeros(num_classes, np.int64)
        self.win = collections.deque(maxlen=window)  # (tp, fp, fn, small_hit, small_gt, n_gt, n_det)
        self.images = 0

    def update(self, pb, ps, pl, gb, gl):
        self.images += 1
        keep = ps >= self.min_score
        pb, ps, pl = pb[keep], ps[keep], pl[keep]
        for c in gl:
            self.n_gt[c] += 1
        for t in (0.5, 0.75):
            tp, _ = match(pb, ps, pl, gb, gl, t)
            for c in np.unique(pl):
                m = pl == c
                self.rec[t][c][0].extend(ps[m].tolist())
                self.rec[t][c][1].extend(tp[m].tolist())
        op = ps >= self.thr
        tp, hit = match(pb[op], ps[op], pl[op], gb, gl, 0.5)
        small = ((gb[:, 2] - gb[:, 0]) * (gb[:, 3] - gb[:, 1]) < SMALL_AREA) if len(gb) else np.zeros(0, bool)
        self.win.append((int(tp.sum()), int((~tp).sum()), int((~hit).sum()), int(hit[small].sum()),
                         int(small.sum()), len(gb), int(op.sum())))
        return tp, hit, op

    def ap(self, t):
        vals = [coco_ap(s, p, n) for (s, p), n in zip(self.rec[t], self.n_gt)]
        vals = [v for v in vals if v is not None]
        return 100.0 * float(np.mean(vals)) if vals else 0.0

    def summary(self):
        w = np.array(self.win) if self.win else np.zeros((1, 7))
        tp, fp, fn, sh, sg, ng, nd = w.sum(0)
        p = 100.0 * tp / max(tp + fp, 1)
        r = 100.0 * tp / max(tp + fn, 1)
        return dict(ap50=round(self.ap(0.5), 1), ap75=round(self.ap(0.75), 1),
                    precision=round(p, 1), recall=round(r, 1),
                    f1=round(2 * p * r / max(p + r, 1e-9), 1),
                    small_recall=round(100.0 * sh / max(sg, 1), 1),
                    gt_per_img=round(ng / len(w), 1), dets_per_img=round(nd / len(w), 1),
                    window=len(self.win))


# ----------------------------------------------------------------------------- drawing
def draw_detections(img_path, pb, ps, pl, gb, gl, names, out_path, score_thr=0.3, header=(), max_w=1600):
    """Write a JPG: TP green, FP red, missed GT orange (only detections with score >= score_thr).
    gb=None means the image has no labels: every detection is drawn in one colour."""
    has_gt = gb is not None
    if not has_gt:
        gb, gl = np.zeros((0, 4), np.float32), np.zeros(0, np.int64)
    try:
        img = Image.open(img_path).convert("RGB")
    except (OSError, ValueError):
        return None
    op = ps >= score_thr
    pb, ps, pl = pb[op], ps[op], pl[op]
    tp, hit = match(pb, ps, pl, gb, gl, 0.5)
    s = min(1.0, max_w / img.width)
    if s < 1.0:
        img = img.resize((int(img.width * s), int(img.height * s)), Image.LANCZOS)
    d = ImageDraw.Draw(img)
    lw = max(1, int(round(img.width / 900)))
    small = _font(11)
    for b, h in zip(gb * s, hit):
        if not h:
            d.rectangle(b.tolist(), outline=COL_FN, width=lw)
    for b, sc, lab, t in zip(pb * s, ps, pl, tp):
        col = (COL_TP if t else COL_FP) if has_gt else COL_DET
        d.rectangle(b.tolist(), outline=col, width=lw)
        if b[2] - b[0] >= 28:
            d.text((b[0], max(0, b[1] - 12)), f"{names[lab] if lab < len(names) else lab} {sc:.2f}", fill=col,
                   font=small)
    n_tp, n_fp, n_fn = int(tp.sum()), int((~tp).sum()), int((~hit).sum())
    lines = list(header) + ([
        f"GT {len(gb)} | dets>={score_thr:.2f} {len(pb)} | TP {n_tp} (green)  FP {n_fp} (red)  missed {n_fn} (orange)",
        f"precision {100 * n_tp / max(n_tp + n_fp, 1):.1f}  recall {100 * n_tp / max(n_tp + n_fn, 1):.1f}  (IoU 0.5)"]
        if has_gt else [f"detections >= {score_thr:.2f}: {len(pb)}  (no public labels for this split)"])
    font = _font(16)
    bar_h = 22 * len(lines) + 10
    out = Image.new("RGB", (img.width, img.height + bar_h), (25, 25, 25))
    out.paste(img, (0, bar_h))
    dd = ImageDraw.Draw(out)
    for i, ln in enumerate(lines):
        dd.text((8, 6 + 22 * i), ln, fill=(240, 240, 240), font=font)
    os.makedirs(osp.dirname(out_path), exist_ok=True)
    out.save(out_path, quality=85)
    return out_path


def make_gallery(gt, results, img_dir, out_dir, tag, score_thr=0.3, n=16, cols=4, thumb_w=800):
    """Draw n images (the densest quarter plus evenly spaced others) and a grid of them."""
    if not results or n <= 0:
        return None, []
    ids = [preds_of(r)[3] for r in results]
    dens = sorted(range(len(ids)), key=lambda i: -len(gt.get(ids[i])[1]))
    pick = dens[:max(1, n // 4)]
    for i in np.linspace(0, len(ids) - 1, max(n, 1)).astype(int):
        if len(pick) >= n:
            break
        if int(i) not in pick:
            pick.append(int(i))
    paths = []
    for i in pick:
        pb, ps, pl, img_id, ip = preds_of(results[i])
        gb, gl = gt.get(img_id)
        ip = ip or gt.path(img_id, img_dir)
        name = osp.splitext(osp.basename(ip))[0]
        p = draw_detections(ip, pb, ps, pl, gb, gl, gt.names, osp.join(out_dir, f"{name}.jpg"), score_thr,
                            header=[f"{tag} | {osp.basename(ip)}"])
        if p:
            paths.append(p)
    if not paths:
        return None, []
    return save_grid(paths, osp.join(out_dir, f"gallery_{tag}.jpg"), cols, thumb_w), paths


def save_grid(paths, gpath, cols=4, thumb_w=800, max_w=3200):
    """Paste images into a grid (cols wide), at most max_w px wide; returns gpath."""
    tiles = []
    for p in paths:
        im = Image.open(p)
        tiles.append(im.resize((thumb_w, int(im.height * thumb_w / im.width)), Image.LANCZOS))
    th = max(t.height for t in tiles)
    rows = -(-len(tiles) // cols)
    grid = Image.new("RGB", (min(cols, len(tiles)) * thumb_w, rows * th), (0, 0, 0))
    for k, t in enumerate(tiles):
        grid.paste(t, ((k % cols) * thumb_w, (k // cols) * th))
    if grid.width > max_w:
        grid = grid.resize((max_w, int(grid.height * max_w / grid.width)), Image.LANCZOS)
    os.makedirs(osp.dirname(gpath), exist_ok=True)
    grid.save(gpath, quality=80)
    return gpath


# ----------------------------------------------------------------------------- live hook
class EvalProgressHook(Hook):
    priority = "LOWEST"

    def __init__(self, gt, img_dir, out_dir, total, every=10, images_every=100, score_thr=0.3, window=100,
                 tag="test", has_gt=True, unit="images"):
        """has_gt=False: the split has no labels (DOTA test); only detection counts are reported.
        unit names what one dataset item is in the messages ("images", or "tiles" for DOTA)."""
        self.gt, self.img_dir, self.out_dir, self.total = gt, img_dir, out_dir, total
        self.every, self.images_every, self.tag = every, images_every, tag
        self.has_gt, self.unit = has_gt, unit
        self.stats = RunningStats(len(gt.names), score_thr=score_thr, window=window)
        self.dets = collections.deque(maxlen=window)
        self.t0 = None

    def summary(self):
        if self.has_gt:
            return dict(self.stats.summary(), unit=self.unit, has_gt=True)
        return dict(ap50=None, window=len(self.dets), unit=self.unit, has_gt=False,
                    dets_per_img=round(float(np.mean(self.dets)), 1) if self.dets else 0.0)

    def after_test_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        if self.t0 is None:
            self.t0 = time.time()
        for sample in outputs or []:
            pb, ps, pl, img_id, ip = preds_of(sample)
            gb, gl = self.gt.get(img_id)
            self.stats.update(pb, ps, pl, gb, gl)
            self.dets.append(int((ps >= self.stats.thr).sum()))
            n = self.stats.images
            if self.every and (n % self.every == 0 or n == self.total):
                self._emit_progress(n)
            if self.images_every and n % self.images_every == 0:
                s = self.summary()
                ip = ip or self.gt.path(img_id, self.img_dir)
                out = osp.join(self.out_dir, "progress", f"{self.tag}_{n:05d}_{osp.splitext(osp.basename(ip))[0]}.jpg")
                head = [f"{self.tag} {self.unit[:-1]} {n}/{self.total}: {osp.basename(ip)}"]
                if self.has_gt:
                    head.append(f"running AP50 {s['ap50']} | AP75 {s['ap75']} (approx., all {n} {self.unit} so far)")
                path = draw_detections(ip, pb, ps, pl, gb if self.has_gt else None, gl, self.gt.names, out,
                                       self.stats.thr, header=head)
                if path:
                    print("[EvalPreview] " + json.dumps(dict(done=n, total=self.total, path=path,
                                                             file=osp.basename(ip), **s)), flush=True)

    def _emit_progress(self, n):
        el = time.time() - self.t0
        ips = n / el if el > 0 else 0.0
        s = self.summary()
        print("[EvalProgress] " + json.dumps(dict(done=n, total=self.total, img_per_s=round(ips, 2),
                                                  eta_s=int((self.total - n) / ips) if ips else None, **s)),
              flush=True)


# ----------------------------------------------------------------------------- extended metrics
def extended_metrics(coco_eval, gt, results, out_dir, tag, score_thr=0.3):
    """Everything that can be read off the accumulated COCOeval plus operating-point stats.
    Writes PR curves / AP-vs-IoU / per-class AP / F1-vs-threshold plots; returns a json-able dict."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = gt.names
    prec = coco_eval.eval["precision"]  # [T, R, K, A, M], M index 2 = maxDets 500
    rec_thrs = coco_eval.params.recThrs
    iou_thrs = coco_eval.params.iouThrs

    def mv(a):
        a = a[a > -1]
        return float(np.mean(a) * 100) if a.size else 0.0

    ap_per_iou = {f"{t:.2f}": round(mv(prec[i, :, :, 0, 2]), 2) for i, t in enumerate(iou_thrs)}

    # operating points over all images (IoU 0.5), one greedy matching, any threshold afterwards
    det_s, det_tp, det_l, n_gt = [], [], [], np.zeros(len(names), np.int64)
    for r in results:
        pb, ps, pl, img_id, _ = preds_of(r)
        gb, gl = gt.get(img_id)
        for c in gl:
            n_gt[c] += 1
        tp, _ = match(pb, ps, pl, gb, gl, 0.5)
        det_s.append(ps)
        det_tp.append(tp)
        det_l.append(pl)
    det_s = np.concatenate(det_s) if det_s else np.zeros(0)
    det_tp = np.concatenate(det_tp) if det_tp else np.zeros(0, bool)
    det_l = np.concatenate(det_l) if det_l else np.zeros(0, np.int64)

    def prf(mask_cls=None, thr=score_thr):
        m = det_s >= thr
        ng = n_gt.sum()
        if mask_cls is not None:
            m &= det_l == mask_cls
            ng = n_gt[mask_cls]
        tp = int(det_tp[m].sum())
        fp = int(m.sum() - tp)
        p, r = float(100 * tp / max(tp + fp, 1)), float(100 * tp / max(ng, 1))
        return dict(precision=round(p, 2), recall=round(r, 2), f1=round(2 * p * r / max(p + r, 1e-9), 2),
                    tp=tp, fp=fp, fn=int(ng - tp))

    thrs = np.round(np.arange(0.05, 0.96, 0.05), 2)
    f1_curve = [prf(thr=t)["f1"] for t in thrs]
    best_t = float(thrs[int(np.argmax(f1_curve))])
    per_class = {}
    for k, nm in enumerate(names):
        per_class[nm] = dict(gt=int(n_gt[k]), at_thr=prf(k), ap50=round(mv(prec[0, :, k, 0, 2]), 2))

    os.makedirs(out_dir, exist_ok=True)
    plots = {}
    fig, ax = plt.subplots(figsize=(6.5, 4.6), dpi=160)
    for k, nm in enumerate(names):
        y = prec[0, :, k, 0, 2]
        ax.plot(rec_thrs, np.where(y > -1, y, np.nan), lw=1.3, label=f"{nm} ({mv(prec[0, :, k, 0, 2]):.1f})")
    ax.set(xlabel="Recall", ylabel="Precision", title=f"PR curves @ IoU 0.5 ({tag})", xlim=(0, 1), ylim=(0, 1.02))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2, title="class (AP50)", title_fontsize=7)
    plots["pr_curves"] = osp.join(out_dir, f"pr_curves_{tag}.png")
    fig.tight_layout(); fig.savefig(plots["pr_curves"]); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), dpi=160)
    axes[0].plot([float(t) for t in ap_per_iou], list(ap_per_iou.values()), "o-")
    axes[0].set(xlabel="IoU threshold", ylabel="AP (%)", title="AP vs IoU threshold")
    axes[0].grid(alpha=0.3)
    axes[1].plot(thrs, f1_curve, "o-", ms=3)
    axes[1].axvline(best_t, ls="--", c="grey")
    axes[1].set(xlabel="score threshold", ylabel="F1 @ IoU 0.5 (%)", title=f"F1 vs threshold (best {best_t:.2f})")
    axes[1].grid(alpha=0.3)
    plots["ap_iou_f1"] = osp.join(out_dir, f"ap_vs_iou_f1_{tag}.png")
    fig.tight_layout(); fig.savefig(plots["ap_iou_f1"]); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=160)
    x = np.arange(len(names))
    ap_c = [mv(prec[:, :, k, 0, 2]) for k in range(len(names))]
    ap50_c = [mv(prec[0, :, k, 0, 2]) for k in range(len(names))]
    ax.bar(x - 0.2, ap_c, 0.4, label="AP")
    ax.bar(x + 0.2, ap50_c, 0.4, label="AP50")
    ax.set_xticks(x, names, rotation=30, ha="right", fontsize=8)
    ax.set(ylabel="%", title=f"Per-class AP ({tag})")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
    plots["per_class_ap"] = osp.join(out_dir, f"per_class_ap_{tag}.png")
    fig.tight_layout(); fig.savefig(plots["per_class_ap"]); plt.close(fig)

    n_img = max(len(results), 1)
    return dict(
        ap_per_iou=ap_per_iou,
        operating_point=dict(score_thr=score_thr, iou=0.5, **prf()),
        best_f1=dict(score_thr=best_t, **prf(thr=best_t)),
        f1_vs_threshold={f"{t:.2f}": f for t, f in zip(thrs, f1_curve)},
        per_class_operating=per_class,
        counts=dict(images=len(results), gt=int(n_gt.sum()), gt_per_img=round(n_gt.sum() / n_img, 1),
                    dets=int(len(det_s)), dets_per_img=round(len(det_s) / n_img, 1),
                    dets_at_thr_per_img=round(float((det_s >= score_thr).sum()) / n_img, 1)),
        plots=plots,
    )


def extended_lines(ext, speed=None):
    """Plain-text lines for the deep-analysis report."""
    L = ["", "-" * 92, "  EXTENDED METRICS", "-" * 92]
    L.append("  AP by IoU threshold : " + "  ".join(f"{k}:{v:.1f}" for k, v in ext["ap_per_iou"].items()))
    op, bf = ext["operating_point"], ext["best_f1"]
    L.append(f"  @score {op['score_thr']:.2f}, IoU 0.5 : P {op['precision']:.1f}  R {op['recall']:.1f}  "
             f"F1 {op['f1']:.1f}  (TP {op['tp']}, FP {op['fp']}, FN {op['fn']})")
    L.append(f"  best F1 @score {bf['score_thr']:.2f}: P {bf['precision']:.1f}  R {bf['recall']:.1f}  F1 {bf['f1']:.1f}")
    c = ext["counts"]
    L.append(f"  images {c['images']} | GT {c['gt']} ({c['gt_per_img']}/img) | detections {c['dets']} "
             f"({c['dets_per_img']}/img, {c['dets_at_thr_per_img']}/img above threshold)")
    L.append(f"  {'class':<16} {'GT':>6} {'AP50':>6} {'P':>6} {'R':>6} {'F1':>6}")
    for nm, d in ext["per_class_operating"].items():
        a = d["at_thr"]
        L.append(f"  {nm:<16} {d['gt']:>6} {d['ap50']:>6.1f} {a['precision']:>6.1f} {a['recall']:>6.1f} {a['f1']:>6.1f}")
    if speed:
        L.append(f"  speed: {speed['ms_per_img']:.2f} ms/img = {speed['fps']:.1f} FPS (batch {speed['batch']}, "
                 f"{speed['images']} images, forward + NMS, no data loading), peak GPU mem {speed['peak_mem_gb']:.2f} GB")
    L += ["  plots: " + ", ".join(osp.basename(p) for p in ext["plots"].values())]
    return L


# ----------------------------------------------------------------------------- speed
def benchmark_speed(runner, max_batches=40, warmup=5):
    """Time model.test_step on cached batches (excludes data loading). CUDA only."""
    import torch
    if not torch.cuda.is_available():
        return None
    loader = runner.test_loop.dataloader
    batches = []
    for i, b in enumerate(loader):
        batches.append(b)
        if i + 1 >= max_batches:
            break
    if len(batches) <= warmup:
        return None
    model = runner.model
    model.eval()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        for b in batches[:warmup]:
            model.test_step(b)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n = 0
        for b in batches[warmup:]:
            model.test_step(b)
            n += len(b["inputs"])
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    return dict(ms_per_img=1000 * dt / max(n, 1), fps=n / dt, images=n, batch=len(batches[0]["inputs"]),
                peak_mem_gb=torch.cuda.max_memory_allocated() / 1024 ** 3)


# ----------------------------------------------------------------------------- full result packs
def _draw_job(job):
    return draw_detections(*job[:8], header=job[8], max_w=job[9])


def draw_all(jobs, workers=8):
    """jobs: (img_path, pb, ps, pl, gb, gl, names, out_path, header, max_w) tuples; drawn in parallel."""
    import multiprocessing as mp
    if not jobs:
        return []
    try:
        ctx = mp.get_context("fork")
    except ValueError:
        ctx = mp.get_context()
    with ctx.Pool(max(1, min(workers, os.cpu_count() or 1))) as pool:
        return [p for p in pool.imap(_draw_job, jobs, chunksize=4) if p]


def zip_results(zip_path, entries):
    """entries: (path, arcname) of files or folders. Images are stored, text is compressed."""
    import zipfile
    n = 0
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as z:
        for src, arc in entries:
            if not src or not osp.exists(src):
                continue
            files = [(src, arc)] if osp.isfile(src) else [
                (osp.join(r, f), osp.join(arc, osp.relpath(osp.join(r, f), src)))
                for r, _, fs in os.walk(src) for f in sorted(fs)]
            for f, a in files:
                ct = zipfile.ZIP_STORED if f.lower().endswith((".jpg", ".png", ".zip")) else zipfile.ZIP_DEFLATED
                z.write(f, a, compress_type=ct)
                n += 1
    return zip_path, n
