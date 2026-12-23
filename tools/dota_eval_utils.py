"""DOTA v1.0 horizontal-box (Task 2) evaluation on full images, numpy only.

The detector runs on 1024 px tiles named `<image>__<x0>__<y0>.jpg` (launch_train.py). This module
  * merges tile predictions back onto the original images (shift by the tile offset, then per-class
    NMS over the overlap),
  * writes / reads the official Task 2 submission files (`Task2_<class>.txt`, one line per box:
    `<image> <score> <xmin> <ymin> <xmax> <ymax>`) and zips them for the evaluation server,
  * scores merged predictions against the original DOTA labels the way the DOTA devkit's
    `dota_evaluation_task2.py` does: VOC-style AP per class at IoU 0.5, 11-point interpolation
    (use_07_metric=True), "difficult" objects neither counted as GT nor as false positives, pixel
    IoU with the +1 convention, and a detection whose best-overlap GT is already taken is a FP.

All-point AP and AP at IoU 0.50:0.95 are reported as extras.
"""
import os
import os.path as osp
import zipfile

import numpy as np

DOTA_CLASSES = ("plane", "ship", "storage-tank", "baseball-diamond", "tennis-court", "basketball-court",
                "ground-track-field", "harbor", "bridge", "large-vehicle", "small-vehicle", "helicopter",
                "roundabout", "soccer-ball-field", "swimming-pool")  # label order of the DOTA config
IOU_THRS = tuple(round(0.5 + 0.05 * i, 2) for i in range(10))
IMG_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


# ----------------------------------------------------------------------------- tiles -> images
def parse_tile_name(path):
    """'P0003__824__0.jpg' -> ('P0003', 824, 0)."""
    stem = osp.splitext(osp.basename(path))[0]
    parts = stem.rsplit("__", 2)
    if len(parts) != 3:
        raise ValueError(f"not a DOTA tile name: {path}")
    return parts[0], int(parts[1]), int(parts[2])


def nms_np(boxes, scores, thr):
    """Greedy NMS on xyxy boxes (+1 pixel convention, as the devkit). Returns kept indices."""
    if len(boxes) == 0:
        return np.zeros(0, np.int64)
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = np.argsort(-scores, kind="stable")
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        w = np.maximum(0.0, np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]) + 1)
        h = np.maximum(0.0, np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]) + 1)
        inter = w * h
        order = rest[inter / (areas[i] + areas[rest] - inter) <= thr]
    return np.array(keep, np.int64)


def merge_tiles(tiles, nms_thr=0.3, min_score=0.0, nms_fn=None):
    """tiles: iterable of (tile_path, boxes[N,4] xyxy in tile px, scores[N], labels[N]).
    Returns {image_stem: (boxes, scores, labels)} on the full image, after per-class NMS.
    nms_fn(boxes, scores, labels, thr) -> keep can replace the numpy NMS (e.g. torchvision)."""
    per_img = {}
    for path, b, s, l in tiles:
        stem, x0, y0 = parse_tile_name(path)
        b, s, l = np.asarray(b, np.float32), np.asarray(s, np.float32), np.asarray(l, np.int64)
        keep = s >= min_score
        b = b[keep] + np.array([x0, y0, x0, y0], np.float32)
        per_img.setdefault(stem, []).append((b, s[keep], l[keep]))
    out = {}
    for stem, parts in per_img.items():
        b = np.concatenate([p[0] for p in parts]).reshape(-1, 4)
        s = np.concatenate([p[1] for p in parts])
        l = np.concatenate([p[2] for p in parts])
        if nms_fn is not None:
            keep = np.asarray(nms_fn(b, s, l, nms_thr), np.int64)
        else:
            keep = np.concatenate([np.flatnonzero(l == c)[nms_np(b[l == c], s[l == c], nms_thr)]
                                   for c in np.unique(l)]) if len(l) else np.zeros(0, np.int64)
        keep = keep[np.argsort(-s[keep], kind="stable")]
        out[stem] = (b[keep], s[keep], l[keep])
    return out


# ----------------------------------------------------------------------------- submission files
def write_task2(merged, out_dir, classes=DOTA_CLASSES, image_names=None):
    """Write Task2_<class>.txt for every class (empty files included, the server expects all 15).
    image_names: all images of the split, so images without detections are still accounted for."""
    os.makedirs(out_dir, exist_ok=True)
    files = [open(osp.join(out_dir, f"Task2_{c}.txt"), "w") for c in classes]
    n = 0
    try:
        for stem in sorted(merged):
            b, s, l = merged[stem]
            for box, sc, lab in zip(b, s, l):
                files[lab].write(f"{stem} {sc:.4f} {box[0]:.1f} {box[1]:.1f} {box[2]:.1f} {box[3]:.1f}\n")
                n += 1
    finally:
        for f in files:
            f.close()
    return [osp.join(out_dir, f"Task2_{c}.txt") for c in classes], n


def zip_task2(task2_dir, zip_path, classes=DOTA_CLASSES):
    """Flat zip of the 15 Task2_<class>.txt files (no folder inside), as the server wants."""
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for c in classes:
            z.write(osp.join(task2_dir, f"Task2_{c}.txt"), arcname=f"Task2_{c}.txt")
    return zip_path


def read_task2(task2_dir, classes=DOTA_CLASSES):
    """Inverse of write_task2: {image_stem: (boxes, scores, labels)}."""
    acc = {}
    for lab, c in enumerate(classes):
        p = osp.join(task2_dir, f"Task2_{c}.txt")
        if not osp.isfile(p):
            continue
        with open(p) as f:
            for line in f:
                t = line.split()
                if len(t) == 6:
                    acc.setdefault(t[0], []).append((lab, float(t[1]), *map(float, t[2:])))
    out = {}
    for stem, rows in acc.items():
        a = np.array(rows, np.float64)
        out[stem] = (a[:, 2:6].astype(np.float32), a[:, 1].astype(np.float32), a[:, 0].astype(np.int64))
    return out


# ----------------------------------------------------------------------------- ground truth
def read_dota_labels(label_dir, classes=DOTA_CLASSES):
    """{image_stem: (boxes[N,4] xyxy, labels[N], difficult[N] bool)} from DOTA labelTxt files.
    Horizontal box = min/max of the polygon corners (how Task 2 ground truth is made)."""
    gt = {}
    for fn in sorted(os.listdir(label_dir)):
        if not fn.endswith(".txt"):
            continue
        boxes, labels, diff = [], [], []
        with open(osp.join(label_dir, fn), encoding="utf-8", errors="ignore") as f:
            for line in f:
                p = line.split()
                if len(p) < 9 or p[8] not in classes:
                    continue  # imagesource: / gsd: header lines, unknown classes
                try:
                    xy = list(map(float, p[:8]))
                except ValueError:
                    continue
                xs, ys = xy[0::2], xy[1::2]
                boxes.append((min(xs), min(ys), max(xs), max(ys)))
                labels.append(classes.index(p[8]))
                diff.append(len(p) > 9 and p[9].strip() == "1")
        gt[osp.splitext(fn)[0]] = (np.array(boxes, np.float32).reshape(-1, 4), np.array(labels, np.int64),
                                   np.array(diff, bool))
    return gt


def list_images(img_dir):
    """{image_stem: path} for the original (untiled) images."""
    return {osp.splitext(f)[0]: osp.join(img_dir, f) for f in sorted(os.listdir(img_dir))
            if f.lower().endswith(IMG_EXTS)}


# ----------------------------------------------------------------------------- devkit-style AP
def voc_ap(rec, prec, use_07_metric=True):
    if len(rec) == 0:
        return 0.0
    if use_07_metric:  # 11-point interpolation
        return float(sum((np.max(prec[rec >= t]) if np.any(rec >= t) else 0.0) for t in np.arange(0, 1.1, 0.1)) / 11)
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    i = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]))


def _iou_plus1(a, b):
    """IoU of every box in a against every box in b, +1 pixel convention (devkit voc_eval)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float64)
    a, b = a.astype(np.float64), b.astype(np.float64)
    iw = np.maximum(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]) + 1, 0)
    ih = np.maximum(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]) + 1, 0)
    inter = iw * ih
    aa = (a[:, 2] - a[:, 0] + 1) * (a[:, 3] - a[:, 1] + 1)
    bb = (b[:, 2] - b[:, 0] + 1) * (b[:, 3] - b[:, 1] + 1)
    return inter / (aa[:, None] + bb[None, :] - inter)


def dota_hbb_eval(merged, gt, classes=DOTA_CLASSES, iou_thrs=IOU_THRS, score_thr=0.3):
    """Score merged predictions against full-image GT. Images in gt with no predictions count as
    all-missed; predictions on images not in gt are ignored (as the devkit, which loops over the
    image set). Returns a json-able dict (APs in %)."""
    k = len(classes)
    npos = np.zeros(k, np.int64)
    # per class, per IoU threshold: scores and tp / fp flags of every counted detection
    rec_s = [[] for _ in range(k)]
    rec_tp = [[[] for _ in iou_thrs] for _ in range(k)]
    rec_fp = [[[] for _ in iou_thrs] for _ in range(k)]
    for stem, (gb, gl, gd) in gt.items():
        for c in gl[~gd]:
            npos[c] += 1
        pb, ps, pl = merged.get(stem, (np.zeros((0, 4)), np.zeros(0), np.zeros(0, np.int64)))
        for c in np.unique(pl):
            m = pl == c
            b, s = pb[m], ps[m]
            order = np.argsort(-s, kind="stable")
            b, s = b[order], s[order]
            g = gl == c
            ov = _iou_plus1(b, gb[g])
            jmax = ov.argmax(1) if ov.shape[1] else np.zeros(len(b), np.int64)
            omax = ov.max(1) if ov.shape[1] else np.zeros(len(b))
            dif = gd[g]
            rec_s[c].append(s)
            for ti, t in enumerate(iou_thrs):
                used = np.zeros(ov.shape[1], bool)
                tp = np.zeros(len(b), bool)
                fp = np.zeros(len(b), bool)
                for d in range(len(b)):
                    if omax[d] > t:
                        j = jmax[d]
                        if dif[j]:
                            continue  # neither TP nor FP
                        if not used[j]:
                            tp[d] = used[j] = True
                        else:
                            fp[d] = True
                    else:
                        fp[d] = True
                rec_tp[c][ti].append(tp)
                rec_fp[c][ti].append(fp)

    per_class, curves = {}, {}
    ap07 = np.zeros((k, len(iou_thrs)))
    apall = np.zeros((k, len(iou_thrs)))
    for c in range(k):
        s = np.concatenate(rec_s[c]) if rec_s[c] else np.zeros(0)
        order = np.argsort(-s, kind="stable")
        for ti in range(len(iou_thrs)):
            tp = (np.concatenate(rec_tp[c][ti]) if rec_tp[c][ti] else np.zeros(0, bool))[order]
            fp = (np.concatenate(rec_fp[c][ti]) if rec_fp[c][ti] else np.zeros(0, bool))[order]
            ctp, cfp = np.cumsum(tp), np.cumsum(fp)
            rec = ctp / max(npos[c], 1)
            prec = ctp / np.maximum(ctp + cfp, np.finfo(np.float64).eps)
            ap07[c, ti] = voc_ap(rec, prec, True)
            apall[c, ti] = voc_ap(rec, prec, False)
            if ti == 0:
                op = s[order] >= score_thr
                n_tp, n_fp = int(tp[op].sum()), int(fp[op].sum())
                sub = np.linspace(0, len(rec) - 1, min(len(rec), 400)).astype(int) if len(rec) else []
                curves[classes[c]] = dict(recall=[round(float(rec[i]), 4) for i in sub],
                                          precision=[round(float(prec[i]), 4) for i in sub])
                per_class[classes[c]] = dict(
                    ap50_voc07=round(100 * ap07[c, 0], 2), ap50=round(100 * apall[c, 0], 2),
                    gt=int(npos[c]), detections=int(len(s)), tp=n_tp, fp=n_fp,
                    precision=round(100 * n_tp / max(n_tp + n_fp, 1), 2),
                    recall=round(100 * n_tp / max(npos[c], 1), 2))
    valid = npos > 0
    i75 = list(iou_thrs).index(0.75) if 0.75 in iou_thrs else None
    for c in range(k):
        per_class[classes[c]]["ap75_voc07"] = round(100 * ap07[c, i75], 2) if i75 is not None else None
        per_class[classes[c]]["ap50_95"] = round(100 * apall[c].mean(), 2)
    tp_all = sum(v["tp"] for v in per_class.values())
    fp_all = sum(v["fp"] for v in per_class.values())
    p, r = 100 * tp_all / max(tp_all + fp_all, 1), 100 * tp_all / max(int(npos.sum()), 1)
    return dict(
        mAP50_voc07=round(100 * float(ap07[valid, 0].mean()), 2) if valid.any() else 0.0,
        mAP50=round(100 * float(apall[valid, 0].mean()), 2) if valid.any() else 0.0,
        mAP75_voc07=round(100 * float(ap07[valid, i75].mean()), 2) if valid.any() and i75 is not None else None,
        mAP50_95=round(100 * float(apall[valid].mean()), 2) if valid.any() else 0.0,
        ap_per_iou_voc07={f"{t:.2f}": round(100 * float(ap07[valid, i].mean()), 2) for i, t in enumerate(iou_thrs)},
        operating_point=dict(score_thr=score_thr, iou=0.5, precision=round(p, 2), recall=round(r, 2),
                             f1=round(2 * p * r / max(p + r, 1e-9), 2), tp=tp_all, fp=fp_all,
                             fn=int(npos.sum()) - tp_all),
        images=len(gt), gt=int(npos.sum()), difficult=int(sum(int(v[2].sum()) for v in gt.values())),
        detections=int(sum(len(merged.get(st, (0, []))[1]) for st in gt)),
        per_class=per_class, pr_curves=curves)


# ----------------------------------------------------------------------------- plots
def plot_dota(ev, out_dir, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(ev["per_class"])
    plots = {}
    fig, ax = plt.subplots(figsize=(12, 4.8))
    x = np.arange(len(names))
    a07 = [ev["per_class"][n]["ap50_voc07"] for n in names]
    aall = [ev["per_class"][n]["ap50"] for n in names]
    ax.bar(x - 0.2, a07, 0.4, label="AP50 (VOC07, devkit)", color="#3b6fb6")
    ax.bar(x + 0.2, aall, 0.4, label="AP50 (all-point)", color="#9fc3e6")
    ax.axhline(ev["mAP50_voc07"], color="#3b6fb6", ls="--", lw=1)
    ax.set_xticks(x, names, rotation=40, ha="right")
    ax.set_ylabel("AP (%)")
    ax.set_ylim(0, 100)
    ax.set_title(f"DOTA v1.0 {tag}: mAP50 {ev['mAP50_voc07']:.1f} (VOC07) / {ev['mAP50']:.1f} (all-point)")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    plots["per_class_ap"] = osp.join(out_dir, f"per_class_ap_{tag}.png")
    fig.savefig(plots["per_class_ap"], dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(3, 5, figsize=(16, 9.5), sharex=True, sharey=True)
    for ax, n in zip(axes.flat, names):
        cv = ev["pr_curves"][n]
        ax.plot(cv["recall"], cv["precision"], color="#3b6fb6")
        ax.set_title(f"{n} {ev['per_class'][n]['ap50']:.1f}", fontsize=9)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
    fig.supxlabel("recall")
    fig.supylabel("precision")
    fig.suptitle(f"DOTA v1.0 {tag}: precision-recall per class (IoU 0.5, full images)")
    fig.tight_layout()
    plots["pr_curves"] = osp.join(out_dir, f"pr_curves_{tag}.png")
    fig.savefig(plots["pr_curves"], dpi=110)
    plt.close(fig)
    return plots


def report_lines(ev, extra=()):
    L = ["=" * 92, "  DOTA v1.0 Task 2 (horizontal boxes), full images after merging tiles", "=" * 92,
         f"  mAP50 (VOC07 11-point, DOTA devkit) : {ev['mAP50_voc07']:.2f}",
         f"  mAP50 (all-point)                   : {ev['mAP50']:.2f}",
         f"  mAP75 (VOC07)                       : {ev['mAP75_voc07']:.2f}",
         f"  mAP50:95 (all-point)                : {ev['mAP50_95']:.2f}",
         f"  images {ev['images']} | GT {ev['gt']} (+{ev['difficult']} difficult, ignored) | "
         f"detections {ev['detections']}"]
    op = ev["operating_point"]
    L.append(f"  @score {op['score_thr']:.2f}, IoU 0.5: P {op['precision']:.1f} R {op['recall']:.1f} "
             f"F1 {op['f1']:.1f} (TP {op['tp']}, FP {op['fp']}, FN {op['fn']})")
    L += list(extra)
    L.append("-" * 92)
    L.append(f"  {'class':<20}{'AP50 07':>9}{'AP50':>8}{'AP75 07':>9}{'AP50:95':>9}{'GT':>7}{'dets':>9}{'P@thr':>8}{'R@thr':>8}")
    for n, v in ev["per_class"].items():
        L.append(f"  {n:<20}{v['ap50_voc07']:>9.1f}{v['ap50']:>8.1f}{v['ap75_voc07']:>9.1f}{v['ap50_95']:>9.1f}"
                 f"{v['gt']:>7}{v['detections']:>9}{v['precision']:>8.1f}{v['recall']:>8.1f}")
    L.append("=" * 92)
    return L
