"""Qualitative comparison figure for the paper: GT | UAVDet | BASS-Det | gate map s | density map M.

Runs both detectors on the same VisDrone images and writes one figure (PDF + PNG) plus a JSON
with the per-image counts the caption and text can quote. Images are chosen by a fixed rule,
not by result: the most crowded images of the split (the N with the most labelled objects,
spread over the top 4N), and each panel is zoomed onto the most crowded window of the image.

    python tools/qualitative_figure.py \
        --ours-config configs/uavdet/uavdet_fast_multigpu_visdrone.py --ours-ckpt <our epoch_200.pth> \
        --base-ckpt <UAVDet epoch_200.pth> --out-dir paper_figures

Colours: green = correct (IoU >= 0.5, same class), red = false positive, orange = missed object.
The gate map is the boundary strength s of the stride-8 BG-Scan; the density map M is the
stride-4 density head output. Both are cropped to the valid (unpadded) area and resized to the image.
"""
import argparse
import json
import math
import os
import os.path as osp
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from eval_extras import COL_FN, COL_FP, COL_TP, match  # noqa: E402

COL_GT = (60, 200, 60)


# --------------------------------------------------------------------- pure helpers (testable)
def load_gt(ann_file):
    """{img_id: dict(file, boxes xyxy, labels 0..K-1)}, class names. Crowd/ignored boxes are dropped."""
    with open(ann_file) as f:
        coco = json.load(f)
    cats = sorted(coco["categories"], key=lambda c: c["id"])
    cat_idx = {c["id"]: i for i, c in enumerate(cats)}
    imgs = {im["id"]: dict(file=im["file_name"], w=im["width"], h=im["height"], boxes=[], labels=[])
            for im in coco["images"]}
    for a in coco["annotations"]:
        if a.get("iscrowd", 0) or a.get("ignore", 0):
            continue
        x, y, w, h = a["bbox"]
        if w <= 0 or h <= 0:
            continue
        imgs[a["image_id"]]["boxes"].append([x, y, x + w, y + h])
        imgs[a["image_id"]]["labels"].append(cat_idx[a["category_id"]])
    for im in imgs.values():
        im["boxes"] = np.asarray(im["boxes"], np.float32).reshape(-1, 4)
        im["labels"] = np.asarray(im["labels"], np.int64)
    return imgs, [c["name"] for c in cats]


def pick_images(gt, n, image_ids=None):
    """The n most crowded images, spread evenly over the top 4n (fixed rule, independent of results)."""
    if image_ids:
        return [i for i in image_ids if i in gt]
    ranked = sorted(gt, key=lambda i: (-len(gt[i]["boxes"]), i))[:4 * n]
    if len(ranked) <= n:
        return ranked
    step = len(ranked) / n
    return [ranked[int(k * step)] for k in range(n)]


def densest_window(boxes, w, h, frac):
    """(x0, y0, x1, y1) window of size frac*w x frac*h (keeping the aspect) holding the most box centres."""
    if frac >= 1.0 or len(boxes) == 0:
        return 0, 0, w, h
    cw, ch = int(w * frac), int(h * frac)
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    best, best_xy = -1, (0, 0)
    sx, sy = max(1, (w - cw) // 16), max(1, (h - ch) // 16)
    for y0 in range(0, max(1, h - ch + 1), sy):
        for x0 in range(0, max(1, w - cw + 1), sx):
            k = int(((cx >= x0) & (cx < x0 + cw) & (cy >= y0) & (cy < y0 + ch)).sum())
            if k > best:
                best, best_xy = k, (x0, y0)
    x0, y0 = best_xy
    return x0, y0, x0 + cw, y0 + ch


def map_to_image(m, img_shape, ori_shape, stride):
    """Crop a (H', W') feature map to the unpadded area of the resized input, resize to the original image."""
    h, w = img_shape
    vh, vw = max(1, math.ceil(h / stride)), max(1, math.ceil(w / stride))
    m = np.asarray(m, np.float32)[:vh, :vw]
    lo, hi = float(m.min()), float(m.max())
    m = (m - lo) / (hi - lo) if hi > lo else np.zeros_like(m)
    im = Image.fromarray((m * 255).astype(np.uint8)).resize((ori_shape[1], ori_shape[0]), Image.BILINEAR)
    return np.asarray(im, np.float32) / 255.0


def draw_boxes(img, gb, gl, pb=None, ps=None, pl=None, score_thr=0.3, lw=2):
    """Draw on a PIL image. pb None: ground truth only. Returns counts dict."""
    d = ImageDraw.Draw(img)
    if pb is None:
        for b in gb:
            d.rectangle(b.tolist(), outline=COL_GT, width=lw)
        return dict(gt=int(len(gb)))
    keep = ps >= score_thr
    pb, ps, pl = pb[keep], ps[keep], pl[keep]
    tp, hit = match(pb, ps, pl, gb, gl, 0.5)
    for b, h in zip(gb, hit):
        if not h:
            d.rectangle(b.tolist(), outline=COL_FN, width=lw)
    for b, t in zip(pb, tp):
        d.rectangle(b.tolist(), outline=COL_TP if t else COL_FP, width=lw)
    return dict(gt=int(len(gb)), dets=int(len(pb)), tp=int(tp.sum()), fp=int((~tp).sum()), missed=int((~hit).sum()))


def heat_overlay(img, m, cmap="magma", alpha=0.6):
    import matplotlib
    gray = np.asarray(img.convert("L"), np.float32)[..., None].repeat(3, 2) / 255.0
    col = matplotlib.colormaps[cmap](m)[..., :3]
    out = (1 - alpha) * gray + alpha * col
    return Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))


def compose(rows, out_path, col_titles, width_in=7.16):
    """rows: list of lists of PIL images (same aspect per row). Writes PDF and PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nr, nc = len(rows), len(rows[0])
    asp = rows[0][0].height / rows[0][0].width
    cell_w = width_in / nc
    fig, axes = plt.subplots(nr, nc, figsize=(width_in, cell_w * asp * nr + 0.22), squeeze=False)
    for r, row in enumerate(rows):
        for c, im in enumerate(row):
            ax = axes[r][c]
            ax.imshow(im)
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_linewidth(0.4)
            if r == 0:
                ax.set_title(col_titles[c], fontsize=7, pad=2)
    plt.subplots_adjust(left=0.003, right=0.997, top=1 - 0.22 / fig.get_figheight(), bottom=0.003,
                        wspace=0.02, hspace=0.03)
    os.makedirs(osp.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path + ".pdf", dpi=300)
    fig.savefig(out_path + ".png", dpi=200)
    plt.close(fig)
    return out_path + ".pdf", out_path + ".png"


# --------------------------------------------------------------------- model side
def build(config, ckpt, device, cfg_options=None):
    from mmengine.config import Config
    from mmdet.apis import init_detector
    cfg = Config.fromfile(config)
    if cfg_options:
        cfg.merge_from_dict(cfg_options)
    return init_detector(cfg, ckpt, device=device)


def ckpt_has(ckpt, prefix):
    import torch
    sd = torch.load(ckpt, map_location="cpu")
    sd = sd.get("state_dict", sd)
    return any(k.startswith(prefix) for k in sd)


def predict(model, img_path):
    from mmdet.apis import inference_detector
    r = inference_detector(model, img_path)
    p = r.pred_instances
    return (p.bboxes.cpu().numpy(), p.scores.cpu().numpy(), p.labels.cpu().numpy(),
            tuple(r.metainfo["img_shape"][:2]), tuple(r.metainfo["ori_shape"][:2]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ours-config", default="configs/uavdet/uavdet_fast_multigpu_visdrone.py")
    ap.add_argument("--ours-ckpt", required=True)
    ap.add_argument("--base-config", default="configs/uavdet/uavdet-200e_visdrone.py")
    ap.add_argument("--base-ckpt", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--data-root", default="data/coco")
    ap.add_argument("--n", type=int, default=3, help="rows (images)")
    ap.add_argument("--image-ids", type=int, nargs="*", default=None, help="use these image ids instead of the rule")
    ap.add_argument("--crop", type=float, default=0.45, help="zoom window as a fraction of the image (1 = full)")
    ap.add_argument("--score-thr", type=float, default=0.3)
    ap.add_argument("--gate-level", type=int, default=0, help="0 = stride-8 BG-Scan")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-dir", default="paper_figures")
    args = ap.parse_args()

    import torch
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    sp = "test2017" if args.split == "test" else "val2017"
    gt, names = load_gt(osp.join(args.data_root, "annotations", f"instances_{sp}.json"))
    ids = pick_images(gt, args.n, args.image_ids)

    base_opts = None
    if not ckpt_has(args.base_ckpt, "neck.scale_ssm"):
        base_opts = {"model.neck.use_scale_scan": False}  # original UAVDet neck: no scale-axis scan
    print(f"[qual] device {device}; images {ids}; baseline options {base_opts}", flush=True)
    base = build(args.base_config, args.base_ckpt, device, base_opts)
    ours = build(args.ours_config, args.ours_ckpt, device, {"model.bbox_head.use_density_at_test": False})

    rows, stats = [], []
    for i in ids:
        g = gt[i]
        path = osp.join(args.data_root, sp, g["file"])
        bb, bs, bl, _, _ = predict(base, path)
        ob, os_, ol, img_shape, ori_shape = predict(ours, path)
        gate = ours.backbone.last_boundary_strengths[args.gate_level][0, 0].cpu().numpy()
        dens = ours.bbox_head.last_density_maps[0][0, 0].cpu().numpy()
        gate_stride = 8 * 2 ** args.gate_level
        img = Image.open(path).convert("RGB")
        lw = max(2, round(img.width / 640))
        panels = [img.copy(), img.copy(), img.copy()]
        s_gt = draw_boxes(panels[0], g["boxes"], g["labels"], lw=lw)
        s_b = draw_boxes(panels[1], g["boxes"], g["labels"], bb, bs, bl, args.score_thr, lw)
        s_o = draw_boxes(panels[2], g["boxes"], g["labels"], ob, os_, ol, args.score_thr, lw)
        panels.append(heat_overlay(img, map_to_image(gate, img_shape, ori_shape, gate_stride)))
        panels.append(heat_overlay(img, map_to_image(dens, img_shape, ori_shape, 4), cmap="viridis"))
        win = densest_window(g["boxes"], img.width, img.height, args.crop)
        rows.append([p.crop(win) for p in panels])
        stats.append(dict(image_id=i, file=g["file"], crop_xyxy=list(map(int, win)), gt=s_gt["gt"],
                          uavdet=s_b, ours=s_o))
        print(f"[qual] {g['file']}: GT {s_gt['gt']} | UAVDet TP {s_b['tp']} FP {s_b['fp']} missed {s_b['missed']}"
              f" | ours TP {s_o['tp']} FP {s_o['fp']} missed {s_o['missed']}", flush=True)

    titles = ["Ground truth", "UAVDet", "BASS-Det (ours)", f"Gate $s$ (stride {8 * 2 ** args.gate_level})",
              "Density $\\mathbf{M}$"]
    pdf, png = compose(rows, osp.join(args.out_dir, "fig_qualitative"), titles)
    meta = dict(split=args.split, score_thr=args.score_thr, iou=0.5, crop=args.crop,
                selection="the most crowded images (most labelled objects), spread over the top 4N" if not args.image_ids
                else "user-given image ids", ours_ckpt=args.ours_ckpt, base_ckpt=args.base_ckpt,
                counts_are_for="the whole image, at score >= score_thr", images=stats)
    with open(osp.join(args.out_dir, "fig_qualitative.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[qual] wrote {pdf}, {png} and fig_qualitative.json", flush=True)


if __name__ == "__main__":
    main()
