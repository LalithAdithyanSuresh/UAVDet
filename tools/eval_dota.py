"""Evaluate a UAVDet checkpoint on DOTA v1.0 the way the official server does (Task 2, horizontal boxes).

    val : inference on the 1024 px val tiles, tiles merged back onto the 458 full images, then
          devkit-style mAP50 per class against the original labels (+ extras), live ntfy progress.
    test: inference on the 937 test images' tiles, merged, written as the Task 2 submission zip
          (Task2_<class>.txt x 15) to upload to the DOTA evaluation server. No labels, so no score here.

Usually started by `launch_train.py --dataset dota1.0 --eval-split val|test`, which prepares the
tiles and forwards the progress lines to ntfy. Standalone:

    python tools/eval_dota.py --config configs/uavdet/uavdet_fast_multigpu_dota.py \\
        --work-dir work_dirs/uavdet_fast_multigpu_dota --split val \\
        --raw-images datasets/DOTAv1/DOTAv1/images/val --raw-labels datasets/DOTAv1/DOTAv1/labels/val_original

Outputs in <work_dir>/deep_evaluation/dota_<split>/: predictions_<split>.pkl (tiles), task2_<split>/,
Task2_submission_<split>.zip, dota_<split>_report.{json,txt}, plots and a full-image gallery.
"""
import argparse
import json
import os
import os.path as osp
import sys
import time
import warnings

os.environ.setdefault("PYTHONWARNINGS", "ignore")
warnings.filterwarnings("ignore")

import numpy as np

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
import dota_eval_utils as D  # noqa: E402
import eval_extras  # noqa: E402


def torch_nms_fn():
    """Per-class NMS with torchvision if it is there (much faster on 10k+ boxes), else None."""
    try:
        import torch
        from torchvision.ops import batched_nms
    except ImportError:
        return None

    def fn(b, s, l, thr):
        # torchvision has no +1 pixel convention; the difference is negligible at DOTA object sizes
        return batched_nms(torch.from_numpy(b).float(), torch.from_numpy(s).float(),
                           torch.from_numpy(l), float(thr)).numpy()
    return fn


def run_inference(args, save_dir, pkl_path, ann_file, img_dir, n_tiles):
    import torch
    _orig = torch.load

    def _compat(*a, **k):
        if k.get("weights_only") is None:
            k["weights_only"] = False
        return _orig(*a, **k)
    torch.load = _compat

    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    from mmengine.runner import Runner
    from pycocotools.coco import COCO
    from mmdet.utils import register_all_modules

    cfg = Config.fromfile(args.config)
    init_default_scope(cfg.get("default_scope", "mmdet"))
    register_all_modules(init_default_scope=True)
    cfg.load_from = args.checkpoint
    cfg.work_dir = save_dir
    is_density_head = "Density" in str(cfg.model.get("bbox_head", {}).get("type", ""))
    if args.density_mul and not is_density_head:
        raise SystemExit("--density-mul needs a density head; this model has none")
    if not args.density_mul and is_density_head:  # plain heads (e.g. RTMDet baseline) have no such option
        cfg.model.bbox_head.use_density_at_test = False
    root = args.tiles_root.rstrip("/") + "/"
    cfg.test_dataloader.batch_size = args.batch_size
    if args.workers is not None:  # small /dev/shm: fewer (or no) worker processes
        cfg.test_dataloader.num_workers = args.workers
        cfg.test_dataloader.persistent_workers = args.workers > 0
    cfg.test_dataloader.dataset.data_root = root
    cfg.test_dataloader.dataset.ann_file = f"annotations/instances_{args.split}.json"
    cfg.test_dataloader.dataset.data_prefix = dict(img=f"{args.split}/")
    cfg.test_dataloader.dataset.test_mode = True
    cfg.test_evaluator = [dict(type="DumpDetResults", out_file_path=pkl_path)]

    print("=" * 80)
    print(f"[DOTAEval] DOTA v1.0 {args.split}: {n_tiles} tiles from {root}")
    print(f"           Checkpoint : {args.checkpoint}")
    print(f"           Score      : {'class score x density map' if args.density_mul else 'plain class score'}")
    print("=" * 80, flush=True)
    runner = Runner.from_cfg(cfg)
    params = sum(p.numel() for p in runner.model.parameters()) / 1e6
    print(f"[Model Complexity] Total Parameters: {params:.2f}M", flush=True)
    if args.progress_every or args.images_every:
        gt_live = eval_extras.GroundTruth(COCO(ann_file))
        runner.register_hook(eval_extras.EvalProgressHook(
            gt_live, img_dir, save_dir, total=n_tiles, every=args.progress_every,
            images_every=args.images_every, score_thr=args.score_thr, tag=f"dota_{args.split}",
            has_gt=args.split == "val", unit="tiles"), priority="LOWEST")
    runner.test()
    speed = None
    try:
        speed = eval_extras.benchmark_speed(runner)
        if speed:
            print(f"[DOTAEval] Speed: {speed['ms_per_img']:.2f} ms/tile, {speed['fps']:.1f} tiles/s "
                  f"(batch {speed['batch']}), peak GPU memory {speed['peak_mem_gb']:.2f} GB", flush=True)
    except Exception as e:  # noqa: BLE001 - speed is a bonus
        print(f"[DOTAEval] Speed benchmark skipped: {e}")
    return params, speed


def load_tiles(pkl_path):
    import pickle
    with open(pkl_path, "rb") as f:
        res = pickle.load(f)
    for r in res:
        b, s, l, _, ip = eval_extras.preds_of(r)
        yield ip, b, s, l


def gallery(merged, gt, images, out_dir, tag, score_thr, n):
    """Draw n full images with merged boxes (vs GT on val), plus a grid."""
    stems = [s for s in sorted(images) if s in merged or (gt and s in gt)]
    if not stems or n <= 0:
        return None
    key = (lambda s: -int((~gt[s][2]).sum())) if gt else (lambda s: -int((merged.get(s, (0, np.zeros(0)))[1] >= score_thr).sum()))
    pick = sorted(stems, key=key)[:max(1, n // 4)]
    for i in np.linspace(0, len(stems) - 1, n).astype(int):
        if len(pick) >= n:
            break
        if stems[i] not in pick:
            pick.append(stems[i])
    paths = []
    for s in pick:
        pb, ps, pl = merged.get(s, (np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64)))
        if gt:
            gb, gl, gd = gt[s]
            gb, gl = gb[~gd], gl[~gd]
        else:
            gb, gl = None, None
        p = eval_extras.draw_detections(images[s], pb, ps, pl, gb, gl, list(D.DOTA_CLASSES),
                                        osp.join(out_dir, f"{s}.jpg"), score_thr,
                                        header=[f"DOTA v1.0 {tag} | {s} (full image, tiles merged)"])
        if p:
            paths.append(p)
    return eval_extras.save_grid(paths, osp.join(out_dir, f"gallery_{tag}.jpg")) if paths else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/uavdet/uavdet_fast_multigpu_dota.py")
    ap.add_argument("--work-dir", default="work_dirs/uavdet_fast_multigpu_dota")
    ap.add_argument("--checkpoint", default=None, help="default: the latest checkpoint in --work-dir")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--tiles-root", default="data/dota1.0", help="has <split>/ and annotations/instances_<split>.json")
    ap.add_argument("--raw-images", required=True, help="original (untiled) images of the split")
    ap.add_argument("--raw-labels", default=None, help="original DOTA labelTxt files (val only)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=None, help="DataLoader workers (0 = load in the main process)")
    ap.add_argument("--merge-nms", type=float, default=0.3, help="IoU of the per-class NMS that merges tiles")
    ap.add_argument("--min-score", type=float, default=0.001, help="lowest score kept in merge and submission")
    ap.add_argument("--score-thr", type=float, default=0.3, help="operating point for P/R/F1 and the images")
    ap.add_argument("--density-mul", action="store_true", help="multiply the density map into the score")
    ap.add_argument("--progress-every", type=int, default=10)
    ap.add_argument("--images-every", type=int, default=500)
    ap.add_argument("--gallery", type=int, default=12)
    ap.add_argument("--no-zip", action="store_true", help="test: don't pack all images + boxes + metrics into a zip")
    ap.add_argument("--zip-results", action="store_true", help="val: also pack the results zip")
    ap.add_argument("--from-pkl", action="store_true", help="reuse saved tile predictions, skip inference")
    args = ap.parse_args()
    if args.split == "val" and not args.raw_labels:
        ap.error("--split val needs --raw-labels (the original DOTA val labelTxt files)")

    args.checkpoint = args.checkpoint or eval_extras.latest_checkpoint(args.work_dir)
    if not args.checkpoint or not osp.isfile(args.checkpoint):
        raise FileNotFoundError(f"No checkpoint: pass --checkpoint or a --work-dir with *.pth ({args.work_dir})")
    tag = f"dota_{args.split}"
    save_dir = osp.join(args.work_dir, "deep_evaluation", tag)
    os.makedirs(save_dir, exist_ok=True)
    pkl_path = osp.join(save_dir, f"predictions_{args.split}.pkl")
    ann_file = osp.join(args.tiles_root, "annotations", f"instances_{args.split}.json")
    img_dir = osp.join(args.tiles_root, args.split)
    with open(ann_file) as f:
        n_tiles = len(json.load(f)["images"])
    images = D.list_images(args.raw_images)
    t0 = time.time()

    params, speed = None, None
    if not (args.from_pkl and osp.isfile(pkl_path)):
        params, speed = run_inference(args, save_dir, pkl_path, ann_file, img_dir, n_tiles)
    print(f"[DOTAEval] Merging {n_tiles} tiles onto {len(images)} images (per-class NMS IoU {args.merge_nms})...",
          flush=True)
    merged = D.merge_tiles(load_tiles(pkl_path), args.merge_nms, args.min_score, torch_nms_fn())
    task2_dir = osp.join(save_dir, f"task2_{args.split}")
    _, n_det = D.write_task2(merged, task2_dir)
    zip_path = D.zip_task2(task2_dir, osp.join(save_dir, f"Task2_submission_{args.split}.zip"))
    print(f"[DOTAEval] Task 2 files: {task2_dir} ({n_det} boxes) -> {zip_path} "
          f"({osp.getsize(zip_path) / 1e6:.1f} MB)", flush=True)
    missing = sorted(set(images) - set(merged))

    rep = dict(split=args.split, checkpoint=args.checkpoint, params_m=params, tiles=n_tiles, images=len(images),
               images_without_detections=len(missing), detections=n_det, merge_nms=args.merge_nms,
               min_score=args.min_score, density_mul=args.density_mul, task2_dir=task2_dir,
               submission_zip=zip_path, submission_zip_mb=round(osp.getsize(zip_path) / 1e6, 2), speed=speed,
               protocol="DOTA v1.0 Task 2 (HBB): tiles merged to full images, VOC07 AP50 per class "
                        "(devkit dota_evaluation_task2.py rules)")
    gt = None
    if args.split == "val":
        gt = D.read_dota_labels(args.raw_labels)
        # score the submission files themselves, so what is evaluated is exactly what would be uploaded
        ev = D.dota_hbb_eval(D.read_task2(task2_dir), gt, score_thr=args.score_thr)
        rep.update({k: v for k, v in ev.items() if k != "pr_curves"})
        rep["plots"] = D.plot_dota(ev, save_dir, tag)
    else:
        rep["plots"] = {}
    g = gallery(merged, gt, images, osp.join(save_dir, f"detections_{tag}"), tag, args.score_thr, args.gallery)
    if g:
        rep["plots"]["gallery"] = g

    extra = [f"  checkpoint {args.checkpoint}", f"  tiles {n_tiles} -> images {len(images)}, merge NMS {args.merge_nms}, "
             f"min score {args.min_score}", f"  submission: {zip_path} ({rep['submission_zip_mb']} MB, {n_det} boxes)"]
    if speed:
        extra.append(f"  speed {speed['ms_per_img']:.1f} ms/tile ({speed['fps']:.1f} tiles/s, batch {speed['batch']}), "
                     f"peak {speed['peak_mem_gb']:.2f} GB")
    if args.split == "val":
        lines = D.report_lines(ev, extra)
    else:
        lines = ["=" * 92, "  DOTA v1.0 test: Task 2 submission written (no public labels, so no score here)",
                 *extra, f"  images without any detection: {len(missing)}",
                 "  Upload the zip to the DOTA evaluation server, DOTA-v1.0, Task 2 (horizontal boxes).", "=" * 92]
    print("\n".join(lines), flush=True)
    with open(osp.join(save_dir, f"{tag}_report.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(osp.join(save_dir, f"{tag}_report.json"), "w") as f:
        json.dump(rep, f, indent=2, default=float)
    if (args.split == "test" and not args.no_zip) or args.zip_results:
        all_dir = osp.join(save_dir, f"all_images_{tag}")
        jobs = []
        for st, ip in images.items():
            pb, ps, pl = merged.get(st, (np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64)))
            gb = gl = None
            if gt and st in gt:
                gb, gl, gd = gt[st]
                gb, gl = gb[~gd], gl[~gd]
            jobs.append((ip, pb, ps, pl, gb, gl, list(D.DOTA_CLASSES), osp.join(all_dir, f"{st}.jpg"),
                         [f"DOTA v1.0 {args.split} | {st} (full image, tiles merged)"], 1600))
        print(f"[DOTAEval] Drawing all {len(jobs)} full images with boxes into {all_dir} ...", flush=True)
        n_drawn = len(eval_extras.draw_all(jobs))
        entries = [(all_dir, "images_with_boxes"), (task2_dir, "predictions_task2_txt"), (zip_path, osp.basename(zip_path)),
                   (osp.join(save_dir, f"{tag}_report.txt"), f"metrics_{tag}.txt"),
                   (osp.join(save_dir, f"{tag}_report.json"), f"metrics_{tag}.json")]
        entries += [(v, "plots/" + osp.basename(v)) for v in rep["plots"].values() if v]
        rz, n = eval_extras.zip_results(osp.join(save_dir, f"results_{tag}.zip"), entries)
        rep["results_zip"], rep["results_zip_mb"], rep["images_drawn"] = rz, round(osp.getsize(rz) / 1e6, 1), n_drawn
        with open(osp.join(save_dir, f"{tag}_report.json"), "w") as f:
            json.dump(rep, f, indent=2, default=float)
        print(f"[DOTAEval] Results zip: {rz} ({n} files, {rep['results_zip_mb']} MB)", flush=True)
    print(f"[DOTAEval] Report: {osp.join(save_dir, tag + '_report.json')} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
