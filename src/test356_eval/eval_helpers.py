"""Standalone COCO maxDets=300 and greedy box-geometry evaluation helpers."""
from __future__ import annotations

from collections import defaultdict
import contextlib
import copy
import io
import math

import numpy as np

NAMES = ("roya", "coco", "minador")


def coco_score(gt: dict, predictions: list[dict]) -> dict:
    """Compute exact pycocotools metrics at maxDets=[1, 10, 300] overall and per class."""
    gt = copy.deepcopy(gt)
    predictions = copy.deepcopy(predictions)
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = gt
        coco.createIndex()
        if predictions:
            dt = coco.loadRes(predictions)
        else:
            dt = COCO()
            dt.dataset = {**gt, "annotations": []}
            dt.createIndex()
        evaluator = COCOeval(coco, dt, "bbox")
        evaluator.params.maxDets = [1, 10, 300]
        evaluator.params.imgIds = [image["id"] for image in gt["images"]]
        evaluator.params.catIds = [0, 1, 2]
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()

    precision = evaluator.eval["precision"]
    iou_thrs = evaluator.params.iouThrs
    stats12 = [float(x) for x in evaluator.stats.tolist()]

    def mean_valid(values):
        values = values[values >= 0]
        return float(values.mean()) if values.size else None

    def at_thr(arr, thr: float):
        return mean_valid(arr[np.isclose(iou_thrs, thr)])

    per_class = []
    for index, name in enumerate(NAMES):
        p = precision[:, :, index, 0, -1]
        p_small = precision[:, :, index, 1, -1]
        p_medium = precision[:, :, index, 2, -1]
        p_large = precision[:, :, index, 3, -1]
        per_class.append(
            {
                "id": index,
                "name": name,
                "AP50_95": mean_valid(p),
                "AP50": at_thr(p, 0.50),
                "AP75": at_thr(p, 0.75),
                "AP80": at_thr(p, 0.80),
                "AP85": at_thr(p, 0.85),
                "AP90": at_thr(p, 0.90),
                "AP_small": mean_valid(p_small),
                "AP_medium": mean_valid(p_medium),
                "AP_large": mean_valid(p_large),
            }
        )
    p_all = precision[:, :, :, 0, -1]
    return {
        "AP50_95": mean_valid(p_all),
        "AP50": at_thr(p_all, 0.50),
        "AP75": at_thr(p_all, 0.75),
        "AP80": at_thr(p_all, 0.80),
        "AP85": at_thr(p_all, 0.85),
        "AP90": at_thr(p_all, 0.90),
        "AP_small": mean_valid(precision[:, :, :, 1, -1]),
        "AP_medium": mean_valid(precision[:, :, :, 2, -1]),
        "AP_large": mean_valid(precision[:, :, :, 3, -1]),
        "all12_stats": stats12,
        "per_class": per_class,
        "maxDets": [1, 10, 300],
        "IoU_thresholds": [float(v) for v in iou_thrs],
        "recall_points": len(evaluator.params.recThrs),
        "images": len(gt["images"]),
        "boxes": len(gt["annotations"]),
        "metric": "pycocotools COCO precision tensor, area=all/s/m/l, maxDet=300",
    }


def size_bucket(area: float) -> str:
    if area < 32.0 * 32.0:
        return "small"
    if area < 96.0 * 96.0:
        return "medium"
    return "large"


def bbox_iou_xywh(b1, b2) -> float:
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    xa = max(x1, x2)
    ya = max(y1, y2)
    xb = min(x1 + w1, x2 + w2)
    yb = min(y1 + h1, y2 + h2)
    inter_w = max(0.0, xb - xa)
    inter_h = max(0.0, yb - ya)
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0
    union = w1 * h1 + w2 * h2 - inter
    return float(inter / union) if union > 0.0 else 0.0


def match_predictions_to_gt(gt_doc: dict, predictions: list[dict], score_thr: float = 0.25):
    """Greedy one-to-one same-class box matching (score >= score_thr, IoU >= 0.10)
    with cross-class confusion checked among unmatched GT boxes at IoU >= 0.50.
    """
    imgs = {im["id"]: im for im in gt_doc["images"]}
    gt_by_img_cls = defaultdict(list)
    all_gts = []
    for ann in gt_doc["annotations"]:
        gt_by_img_cls[(ann["image_id"], ann["category_id"])].append(ann)
        all_gts.append(ann)

    pred_by_img = defaultdict(list)
    pred_by_img_cls = defaultdict(list)
    for idx, p in enumerate(predictions):
        if p["score"] >= score_thr:
            p_copy = dict(p, pred_idx=idx)
            pred_by_img[p["image_id"]].append(p_copy)
            pred_by_img_cls[(p["image_id"], p["category_id"])].append(p_copy)

    gt_matches = {}
    used_preds_same_cls = set()

    for (img_id, cls_id), gts in gt_by_img_cls.items():
        preds = sorted(pred_by_img_cls.get((img_id, cls_id), []), key=lambda x: -x["score"])
        matched_gt_ids = set()
        for p in preds:
            best_iou = 0.0
            best_gt = None
            for g in gts:
                if g["id"] in matched_gt_ids:
                    continue
                iou = bbox_iou_xywh(g["bbox"], p["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_gt = g
            if best_gt is not None and best_iou >= 0.10:
                matched_gt_ids.add(best_gt["id"])
                used_preds_same_cls.add(p["pred_idx"])
                gx, gy, gw, gh = best_gt["bbox"]
                px, py, pw, ph = p["bbox"]
                gcx, gcy = gx + 0.5 * gw, gy + 0.5 * gh
                pcx, pcy = px + 0.5 * pw, py + 0.5 * ph
                norm_dx = abs(pcx - gcx) / max(gw, 1e-6)
                norm_dy = abs(pcy - gcy) / max(gh, 1e-6)
                norm_center_dist = math.hypot(norm_dx, norm_dy)
                w_ratio = pw / max(gw, 1e-6)
                h_ratio = ph / max(gh, 1e-6)
                area_ratio = (pw * ph) / max(gw * gh, 1e-6)
                status = (
                    "hit_75"
                    if best_iou >= 0.75
                    else ("band_50_75" if best_iou >= 0.50 else "low_iou_0_50")
                )
                gt_matches[best_gt["id"]] = {
                    "gt_id": best_gt["id"],
                    "image_id": img_id,
                    "file_name": imgs[img_id]["file_name"],
                    "category_id": cls_id,
                    "category_name": NAMES[cls_id],
                    "gt_bbox": best_gt["bbox"],
                    "gt_area": best_gt["area"],
                    "size_bucket": size_bucket(best_gt["area"]),
                    "matched": True,
                    "status": status,
                    "iou": best_iou,
                    "score": p["score"],
                    "pred_bbox": p["bbox"],
                    "norm_dx": norm_dx,
                    "norm_dy": norm_dy,
                    "norm_center_dist": norm_center_dist,
                    "w_ratio": w_ratio,
                    "h_ratio": h_ratio,
                    "area_ratio": area_ratio,
                    "abs_log_w_ratio": abs(math.log(max(w_ratio, 1e-6))),
                    "abs_log_h_ratio": abs(math.log(max(h_ratio, 1e-6))),
                    "cross_class_confused": False,
                    "confused_with_class": None,
                    "confused_iou": 0.0,
                    "confused_score": 0.0,
                }

    for g in all_gts:
        if g["id"] in gt_matches:
            continue
        img_id = g["image_id"]
        cls_id = g["category_id"]
        best_other_iou = 0.0
        best_other_pred = None
        for p in pred_by_img.get(img_id, []):
            if p["category_id"] == cls_id:
                continue
            iou = bbox_iou_xywh(g["bbox"], p["bbox"])
            if iou > best_other_iou:
                best_other_iou = iou
                best_other_pred = p
        cross_confused = best_other_pred is not None and best_other_iou >= 0.50
        gt_matches[g["id"]] = {
            "gt_id": g["id"],
            "image_id": img_id,
            "file_name": imgs[img_id]["file_name"],
            "category_id": cls_id,
            "category_name": NAMES[cls_id],
            "gt_bbox": g["bbox"],
            "gt_area": g["area"],
            "size_bucket": size_bucket(g["area"]),
            "matched": False,
            "status": "missed",
            "iou": 0.0,
            "score": 0.0,
            "pred_bbox": None,
            "norm_dx": None,
            "norm_dy": None,
            "norm_center_dist": None,
            "w_ratio": None,
            "h_ratio": None,
            "area_ratio": None,
            "abs_log_w_ratio": None,
            "abs_log_h_ratio": None,
            "cross_class_confused": cross_confused,
            "confused_with_class": NAMES[best_other_pred["category_id"]] if cross_confused else None,
            "confused_iou": best_other_iou if cross_confused else 0.0,
            "confused_score": best_other_pred["score"] if cross_confused else 0.0,
        }

    duplicate_fp = defaultdict(int)
    unmatched_fp = defaultdict(int)
    for (img_id, cls_id), preds in pred_by_img_cls.items():
        gts = gt_by_img_cls.get((img_id, cls_id), [])
        for p in preds:
            if p["pred_idx"] in used_preds_same_cls:
                continue
            max_iou = max([bbox_iou_xywh(g["bbox"], p["bbox"]) for g in gts], default=0.0)
            if max_iou >= 0.50:
                duplicate_fp[NAMES[cls_id]] += 1
            else:
                unmatched_fp[NAMES[cls_id]] += 1

    return gt_matches, dict(duplicate_fp), dict(unmatched_fp)


def summarize_box_matches(gt_matches: dict, duplicate_fp: dict, unmatched_fp: dict) -> dict:
    records = list(gt_matches.values())

    def group_stats(subset):
        n_total = len(subset)
        if n_total == 0:
            return {"total_gt": 0}
        hit_75 = [r for r in subset if r["status"] == "hit_75"]
        band_50_75 = [r for r in subset if r["status"] == "band_50_75"]
        low_iou = [r for r in subset if r["status"] == "low_iou_0_50"]
        missed = [r for r in subset if r["status"] == "missed"]
        confused = [r for r in subset if r["cross_class_confused"]]
        matched = [r for r in subset if r["matched"]]

        def geom(rows):
            if not rows:
                return None
            return {
                "count": len(rows),
                "mean_iou": float(np.mean([r["iou"] for r in rows])),
                "mean_score": float(np.mean([r["score"] for r in rows])),
                "mean_norm_dx": float(np.mean([r["norm_dx"] for r in rows])),
                "mean_norm_dy": float(np.mean([r["norm_dy"] for r in rows])),
                "mean_norm_center_dist": float(np.mean([r["norm_center_dist"] for r in rows])),
                "median_norm_center_dist": float(np.median([r["norm_center_dist"] for r in rows])),
                "mean_w_ratio": float(np.mean([r["w_ratio"] for r in rows])),
                "mean_h_ratio": float(np.mean([r["h_ratio"] for r in rows])),
                "mean_abs_log_w_ratio": float(np.mean([r["abs_log_w_ratio"] for r in rows])),
                "mean_abs_log_h_ratio": float(np.mean([r["abs_log_h_ratio"] for r in rows])),
            }

        return {
            "total_gt": n_total,
            "hit_75_count": len(hit_75),
            "hit_75_rate_pct": 100.0 * len(hit_75) / n_total,
            "band_50_75_count": len(band_50_75),
            "band_50_75_rate_pct": 100.0 * len(band_50_75) / n_total,
            "hit_50_count": len(hit_75) + len(band_50_75),
            "hit_50_rate_pct": 100.0 * (len(hit_75) + len(band_50_75)) / n_total,
            "low_iou_0_50_count": len(low_iou),
            "missed_count": len(missed),
            "missed_rate_pct": 100.0 * len(missed) / n_total,
            "cross_class_confused_count": len(confused),
            "geometry_all_matched": geom(matched),
            "geometry_hit_75": geom(hit_75),
            "geometry_band_50_75": geom(band_50_75),
        }

    by_class = {
        cls_name: group_stats([r for r in records if r["category_name"] == cls_name])
        for cls_name in NAMES
    }
    by_size = {
        sz: group_stats([r for r in records if r["size_bucket"] == sz])
        for sz in ("small", "medium", "large")
    }
    by_class_and_size = {
        cls_name: {
            sz: group_stats(
                [r for r in records if r["category_name"] == cls_name and r["size_bucket"] == sz]
            )
            for sz in ("small", "medium", "large")
        }
        for cls_name in NAMES
    }
    return {
        "overall": group_stats(records),
        "by_class": by_class,
        "by_size": by_size,
        "by_class_and_size": by_class_and_size,
        "duplicate_fp_by_class": duplicate_fp,
        "unmatched_fp_by_class": unmatched_fp,
    }
