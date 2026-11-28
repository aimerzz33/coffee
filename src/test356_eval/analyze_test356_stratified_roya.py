"""Standalone 3-seed held-out test-set (356 images, 2,020 GT boxes) source- and
lesion-size-stratified coffee leaf rust (roya) AP & box-alignment analyzer.

Usage:
    python src/test356_eval/analyze_test356_stratified_roya.py \
        --test356-zip path/to/coffee_final_test356_results_20261126_134313.zip \
        --manifest-json manifests/coffee_grouped_repair_v1_20261103_split_manifest.json \
        --out-json results/test356/recomputed_stratified_roya.json
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_helpers import NAMES, coco_score, match_predictions_to_gt, summarize_box_matches

SEEDS = (42, 43, 44)
ARMS = ("rgb", "visual", "paired", "shuffled")


def mean_sd(vals: list[float | None]) -> dict:
    clean = [float(v) for v in vals if v is not None]
    n = len(clean)
    if n == 0:
        return {"mean": None, "sd": None, "values": vals, "n": 0}
    m = sum(clean) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in clean) / (n - 1)) if n > 1 else 0.0
    return {"mean": m, "sd": sd, "values": clean, "n": n}


def filter_gt_by_image_ids(gt_doc: dict, img_ids: set[int]) -> dict:
    return {
        **gt_doc,
        "images": [im for im in gt_doc["images"] if int(im["id"]) in img_ids],
        "annotations": [a for a in gt_doc["annotations"] if int(a["image_id"]) in img_ids],
    }


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Stratified 3-seed test-356 roya evaluation.")
    parser.add_argument(
        "--test356-zip",
        type=Path,
        required=True,
        help="Path to archived test-356 predictions ZIP (containing COCO_test356.json and predictions/*.jsonl.gz).",
    )
    parser.add_argument(
        "--manifest-json",
        type=Path,
        default=repo_root / "manifests" / "coffee_grouped_repair_v1_20261103_split_manifest.json",
        help="Path to leakage-repaired split_manifest.json.",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=repo_root / "results" / "test356" / "recomputed_stratified_roya.json",
        help="Output path for stratified JSON summary.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    split_manifest = json.loads(args.manifest_json.read_text(encoding="utf-8"))
    stem_to_meta = {r["stem"]: r for r in split_manifest if r["split"] == "test"}

    with zipfile.ZipFile(args.test356_zip) as zf:
        gt_all = json.loads(zf.read("COCO_test356.json").decode("utf-8"))
        preds_cache = {}
        for s in SEEDS:
            for a in ARMS:
                name = f"predictions/test356_preds_s{s}_{a}.jsonl.gz"
                raw = gzip.decompress(zf.read(name)).decode("utf-8")
                preds_cache[(s, a)] = [json.loads(line) for line in raw.splitlines() if line.strip()]

    src_to_img_ids: dict[str, set[int]] = defaultdict(set)
    for im in gt_all["images"]:
        stem = Path(im["file_name"]).stem
        meta = stem_to_meta[stem]
        src_to_img_ids[meta["source_declared_by_author"]].add(int(im["id"]))

    subset_gts = {"all_test356": gt_all}
    for src in sorted(src_to_img_ids.keys()):
        subset_gts[src] = filter_gt_by_image_ids(gt_all, src_to_img_ids[src])

    composition = {}
    for sub_name, sub_gt in subset_gts.items():
        ann_by_cls = Counter(NAMES[a["category_id"]] for a in sub_gt["annotations"])
        roya_anns = [a for a in sub_gt["annotations"] if a["category_id"] == 0]
        roya_sizes = Counter(
            "small" if a["area"] < 32 * 32 else ("medium" if a["area"] < 96 * 96 else "large")
            for a in roya_anns
        )
        annotated_imgs = {a["image_id"] for a in sub_gt["annotations"]}
        composition[sub_name] = {
            "images": len(sub_gt["images"]),
            "groups": len({im["group_id"] for im in sub_gt["images"]}),
            "background_images": sum(1 for im in sub_gt["images"] if im["id"] not in annotated_imgs),
            "total_boxes": len(sub_gt["annotations"]),
            "boxes_by_class": {c: ann_by_cls.get(c, 0) for c in NAMES},
            "roya_boxes_by_size": {sz: roya_sizes.get(sz, 0) for sz in ("small", "medium", "large")},
        }

    results = {}
    for sub_name, sub_gt in subset_gts.items():
        sub_img_ids = {int(im["id"]) for im in sub_gt["images"]}
        sub_res = {"by_arm": {}}
        for a in ARMS:
            per_seed = {}
            for s in SEEDS:
                sub_preds = [p for p in preds_cache[(s, a)] if int(p["image_id"]) in sub_img_ids]
                sc = coco_score(sub_gt, sub_preds)
                gm, dup_fp, unm_fp = match_predictions_to_gt(sub_gt, sub_preds, score_thr=0.25)
                bm = summarize_box_matches(gm, dup_fp, unm_fp)
                cls_map = {c["name"]: c for c in sc["per_class"]}
                per_seed[str(s)] = {
                    "AP50_95": sc["AP50_95"],
                    "AP50": sc["AP50"],
                    "AP75": sc["AP75"],
                    "AP_small": sc["AP_small"],
                    "AP_medium": sc["AP_medium"],
                    "AP_large": sc["AP_large"],
                    "roya_AP50_95": cls_map["roya"]["AP50_95"],
                    "roya_AP50": cls_map["roya"]["AP50"],
                    "roya_AP75": cls_map["roya"]["AP75"],
                    "roya_AP_small": cls_map["roya"]["AP_small"],
                    "roya_AP_medium": cls_map["roya"]["AP_medium"],
                    "roya_AP_large": cls_map["roya"]["AP_large"],
                    "coco_AP50_95": cls_map["coco"]["AP50_95"],
                    "minador_AP50_95": cls_map["minador"]["AP50_95"],
                    "overall_boxes": bm["overall"],
                    "roya_boxes": bm["by_class"]["roya"],
                    "roya_by_size": bm["by_class_and_size"]["roya"],
                }

            agg = {}
            for metric in (
                "AP50_95", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
                "roya_AP50_95", "roya_AP50", "roya_AP75", "roya_AP_small", "roya_AP_medium", "roya_AP_large",
                "coco_AP50_95", "minador_AP50_95",
            ):
                agg[metric + "_pct"] = mean_sd([
                    per_seed[str(s)][metric] * 100.0 if per_seed[str(s)][metric] is not None else None
                    for s in SEEDS
                ])

            roya_box_agg = {
                field: mean_sd([per_seed[str(s)]["roya_boxes"].get(field) for s in SEEDS])
                for field in (
                    "hit_75_count", "hit_75_rate_pct",
                    "band_50_75_count", "band_50_75_rate_pct",
                    "low_iou_0_50_count",
                    "missed_count", "missed_rate_pct",
                    "cross_class_confused_count",
                )
            }

            roya_size_agg = {}
            for sz in ("small", "medium", "large"):
                roya_size_agg[sz] = {"total_gt": per_seed["42"]["roya_by_size"][sz]["total_gt"]}
                if roya_size_agg[sz]["total_gt"] > 0:
                    for field in (
                        "hit_75_count", "hit_75_rate_pct",
                        "band_50_75_count", "band_50_75_rate_pct",
                        "low_iou_0_50_count",
                        "missed_count", "missed_rate_pct",
                        "cross_class_confused_count",
                    ):
                        roya_size_agg[sz][field] = mean_sd([
                            per_seed[str(s)]["roya_by_size"][sz].get(field) for s in SEEDS
                        ])

            sub_res["by_arm"][a] = {
                "aggregate_3seed": agg,
                "roya_box_3seed": roya_box_agg,
                "roya_by_size_3seed": roya_size_agg,
                "per_seed": per_seed,
            }
        results[sub_name] = sub_res

    report = {"composition": composition, "results": results}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"WROTE STRATIFIED REPORT: {args.out_json}")


if __name__ == "__main__":
    main()
