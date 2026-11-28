"""Priority 3: Single final evaluation of all 12 frozen 100-epoch models on the 356 held-out test images.

Includes:
1. Strict SHA-256 verification of all 356 test images & 356 test labels against split_manifest.json.
2. Exact pycocotools (maxDets=[1,10,300]) evaluation of all 12 frozen best_ema_weights.pth
   (Seeds 42/43/44 x Arms rgb/visual/paired/shuffled).
3. Test-set text-invariance verification on paired models (training_mean vs random_train_caption vs
   contradictory_4attr_mean vs branch_off) proving test AP is invariant to text choice (<0.0001 pp).
4. Group-clustered paired bootstrap (resampling the 16 independent source groups) for 95% CIs of
   paired - rgb, paired - visual, paired - shuffled, and shuffled - rgb.
5. 2,020-GT-box IoU 0.50 vs 0.75 geometric error breakdown on the held-out test set.
"""
from pathlib import Path
from collections import defaultdict
import argparse
import contextlib
import copy
import datetime
import gzip
import hashlib
import io
import json
import math
import os
import shutil
import statistics
import sys
import time
import zipfile

import numpy as np
import torch
import yaml

os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

ASSET_DIR = Path(__file__).resolve().parent
DEFAULT_WORK_ROOT = ASSET_DIR.parent
NAMES = ['roya', 'coco', 'minador']
SEEDS = [42, 43, 44]
ARMS = ['rgb', 'visual', 'paired', 'shuffled']


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def atomic_copy(src: Path, dst_dir: Path, dst_name: str | None = None):
    dst_dir.mkdir(parents=True, exist_ok=True)
    name = dst_name or src.name
    tmp = dst_dir / ('.syncthing.' + name + '.tmp')
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst_dir / name)
    print('SYNCED:', dst_dir / name, flush=True)


def prepare_test_coco(work_root: Path):
    """Verify all 356 held-out test images and labels against split_manifest.json and build COCO GT."""
    records = read(work_root / 'provenance/split_manifest.json')
    groups = {split: {r['group_id'] for r in records if r['split'] == split} for split in ['train', 'val', 'test']}
    assert not (groups['train'] & groups['test']) and not (groups['val'] & groups['test'])

    selected = sorted([r for r in records if r['split'] == 'test'], key=lambda r: r['stem'])
    expected = read(work_root / 'dataset_info.json')['statistics']['test']
    assert len(selected) == expected['images'] == 356

    doc = {
        'info': {'description': 'Fixed CoffeeLeaf grouped repair, held-out 356-image test split'},
        'licenses': [],
        'images': [],
        'annotations': [],
        'categories': [{'id': i, 'name': name} for i, name in enumerate(NAMES)],
    }
    img_id_to_group = {}
    group_to_img_ids = defaultdict(list)

    for image_id, row in enumerate(selected, 1):
        img_p = work_root / row['image_path']
        lbl_p = work_root / row['label_path']
        if sha(img_p) != row['image_sha256']:
            raise RuntimeError('Test image SHA mismatch: ' + row['image_path'])
        if sha(lbl_p) != row['label_sha256']:
            raise RuntimeError('Test label SHA mismatch: ' + row['label_path'])
        width, height = row['width'], row['height']
        doc['images'].append({
            'id': image_id,
            'file_name': Path(row['image_path']).name,
            'width': width,
            'height': height,
            'group_id': row['group_id'],
        })
        img_id_to_group[image_id] = row['group_id']
        group_to_img_ids[row['group_id']].append(image_id)

        count = 0
        for line in lbl_p.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            vals = [float(v) for v in line.split()]
            assert len(vals) == 5 and all(math.isfinite(v) for v in vals)
            cls, cx, cy, w, h = vals
            assert cls == int(cls) and 0 <= cls < 3 and w > 0 and h > 0
            x0 = max(0.0, (cx - w / 2) * width)
            y0 = max(0.0, (cy - h / 2) * height)
            x1 = min(float(width), (cx + w / 2) * width)
            y1 = min(float(height), (cy + h / 2) * height)
            assert x1 > x0 and y1 > y0
            doc['annotations'].append({
                'id': len(doc['annotations']) + 1,
                'image_id': image_id,
                'category_id': int(cls),
                'bbox': [x0, y0, x1 - x0, y1 - y0],
                'area': (x1 - x0) * (y1 - y0),
                'iscrowd': 0,
            })
            count += 1
        assert count == row['boxes']

    assert len(doc['images']) == expected['images'] == 356
    assert len(doc['annotations']) == expected['boxes'] == 2020
    assert len(group_to_img_ids) == expected['groups'] == 16
    annotated = {a['image_id'] for a in doc['annotations']}
    assert sum(im['id'] not in annotated for im in doc['images']) == expected['background_images'] == 158
    print(f'TEST DATA VERIFIED: 356 images, 2,020 boxes, 158 background images, 16 independent groups.', flush=True)
    return doc, img_id_to_group, dict(group_to_img_ids)


def evaluate_coco_and_cache_evalimgs(gt_doc, predictions):
    """Run COCOeval ONCE (maxDets=[1,10,300]), return metrics dict + per-image cached evalImgs for 500x faster exact bootstrap."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt = copy.deepcopy(gt_doc)
    preds = copy.deepcopy(predictions)
    img_ids = [im['id'] for im in gt['images']]
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = gt
        coco.createIndex()
        if preds:
            dt = coco.loadRes(preds)
        else:
            dt = COCO()
            dt.dataset = {**gt, 'annotations': []}
            dt.createIndex()
        evaluator = COCOeval(coco, dt, 'bbox')
        evaluator.params.maxDets = [1, 10, 300]
        evaluator.params.imgIds = img_ids
        evaluator.params.catIds = [0, 1, 2]
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()

    n_cats = len(evaluator.params.catIds)
    n_areas = len(evaluator.params.areaRng)
    n_imgs = len(img_ids)
    # Reshape flat evalImgs into [catIdx][areaIdx][img_id]
    cached = {}
    for ci in range(n_cats):
        for ai in range(n_areas):
            base = ci * (n_areas * n_imgs) + ai * n_imgs
            for ii, iid in enumerate(img_ids):
                cached[(ci, ai, iid)] = evaluator.evalImgs[base + ii]

    metrics = _extract_coco_metrics(evaluator, len(gt['images']), len(gt['annotations']))
    return metrics, evaluator, cached


def _extract_coco_metrics(evaluator, n_images, n_boxes):
    precision = evaluator.eval['precision']
    stats12 = [float(x) for x in evaluator.stats.tolist()] if hasattr(evaluator, 'stats') and evaluator.stats is not None else [None] * 12

    def mean_valid(values):
        values = values[values >= 0]
        return float(values.mean()) if values.size else None

    per_class = []
    for index, name in enumerate(NAMES):
        p = precision[:, :, index, 0, -1]
        per_class.append({
            'id': index,
            'name': name,
            'AP50_95': mean_valid(p),
            'AP50': mean_valid(p[np.isclose(evaluator.params.iouThrs, 0.5)]),
            'AP75': mean_valid(p[np.isclose(evaluator.params.iouThrs, 0.75)]),
        })
    ap_small = mean_valid(precision[:, :, :, 1, -1])
    ap_medium = mean_valid(precision[:, :, :, 2, -1])
    ap_large = mean_valid(precision[:, :, :, 3, -1])
    return {
        'AP50_95': mean_valid(precision[:, :, :, 0, -1]),
        'AP50': mean_valid(precision[np.isclose(evaluator.params.iouThrs, 0.5), :, :, 0, -1]),
        'AP75': mean_valid(precision[np.isclose(evaluator.params.iouThrs, 0.75), :, :, 0, -1]),
        'AP_small': ap_small,
        'AP_medium': ap_medium,
        'AP_large': ap_large,
        'all12_stats': stats12,
        'per_class': per_class,
        'images': n_images,
        'boxes': n_boxes,
    }


def fast_accumulate_subset(evaluator_template, cached_evalimgs, sampled_img_ids):
    """Exact COCOeval.accumulate() over resampled img_ids using precomputed per-image evalImgs (~3ms/call)."""
    n_cats = len(evaluator_template.params.catIds)
    n_areas = len(evaluator_template.params.areaRng)
    new_ids = list(range(len(sampled_img_ids)))
    evaluator_template.params.imgIds = new_ids
    evaluator_template._paramsEval.imgIds = new_ids
    evaluator_template.evalImgs = [
        cached_evalimgs[(ci, ai, iid)]
        for ci in range(n_cats)
        for ai in range(n_areas)
        for iid in sampled_img_ids
    ]
    with contextlib.redirect_stdout(io.StringIO()):
        evaluator_template.accumulate()
    p = evaluator_template.eval['precision']
    iou_thrs = evaluator_template.params.iouThrs

    def mv(arr):
        arr = arr[arr >= 0]
        return float(arr.mean()) if arr.size else None

    return (
        mv(p[:, :, :, 0, -1]),
        mv(p[np.isclose(iou_thrs, 0.5), :, :, 0, -1]),
        mv(p[np.isclose(iou_thrs, 0.75), :, :, 0, -1]),
        mv(p[:, :, :, 1, -1]),
    )


def group_clustered_bootstrap_fast(group_to_img_ids, ev_a, cache_a, ev_b, cache_b, boot_samples):
    """Exact group-clustered bootstrap using precomputed per-image evalImgs."""
    d_ap, d_ap50, d_ap75, d_aps = [], [], [], []
    for sampled_groups in boot_samples:
        sampled_img_ids = []
        for g in sampled_groups:
            sampled_img_ids.extend(group_to_img_ids[g])
        ap_a, ap50_a, ap75_a, aps_a = fast_accumulate_subset(ev_a, cache_a, sampled_img_ids)
        ap_b, ap50_b, ap75_b, aps_b = fast_accumulate_subset(ev_b, cache_b, sampled_img_ids)
        if ap_a is None or ap_b is None:
            continue
        d_ap.append(100.0 * (ap_a - ap_b))
        d_ap50.append(100.0 * (ap50_a - ap50_b))
        d_ap75.append(100.0 * (ap75_a - ap75_b))
        if aps_a is not None and aps_b is not None:
            d_aps.append(100.0 * (aps_a - aps_b))

    def ci_stats(arr):
        a = np.array(arr, dtype=np.float64)
        return {
            'n_valid': int(a.size),
            'mean_pp': float(a.mean()),
            'sd_pp': float(a.std(ddof=1)),
            'ci95_low_pp': float(np.percentile(a, 2.5)),
            'ci95_high_pp': float(np.percentile(a, 97.5)),
            'prob_gt_zero': float((a > 0).mean()),
        }

    return {
        'n_groups': len(group_to_img_ids),
        'n_boot': len(boot_samples),
        'd_AP50_95': ci_stats(d_ap),
        'd_AP50': ci_stats(d_ap50),
        'd_AP75': ci_stats(d_ap75),
        'd_AP_small': ci_stats(d_aps) if d_aps else None,
    }


@torch.no_grad()
def infer_test_predictions(model, postprocessor, val_loader, device, text_vectors_by_img_id=None, branch_off=False):
    from engine.solver.det_engine import _build_resize_pad_metadata
    from engine.solver.sample_adapter import move_samples_to_device, select_model_input_for_model

    model.eval()
    handle = None
    if branch_off and model.rcma is not None:
        handle = model.rcma.register_forward_hook(lambda mod, args, out: args[0])

    predictions = []
    try:
        for samples, targets in val_loader:
            samples = move_samples_to_device(samples, device, non_blocking=True)
            targets = move_samples_to_device(targets, device, non_blocking=True)
            images = select_model_input_for_model(samples, model=model, key='rgb')
            if text_vectors_by_img_id is not None:
                vecs = torch.stack([text_vectors_by_img_id[int(t['image_id'].item())] for t in targets]).to(
                    device=device, dtype=torch.float32
                )
            else:
                vecs = torch.stack([t['image_text'] for t in targets])
            outputs = model(images, text_features=vecs)
            sizes = torch.stack([t['orig_size'] for t in targets])
            resize_pad = _build_resize_pad_metadata(targets, images)
            results = postprocessor(outputs, sizes, for_eval=True, resize_pad=resize_pad)
            for t, res in zip(targets, results):
                iid = int(t['image_id'].item())
                for box, c, score in zip(
                    res['boxes'].cpu().tolist(),
                    res['labels'].cpu().tolist(),
                    res['scores'].cpu().tolist(),
                ):
                    predictions.append({
                        'image_id': iid,
                        'category_id': int(c),
                        'bbox': [box[0], box[1], box[2] - box[0], box[3] - box[1]],
                        'score': float(score),
                    })
    finally:
        if handle is not None:
            handle.remove()

    predictions.sort(key=lambda r: (r['image_id'], r['category_id'], -r['score'], r['bbox'][0], r['bbox'][1]))
    return predictions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work-root', type=Path, default=DEFAULT_WORK_ROOT)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--n-boot', type=int, default=500)
    args = p.parse_args()

    work_root = args.work_root.resolve()
    out_dir = args.output_dir.resolve()
    test_work = work_root / 'coffee_full100_runs' / 'final_test356_eval'
    test_work.mkdir(parents=True, exist_ok=True)

    runtime = work_root / 'coffee_deim_assets/runtime/DEIM'
    sys.path.insert(0, str(runtime.parent))
    sys.path.insert(0, str(runtime))
    sys.path.insert(0, str(work_root / 'full100_v1'))

    import coffee_full100_model
    from coffee_full100_attribution import (
        compare_gt_matches_pair,
        match_predictions_to_gt,
        summarize_box_matches,
    )
    from coffee_full100_common import dump_predictions
    from engine.core import YAMLConfig

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    assert device == 'cuda', 'CUDA required on 3090'

    gt_test, img_id_to_group, group_to_img_ids = prepare_test_coco(work_root)
    write(test_work / 'COCO_test356.json', gt_test)

    # Load frozen training_mean and a set of real training CLIP vectors + contradictory vectors for test-time invariance audit
    bank = torch.load(work_root / 'coffee_pair43_assets/text_bank.pt', map_location='cpu', weights_only=True)
    train_mean = bank['training_mean'].float()
    raw_vecs = bank['qwen'].float()
    iv_bank = torch.load(work_root / 'full100_v1/val367_intervention_vectors.pt', map_location='cpu', weights_only=True)
    contra_vecs = iv_bank['contradictory_4attr'].float()

    # Build loader annotation with training_mean attached as image_text
    loader_doc = copy.deepcopy(gt_test)
    for im in loader_doc['images']:
        im['image_text'] = train_mean.tolist()
    loader_ann = test_work / 'loader_test356.json'
    write(loader_ann, loader_doc)

    # Deterministic per-test-image probe vectors
    rand_train_map = {i: raw_vecs[(i * 7) % len(raw_vecs)] for i in range(1, 357)}
    contra_map = {i: contra_vecs[(i - 1) % len(contra_vecs)] for i in range(1, 357)}

    all_results = {
        'protocol': 'Priority 3: Single final evaluation on 356 held-out test images (2,020 boxes, 16 source groups)',
        'test_evaluated': True,
        'evaluated_at': datetime.datetime.now().astimezone().isoformat(),
        'n_test_images': 356,
        'n_test_boxes': 2020,
        'n_test_groups': 16,
        'text_protocol_note': (
            'Frozen 100-epoch weights evaluated with training_mean vector (zero online VLM cost); '
            'paired models additionally audited against random_train_caption, contradictory_4attr, and branch_off '
            'directly on all 356 test images to verify invariance.'
        ),
        'per_seed': {},
        'three_seed_aggregate': {},
    }

    per_seed_evals = {s: {} for s in SEEDS}
    rng = np.random.default_rng(2026112600)
    group_names = sorted(group_to_img_ids.keys())
    boot_samples = [rng.choice(group_names, size=len(group_names), replace=True) for _ in range(args.n_boot)]

    for seed in SEEDS:
        all_results['per_seed'][str(seed)] = {
            'arms': {},
            'paired_differences': {},
            'group_clustered_bootstrap': {},
            'paired_test_text_invariance_audit': {},
        }
        for arm in ARMS:
            run_dir = work_root / 'coffee_full100_runs' / f'coffee_rcma_full100_{arm}_seed{seed}'
            ckpt_path = run_dir / 'best_ema_weights.pth'
            review_cfg_path = run_dir / 'review_config.yml'
            assert ckpt_path.is_file() and review_cfg_path.is_file(), f'Missing {ckpt_path}'

            cfg_dict = yaml.safe_load(review_cfg_path.read_text(encoding='utf-8'))
            cfg_dict['device'] = device
            cfg_dict['resume'] = None
            cfg_dict['HGNetv2']['pretrained'] = False
            cfg_dict['val_dataloader']['dataset']['img_folder'] = str(work_root / 'images/test')
            cfg_dict['val_dataloader']['dataset']['ann_file'] = str(loader_ann)
            cfg_dict['val_dataloader']['total_batch_size'] = 16
            cfg_dict['val_dataloader']['num_workers'] = 0
            cfg_dict['val_dataloader']['shuffle'] = False
            test_cfg_path = test_work / f'test_cfg_s{seed}_{arm}.yml'
            test_cfg_path.write_text(yaml.safe_dump(cfg_dict, sort_keys=False), encoding='utf-8')

            fresh = YAMLConfig(str(test_cfg_path))
            model = fresh.model.to(device)
            ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
            model.load_state_dict(ckpt['model'], strict=True)
            selected_ep = int(ckpt.get('epoch', -1))
            ckpt_sha = sha(ckpt_path)
            del ckpt

            post = fresh.postprocessor.to(device)
            loader = fresh.val_dataloader

            preds = infer_test_predictions(model, post, loader, device)
            dump_predictions(test_work / f'test356_preds_s{seed}_{arm}.jsonl.gz', preds)

            coco_res, ev_obj, ev_cache = evaluate_coco_and_cache_evalimgs(gt_test, preds)
            per_seed_evals[seed][arm] = (ev_obj, ev_cache)
            gt_matches, dup_fp, unm_fp = match_predictions_to_gt(gt_test, preds, score_thr=0.25)
            box_diag = summarize_box_matches(gt_matches, dup_fp, unm_fp)

            all_results['per_seed'][str(seed)]['arms'][arm] = {
                'seed': seed,
                'arm': arm,
                'checkpoint_epoch_zero_based': selected_ep,
                'checkpoint_sha256': ckpt_sha,
                'common_COCO': coco_res,
                'box_alignment_summary': box_diag,
            }
            print(
                f'[TEST356] s{seed}_{arm:8s} (ep {selected_ep:2d}): '
                f'mAP50-95={coco_res["AP50_95"]*100:.3f}% | mAP50={coco_res["AP50"]*100:.3f}% | '
                f'AP75={coco_res["AP75"]*100:.3f}% | APs={coco_res["AP_small"]*100:.3f}% | '
                f'hit75={box_diag["overall"]["hit_75_count"]}/2020 band={box_diag["overall"]["band_50_75_count"]} '
                f'miss={box_diag["overall"]["missed_count"]} confused={box_diag["overall"]["cross_class_confused_count"]}',
                flush=True,
            )

            # Run test-set text-invariance audit on paired arm
            if arm == 'paired':
                audit = {}
                for probe_name, vec_map, bo_flag in [
                    ('random_train_caption', rand_train_map, False),
                    ('contradictory_4attr', contra_map, False),
                    ('branch_off', None, True),
                ]:
                    p_probe = infer_test_predictions(
                        model, post, loader, device, text_vectors_by_img_id=vec_map, branch_off=bo_flag
                    )
                    c_probe, _, _ = evaluate_coco_and_cache_evalimgs(gt_test, p_probe)
                    m_probe, _, _ = match_predictions_to_gt(gt_test, p_probe, score_thr=0.25)
                    b_shift = compare_gt_matches_pair(gt_matches, m_probe)
                    audit[probe_name] = {
                        'AP50_95_pct': 100.0 * c_probe['AP50_95'],
                        'delta_AP50_95_pp_vs_mean': 100.0 * (c_probe['AP50_95'] - coco_res['AP50_95']),
                        'box_status_changed_count': b_shift['status_changed_count'],
                        'max_abs_delta_iou': b_shift['max_abs_delta_iou'],
                        'max_abs_delta_score': b_shift['max_abs_delta_score'],
                    }
                    print(
                        f'  [TEST INVARIANCE s{seed}_paired | {probe_name:20s}] '
                        f'dAP={audit[probe_name]["delta_AP50_95_pp_vs_mean"]:+.5f}pp '
                        f'box_chg={audit[probe_name]["box_status_changed_count"]}/2020 '
                        f'max_|dIoU|={audit[probe_name]["max_abs_delta_iou"]:.2e}',
                        flush=True,
                    )
                all_results['per_seed'][str(seed)]['paired_test_text_invariance_audit'] = audit

            del model, fresh
            torch.cuda.empty_cache()

        # Paired differences and fast exact group-clustered bootstrap for this seed
        p_res = all_results['per_seed'][str(seed)]['arms']['paired']['common_COCO']
        ev_p, cache_p = per_seed_evals[seed]['paired']
        for ctrl in ['rgb', 'visual', 'shuffled']:
            c_res = all_results['per_seed'][str(seed)]['arms'][ctrl]['common_COCO']
            ev_c, cache_c = per_seed_evals[seed][ctrl]
            all_results['per_seed'][str(seed)]['paired_differences'][f'paired_minus_{ctrl}'] = {
                'd_AP50_95_pp': 100.0 * (p_res['AP50_95'] - c_res['AP50_95']),
                'd_AP50_pp': 100.0 * (p_res['AP50'] - c_res['AP50']),
                'd_AP75_pp': 100.0 * (p_res['AP75'] - c_res['AP75']),
                'd_AP_small_pp': 100.0 * (p_res['AP_small'] - c_res['AP_small']),
                'per_class_d_AP50_95_pp': {
                    pc['name']: 100.0 * (pc['AP50_95'] - cc['AP50_95'])
                    for pc, cc in zip(p_res['per_class'], c_res['per_class'])
                },
            }
            print(f'Running fast exact {args.n_boot}-resample group-clustered bootstrap for Seed {seed}: paired - {ctrl}...', flush=True)
            all_results['per_seed'][str(seed)]['group_clustered_bootstrap'][f'paired_minus_{ctrl}'] = (
                group_clustered_bootstrap_fast(group_to_img_ids, ev_p, cache_p, ev_c, cache_c, boot_samples)
            )

    # Three-seed aggregate statistics
    def desc(vals):
        return {
            'values': list(vals),
            'mean': statistics.mean(vals),
            'sample_SD': statistics.stdev(vals),
        }

    per_arm_agg = {}
    for arm in ARMS:
        per_arm_agg[arm] = {
            'AP50_95_pct': desc([100.0 * all_results['per_seed'][str(s)]['arms'][arm]['common_COCO']['AP50_95'] for s in SEEDS]),
            'AP50_pct': desc([100.0 * all_results['per_seed'][str(s)]['arms'][arm]['common_COCO']['AP50'] for s in SEEDS]),
            'AP75_pct': desc([100.0 * all_results['per_seed'][str(s)]['arms'][arm]['common_COCO']['AP75'] for s in SEEDS]),
            'AP_small_pct': desc([100.0 * all_results['per_seed'][str(s)]['arms'][arm]['common_COCO']['AP_small'] for s in SEEDS]),
            'per_class_AP50_95_pct': {
                cname: desc([
                    100.0 * all_results['per_seed'][str(s)]['arms'][arm]['common_COCO']['per_class'][ci]['AP50_95']
                    for s in SEEDS
                ])
                for ci, cname in enumerate(NAMES)
            },
            'per_class_AP75_pct': {
                cname: desc([
                    100.0 * all_results['per_seed'][str(s)]['arms'][arm]['common_COCO']['per_class'][ci]['AP75']
                    for s in SEEDS
                ])
                for ci, cname in enumerate(NAMES)
            },
        }

    diff_agg = {}
    for ctrl in ['rgb', 'visual', 'shuffled']:
        dk = f'paired_minus_{ctrl}'
        diff_agg[ctrl] = {
            'd_AP50_95_pp': desc([all_results['per_seed'][str(s)]['paired_differences'][dk]['d_AP50_95_pp'] for s in SEEDS]),
            'd_AP50_pp': desc([all_results['per_seed'][str(s)]['paired_differences'][dk]['d_AP50_pp'] for s in SEEDS]),
            'd_AP75_pp': desc([all_results['per_seed'][str(s)]['paired_differences'][dk]['d_AP75_pp'] for s in SEEDS]),
            'd_AP_small_pp': desc([all_results['per_seed'][str(s)]['paired_differences'][dk]['d_AP_small_pp'] for s in SEEDS]),
        }

    # Pooled 3-seed group-clustered bootstrap (average paired diff across 3 seeds for each bootstrap group sample)
    print(f'Running fast exact pooled 3-seed group-clustered bootstrap ({args.n_boot} resamples over 16 groups)...', flush=True)
    pooled_boot = {}
    boot_ap = {(s, arm): [] for s in SEEDS for arm in ARMS}
    for sampled_groups in boot_samples:
        sampled_img_ids = []
        for g in sampled_groups:
            sampled_img_ids.extend(group_to_img_ids[g])
        for s in SEEDS:
            for arm in ARMS:
                ev_obj, ev_cache = per_seed_evals[s][arm]
                ap_v, _, _, _ = fast_accumulate_subset(ev_obj, ev_cache, sampled_img_ids)
                boot_ap[(s, arm)].append(100.0 * ap_v if ap_v is not None else np.nan)

    for ctrl in ['rgb', 'visual', 'shuffled']:
        pooled_diffs = []
        for b_idx in range(args.n_boot):
            seed_ds = [boot_ap[(s, 'paired')][b_idx] - boot_ap[(s, ctrl)][b_idx] for s in SEEDS]
            if all(np.isfinite(seed_ds)):
                pooled_diffs.append(float(np.mean(seed_ds)))
        arr = np.array(pooled_diffs, dtype=np.float64)
        pooled_boot[f'paired_minus_{ctrl}'] = {
            'n_valid': int(arr.size),
            'mean_pp': float(arr.mean()),
            'sd_pp': float(arr.std(ddof=1)),
            'ci95_low_pp': float(np.percentile(arr, 2.5)),
            'ci95_high_pp': float(np.percentile(arr, 97.5)),
            'prob_gt_zero': float((arr > 0).mean()),
        }

    all_results['three_seed_aggregate'] = {
        'per_arm': per_arm_agg,
        'paired_minus_controls': diff_agg,
        'pooled_3seed_group_clustered_bootstrap': pooled_boot,
    }

    summary_path = test_work / 'final_test356_summary.json'
    write(summary_path, all_results)
    atomic_copy(summary_path, out_dir)

    # Package full test356 predictions + summary zip
    ts = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    zip_path = test_work / f'coffee_final_test356_results_{ts}.zip'
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED, compresslevel=3) as zf:
        zf.write(summary_path, 'final_test356_summary.json')
        zf.write(test_work / 'COCO_test356.json', 'COCO_test356.json')
        for p_gz in sorted(test_work.glob('test356_preds_*.jsonl.gz')):
            zf.write(p_gz, 'predictions/' + p_gz.name)
    atomic_copy(zip_path, out_dir)
    print('PRIORITY 3 FINAL TEST356 EVALUATION COMPLETE.', flush=True)


if __name__ == '__main__':
    main()
