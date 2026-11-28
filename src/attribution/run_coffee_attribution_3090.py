"""Priority 1: Fixed-weight 4-layer attribution & box-level intervention diagnostic on 3090."""
from __future__ import annotations
import argparse
import collections
import contextlib
import copy
import csv
import datetime
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
import zipfile

import numpy as np
import torch
import yaml
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

CONDITIONS = (
    'matched',
    'repeat',
    'similar_mismatch',
    'shuffled',
    'mean',
    'contradictory_symptom',
    'contradictory_4attr',
    'branch_off',
)

CONDITION_LABELS = {
    'matched': '正确配文 (Matched)',
    'repeat': '原配文重复推理 (Repeat Check)',
    'similar_mismatch': '外观相近跨组错配 (Similar Mismatch)',
    'shuffled': '随机跨组错配 (Random Shuffled)',
    'mean': '训练集均值文本向量 (Training Mean)',
    'contradictory_symptom': '症状属性矛盾描述-域内反义 (Contradictory Symptom)',
    'contradictory_4attr': '四属性全面矛盾描述 (Contradictory 4-Attr)',
    'branch_off': '旁路 RCMA 调制分支 (Branch Off)',
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def state_digest(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(str(tensor.dtype).encode())
        h.update(str(tuple(tensor.shape)).encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def per_image_rms(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().float().flatten(1).square().mean(1).sqrt()


class FourLayerTracer:
    """Trace Layer 1 (Text Vector), Layer 2 (RCMA P3 Modulation), and Layer 3 (Decoder Raw Logits)."""

    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.rcma = model.rcma
        self.condition = None
        self.captured = {}
        self.reference = None
        self.last_record = None
        self.handles = []
        for name in ('query', 'key', 'delta'):
            self.handles.append(getattr(self.rcma, name).register_forward_hook(self._hook_sub(name)))
        self.handles.append(self.rcma.register_forward_hook(self._hook_rcma))
        self.handles.append(self.model.decoder.register_forward_hook(self._hook_decoder))

    def _hook_sub(self, name: str):
        def fn(module, inputs, output):
            self.captured[name] = output.detach()
        return fn

    def begin_batch(self):
        self.reference = None

    def begin_condition(self, condition: str):
        self.condition = condition
        self.captured = {}
        self.last_record = None

    def _hook_rcma(self, module, inputs, output):
        feature, text = inputs
        text_f = text.detach().float()
        query = self.captured['query'].detach().float().view(feature.shape[0], module.attn_dim, 1, 1)
        key = self.captured['key'].detach().float()
        logits = (query * key) / math.sqrt(module.attn_dim)
        attention = torch.sigmoid(logits)
        delta = self.captured['delta'].detach().float()
        feat_in = feature.detach().float()
        feat_out = feat_in if self.condition == 'branch_off' else output.detach().float()

        if self.reference is None:
            if self.condition != 'matched':
                raise RuntimeError('First condition in each batch must be matched.')
            self.reference = {
                'text': text_f.clone(),
                'query': query.flatten(1).clone(),
                'attention': attention.clone(),
                'feat_in': feat_in.clone(),
                'feat_out': feat_out.clone(),
            }

        ref = self.reference
        eps = 1e-12
        q_flat = query.flatten(1)
        ref_q_flat = ref['query']

        text_cos = torch.nn.functional.cosine_similarity(text_f, ref['text'], dim=1)
        text_l2_diff = (text_f - ref['text']).norm(dim=1)
        query_cos = torch.nn.functional.cosine_similarity(q_flat, ref_q_flat, dim=1)
        query_rel_l2 = (q_flat - ref_q_flat).norm(dim=1) / ref_q_flat.norm(dim=1).clamp_min(eps)

        feat_in_rms = per_image_rms(feat_in)
        applied_res_rms = per_image_rms(feat_out - feat_in)
        computed_res_rms = per_image_rms(output.detach().float() - feat_in)
        p3_out_rel_l2 = per_image_rms(feat_out - ref['feat_out']) / per_image_rms(ref['feat_out']).clamp_min(eps)
        p3_out_max_abs = (feat_out - ref['feat_out']).abs().flatten(1).max(dim=1).values
        attn_rms_delta = per_image_rms(attention - ref['attention'])
        attn_max_delta = (attention - ref['attention']).abs().flatten(1).max(dim=1).values

        self.captured['layer1_2'] = {
            'alpha': float(module.alpha.detach().cpu().item()),
            'alpha_max': float(module.alpha_max),
            # Layer 1: Text vector
            'text_l2': text_f.norm(dim=1).cpu().tolist(),
            'text_cos_vs_matched': text_cos.cpu().tolist(),
            'text_l2_vs_matched': text_l2_diff.cpu().tolist(),
            # Layer 2: RCMA internal & P3 modulation
            'query_rms': per_image_rms(query).cpu().tolist(),
            'query_cos_vs_matched': query_cos.cpu().tolist(),
            'query_rel_l2_vs_matched': query_rel_l2.cpu().tolist(),
            'key_rms': per_image_rms(key).cpu().tolist(),
            'attention_logits_rms': per_image_rms(logits).cpu().tolist(),
            'attention_mean': attention.flatten(1).mean(dim=1).cpu().tolist(),
            'attention_std': attention.flatten(1).std(dim=1, correction=0).cpu().tolist(),
            'attention_rms_delta_vs_matched': attn_rms_delta.cpu().tolist(),
            'attention_max_delta_vs_matched': attn_max_delta.cpu().tolist(),
            'feature_in_rms': feat_in_rms.cpu().tolist(),
            'delta_before_alpha_rms': per_image_rms(delta).cpu().tolist(),
            'applied_residual_rel_l2': (applied_res_rms / feat_in_rms.clamp_min(eps)).cpu().tolist(),
            'computed_residual_rel_l2': (computed_res_rms / feat_in_rms.clamp_min(eps)).cpu().tolist(),
            'p3_out_rel_l2_vs_matched': p3_out_rel_l2.cpu().tolist(),
            'p3_out_max_abs_vs_matched': p3_out_max_abs.cpu().tolist(),
        }
        if self.condition == 'branch_off':
            return feature
        return None

    def _hook_decoder(self, module, inputs, output):
        # output is dict with 'pred_logits' [B, 300, 3] and 'pred_boxes' [B, 300, 4] (normalized cxcywh)
        logits = output['pred_logits'].detach().float()
        probs = logits.sigmoid()
        boxes_norm = output['pred_boxes'].detach().float()
        if 'pred_logits' not in self.reference:
            if self.condition != 'matched':
                raise RuntimeError('First decoder call in batch must be matched.')
            self.reference['pred_logits'] = logits.clone()
            self.reference['pred_probs'] = probs.clone()
            self.reference['pred_boxes_norm'] = boxes_norm.clone()

        ref_logits = self.reference['pred_logits']
        ref_probs = self.reference['pred_probs']
        ref_boxes = self.reference['pred_boxes_norm']

        logits_diff = (logits - ref_logits).abs().flatten(1)
        probs_diff = (probs - ref_probs).abs().flatten(1)
        boxes_diff = (boxes_norm - ref_boxes).abs().flatten(1)

        rec = dict(self.captured['layer1_2'])
        rec.update({
            # Layer 3: Decoder raw logits & sigmoid class scores
            'decoder_logits_rms_delta_vs_matched': per_image_rms(logits - ref_logits).cpu().tolist(),
            'decoder_logits_max_abs_vs_matched': logits_diff.max(dim=1).values.cpu().tolist(),
            'decoder_prob_mean_abs_vs_matched': probs_diff.mean(dim=1).cpu().tolist(),
            'decoder_prob_max_abs_vs_matched': probs_diff.max(dim=1).values.cpu().tolist(),
            # Layer 4 (normalized decoder boxes before postprocessor scaling)
            'decoder_box_norm_max_abs_vs_matched': boxes_diff.max(dim=1).values.cpu().tolist(),
        })
        self.last_record = rec

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()


class Collector:
    def __init__(self):
        from types import SimpleNamespace
        self.coco_eval = {'bbox': SimpleNamespace(stats=np.array([], dtype=float))}
        self.results = {}

    def cleanup(self):
        self.results = {}

    def update(self, predictions):
        self.results = predictions

    def synchronize_between_processes(self):
        pass

    def accumulate(self):
        pass

    def summarize(self):
        pass


def coco_eval_metrics(gt_doc: dict, predictions: list) -> dict:
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = copy.deepcopy(gt_doc)
        coco.createIndex()
        dt = coco.loadRes(copy.deepcopy(predictions))
        ev = COCOeval(coco, dt, 'bbox')
        ev.params.maxDets = [1, 10, 300]
        ev.params.imgIds = [im['id'] for im in gt_doc['images']]
        ev.params.catIds = [0, 1, 2]
        ev.evaluate()
        ev.accumulate()
    prec = ev.eval['precision']

    def valid_mean(arr):
        v = arr[arr >= 0]
        return float(v.mean()) if v.size else None

    t50 = int(np.flatnonzero(np.isclose(ev.params.iouThrs, 0.50))[0])
    t75 = int(np.flatnonzero(np.isclose(ev.params.iouThrs, 0.75))[0])
    per_class = {}
    for idx, cat in enumerate(gt_doc['categories']):
        per_class[cat['name']] = {
            'AP50_95': valid_mean(prec[:, :, idx, 0, -1]),
            'AP50': valid_mean(prec[t50, :, idx, 0, -1]),
            'AP75': valid_mean(prec[t75, :, idx, 0, -1]),
        }
    return {
        'AP50_95': valid_mean(prec[:, :, :, 0, -1]),
        'AP50': valid_mean(prec[t50, :, :, 0, -1]),
        'AP75': valid_mean(prec[t75, :, :, 0, -1]),
        'AP_small': valid_mean(prec[:, :, :, 1, -1]),
        'AP_medium': valid_mean(prec[:, :, :, 2, -1]),
        'AP_large': valid_mean(prec[:, :, :, 3, -1]),
        'per_class': per_class,
    }


def iou_matrix(gt_boxes, pred_boxes):
    if len(gt_boxes) == 0 or len(pred_boxes) == 0:
        return np.zeros((len(gt_boxes), len(pred_boxes)))
    g = np.array(gt_boxes, dtype=float)
    p = np.array(pred_boxes, dtype=float)
    ix1 = np.maximum(g[:, 0][:, None], p[:, 0][None, :])
    iy1 = np.maximum(g[:, 1][:, None], p[:, 1][None, :])
    ix2 = np.minimum((g[:, 0] + g[:, 2])[:, None], (p[:, 0] + p[:, 2])[None, :])
    iy2 = np.minimum((g[:, 1] + g[:, 3])[:, None], (p[:, 1] + p[:, 3])[None, :])
    inter = np.maximum(ix2 - ix1, 0.0) * np.maximum(iy2 - iy1, 0.0)
    union = np.maximum((g[:, 2] * g[:, 3])[:, None] + (p[:, 2] * p[:, 3])[None, :] - inter, 1e-12)
    return inter / union


def match_gt_boxes(gt_doc: dict, predictions: list, score_thr: float = 0.25):
    """One-to-one score-ordered greedy matching per image & category, returning per-GT alignment and summary."""
    cat_names = {c['id']: c['name'] for c in gt_doc['categories']}
    gt_by_img_cat = collections.defaultdict(list)
    for ann in gt_doc['annotations']:
        if not ann.get('iscrowd', 0):
            gt_by_img_cat[(ann['image_id'], ann['category_id'])].append(ann)

    pred_by_img_cat = collections.defaultdict(list)
    pred_by_img = collections.defaultdict(list)
    for idx, p in enumerate(predictions):
        if p['score'] >= score_thr:
            pred_by_img_cat[(p['image_id'], p['category_id'])].append((idx, p))
            pred_by_img[p['image_id']].append((idx, p))

    # Global confidence rank among all score >= score_thr predictions
    all_above = sorted(
        [(p['score'], p['image_id'], idx) for idx, p in enumerate(predictions) if p['score'] >= score_thr],
        key=lambda x: (-x[0], x[1], x[2])
    )
    global_rank = {idx: rank + 1 for rank, (_, _, idx) in enumerate(all_above)}

    def size_bucket(area):
        if area < 32 ** 2:
            return 'small'
        if area < 96 ** 2:
            return 'medium'
        return 'large'

    per_gt = {}
    summary = {
        cname: {
            'total_gt': 0, 'hit_75': 0, 'band_50_75': 0, 'band_10_50': 0, 'missed_lt10': 0,
            'duplicate_50': 0, 'class_confused_50': 0,
            'dx_norm_mean': 0.0, 'dy_norm_mean': 0.0, 'center_shift_norm_mean': 0.0,
            'band_50_75_center_shift_mean': 0.0, 'w_ratio_mean': 0.0, 'h_ratio_mean': 0.0,
            'by_size': {
                sz: {
                    'total_gt': 0, 'hit_75': 0, 'band_50_75': 0, 'missed_lt50': 0,
                    'center_shift_norm_mean': 0.0, 'w_ratio_mean': 0.0, 'h_ratio_mean': 0.0
                } for sz in ('small', 'medium', 'large')
            }
        } for cname in cat_names.values()
    }
    acc = {
        cname: {
            'dx': [], 'dy': [], 'cs': [], 'b50_75_cs': [], 'wr': [], 'hr': [],
            'sz_cs': collections.defaultdict(list),
            'sz_wr': collections.defaultdict(list),
            'sz_hr': collections.defaultdict(list),
        } for cname in cat_names.values()
    }

    for img in gt_doc['images']:
        img_id = img['id']
        for cid, cname in cat_names.items():
            gts = gt_by_img_cat.get((img_id, cid), [])
            preds = sorted(pred_by_img_cat.get((img_id, cid), []), key=lambda x: -x[1]['score'])
            st = summary[cname]
            st['total_gt'] += len(gts)
            for g in gts:
                st['by_size'][size_bucket(g['area'])]['total_gt'] += 1
            if not gts:
                continue
            ious = iou_matrix([g['bbox'] for g in gts], [p[1]['bbox'] for p in preds])
            matched_gt = {}
            for p_local_idx, (p_global_idx, p) in enumerate(preds):
                best_g = None
                best_iou = 0.50 - 1e-12
                for g_idx in range(len(gts)):
                    if g_idx not in matched_gt and ious[g_idx, p_local_idx] >= best_iou:
                        best_iou = float(ious[g_idx, p_local_idx])
                        best_g = g_idx
                if best_g is not None:
                    matched_gt[best_g] = (p_local_idx, p_global_idx, best_iou)
                else:
                    if ious[:, p_local_idx].max() >= 0.50:
                        st['duplicate_50'] += 1

            for g_idx, g in enumerate(gts):
                sz = size_bucket(g['area'])
                gx, gy, gw, gh = g['bbox']
                gcx, gcy = gx + 0.5 * gw, gy + 0.5 * gh
                if g_idx in matched_gt:
                    p_local_idx, p_global_idx, best_iou = matched_gt[g_idx]
                    p = preds[p_local_idx][1]
                    px, py, pw, ph = p['bbox']
                    pcx, pcy = px + 0.5 * pw, py + 0.5 * ph
                    dx = abs(pcx - gcx) / max(gw, 1e-6)
                    dy = abs(pcy - gcy) / max(gh, 1e-6)
                    cs = math.hypot(dx, dy)
                    wr = pw / max(gw, 1e-6)
                    hr = ph / max(gh, 1e-6)
                    status = 'hit_75' if best_iou >= 0.75 else 'band_50_75'
                    st[status] += 1
                    st['by_size'][sz][status] += 1
                    acc[cname]['dx'].append(dx)
                    acc[cname]['dy'].append(dy)
                    acc[cname]['cs'].append(cs)
                    acc[cname]['wr'].append(wr)
                    acc[cname]['hr'].append(hr)
                    acc[cname]['sz_cs'][sz].append(cs)
                    acc[cname]['sz_wr'][sz].append(wr)
                    acc[cname]['sz_hr'][sz].append(hr)
                    if status == 'band_50_75':
                        acc[cname]['b50_75_cs'].append(cs)
                    per_gt[g['id']] = {
                        'gt_id': g['id'], 'image_id': img_id, 'file_name': img['file_name'],
                        'category': cname, 'size': sz, 'status': status,
                        'iou': best_iou, 'score': float(p['score']),
                        'global_rank': global_rank.get(p_global_idx),
                        'pred_bbox': [float(v) for v in p['bbox']],
                        'gt_bbox': [float(v) for v in g['bbox']],
                        'dx_norm': dx, 'dy_norm': dy, 'center_shift_norm': cs,
                        'w_ratio': wr, 'h_ratio': hr,
                    }
                else:
                    st['by_size'][sz]['missed_lt50'] += 1
                    max_same = float(ious[g_idx].max()) if len(preds) > 0 else 0.0
                    status = 'band_10_50' if max_same >= 0.10 else 'missed_lt10'
                    st[status] += 1
                    other_preds = [p for _, p in pred_by_img.get(img_id, []) if p['category_id'] != cid]
                    confused = False
                    if other_preds:
                        o_ious = iou_matrix([g['bbox']], [p['bbox'] for p in other_preds])
                        if o_ious.max() >= 0.50:
                            st['class_confused_50'] += 1
                            confused = True
                    per_gt[g['id']] = {
                        'gt_id': g['id'], 'image_id': img_id, 'file_name': img['file_name'],
                        'category': cname, 'size': sz, 'status': status,
                        'iou': max_same, 'score': None, 'global_rank': None,
                        'pred_bbox': None, 'gt_bbox': [float(v) for v in g['bbox']],
                        'dx_norm': None, 'dy_norm': None, 'center_shift_norm': None,
                        'w_ratio': None, 'h_ratio': None, 'class_confused_50': confused,
                    }

    for cname, st in summary.items():
        a = acc[cname]
        st['dx_norm_mean'] = float(np.mean(a['dx'])) if a['dx'] else 0.0
        st['dy_norm_mean'] = float(np.mean(a['dy'])) if a['dy'] else 0.0
        st['center_shift_norm_mean'] = float(np.mean(a['cs'])) if a['cs'] else 0.0
        st['band_50_75_center_shift_mean'] = float(np.mean(a['b50_75_cs'])) if a['b50_75_cs'] else 0.0
        st['w_ratio_mean'] = float(np.mean(a['wr'])) if a['wr'] else 0.0
        st['h_ratio_mean'] = float(np.mean(a['hr'])) if a['hr'] else 0.0
        for sz in ('small', 'medium', 'large'):
            st['by_size'][sz]['center_shift_norm_mean'] = float(np.mean(a['sz_cs'][sz])) if a['sz_cs'][sz] else 0.0
            st['by_size'][sz]['w_ratio_mean'] = float(np.mean(a['sz_wr'][sz])) if a['sz_wr'][sz] else 0.0
            st['by_size'][sz]['h_ratio_mean'] = float(np.mean(a['sz_hr'][sz])) if a['sz_hr'][sz] else 0.0

    return summary, per_gt


def compare_candidates_and_gt(base_preds: list, cond_preds: list, base_gt_map: dict, cond_gt_map: dict):
    """Compare all 110,100 raw detector candidates and all 2,182 aligned GT boxes between matched and condition."""
    assert len(base_preds) == len(cond_preds)
    same_cat = sum(a['category_id'] == b['category_id'] for a, b in zip(base_preds, cond_preds))
    score_diffs = np.array([abs(a['score'] - b['score']) for a, b in zip(base_preds, cond_preds)], dtype=float)
    box_diffs = np.array([max(abs(x - y) for x, y in zip(a['bbox'], b['bbox'])) for a, b in zip(base_preds, cond_preds)], dtype=float)

    # Compare aligned GT boxes (2,182 total)
    status_transitions = collections.Counter()
    iou_deltas = []
    score_deltas = []
    rank_shifts = []
    center_px_shifts = []
    changed_gt_cases = []

    for gid, b_row in base_gt_map.items():
        c_row = cond_gt_map[gid]
        if b_row['status'] != c_row['status']:
            status_transitions[f"{b_row['status']} -> {c_row['status']}"] += 1
        if b_row['pred_bbox'] is not None and c_row['pred_bbox'] is not None:
            d_iou = abs(c_row['iou'] - b_row['iou'])
            d_score = abs(c_row['score'] - b_row['score'])
            d_rank = abs((c_row['global_rank'] or 0) - (b_row['global_rank'] or 0))
            bx, by, bw, bh = b_row['pred_bbox']
            cx, cy, cw, ch = c_row['pred_bbox']
            d_center_px = math.hypot((cx + 0.5 * cw) - (bx + 0.5 * bw), (cy + 0.5 * ch) - (by + 0.5 * bh))
            iou_deltas.append(d_iou)
            score_deltas.append(d_score)
            rank_shifts.append(d_rank)
            center_px_shifts.append(d_center_px)
            if d_iou > 1e-5 or d_score > 1e-5 or d_rank > 0 or b_row['status'] != c_row['status']:
                changed_gt_cases.append({
                    'gt_id': gid, 'file_name': b_row['file_name'], 'category': b_row['category'],
                    'size': b_row['size'], 'matched_status': b_row['status'], 'cond_status': c_row['status'],
                    'matched_iou': b_row['iou'], 'cond_iou': c_row['iou'], 'delta_iou': c_row['iou'] - b_row['iou'],
                    'matched_score': b_row['score'], 'cond_score': c_row['score'],
                    'delta_score': c_row['score'] - b_row['score'],
                    'matched_rank': b_row['global_rank'], 'cond_rank': c_row['global_rank'],
                    'center_px_shift': d_center_px,
                })

    changed_gt_cases.sort(key=lambda r: (abs(r['delta_iou']), abs(r['delta_score']), r['center_px_shift']), reverse=True)
    return {
        'total_candidates': len(base_preds),
        'same_category_candidates': int(same_cat),
        'candidate_score_abs_diff_max': float(score_diffs.max()),
        'candidate_score_abs_diff_p99': float(np.quantile(score_diffs, 0.99)),
        'candidate_score_abs_diff_gt_1e4_count': int((score_diffs > 1e-4).sum()),
        'candidate_box_px_diff_max': float(box_diffs.max()),
        'candidate_box_px_diff_p99': float(np.quantile(box_diffs, 0.99)),
        'candidate_box_px_diff_gt_0p01_count': int((box_diffs > 0.01).sum()),
        'gt_total': len(base_gt_map),
        'gt_status_transitions': dict(status_transitions),
        'gt_matched_in_both_count': len(iou_deltas),
        'gt_iou_abs_diff_max': float(max(iou_deltas)) if iou_deltas else 0.0,
        'gt_iou_abs_diff_mean': float(np.mean(iou_deltas)) if iou_deltas else 0.0,
        'gt_score_abs_diff_max': float(max(score_deltas)) if score_deltas else 0.0,
        'gt_score_abs_diff_mean': float(np.mean(score_deltas)) if score_deltas else 0.0,
        'gt_rank_shift_max': int(max(rank_shifts)) if rank_shifts else 0,
        'gt_rank_shift_nonzero_count': int(sum(1 for r in rank_shifts if r > 0)),
        'gt_center_px_shift_max': float(max(center_px_shifts)) if center_px_shifts else 0.0,
        'top_changed_gt_examples': changed_gt_cases[:15],
    }


def run_seed_diagnostic(work_root: Path, asset_dir: Path, out_dir: Path, seed: int, device: torch.device):
    """Run all 8 conditions and 4-layer attribution on a trained P3 RCMA checkpoint for one seed."""
    run_dir = work_root / f'coffee_pair{seed}_runs/coffee_pair{seed}_pilot_rcma_seed{seed}'
    weight_path = run_dir / 'best_ema_weights.pth'
    review_cfg_path = run_dir / 'review_config.yml'
    gt_path = run_dir / 'COCO_val.json'
    if not weight_path.is_file():
        raise FileNotFoundError(f'Missing trained checkpoint: {weight_path}')

    runtime = work_root / 'coffee_deim_assets/runtime/DEIM'
    if str(runtime.parent) not in sys.path:
        sys.path.insert(0, str(runtime.parent))
    if str(runtime) not in sys.path:
        sys.path.insert(0, str(runtime))
    if str(work_root) not in sys.path:
        sys.path.insert(0, str(work_root))

    from engine.core import YAMLConfig, GLOBAL_CONFIG
    from engine.misc.dist_utils import setup_seed
    # Clear previously registered classes if switching between coffee_pair43_model and coffee_pair44_model in one process
    for cls_name in ('ImageCaptionDataset', 'ImageCaptionDEIM'):
        GLOBAL_CONFIG.pop(cls_name, None)
    if f'coffee_pair{seed}_model' in sys.modules:
        model_mod = sys.modules[f'coffee_pair{seed}_model']
        for cls_name in ('ImageCaptionDataset', 'ImageCaptionDEIM'):
            GLOBAL_CONFIG[cls_name] = getattr(model_mod, cls_name)
    else:
        model_mod = __import__(f'coffee_pair{seed}_model')
    evaluate_fn = model_mod.evaluate

    seed_out = out_dir / f'seed{seed}'
    if (seed_out / f'attribution_summary_seed{seed}.json').is_file() and (seed_out / f'four_layer_trace_seed{seed}.csv').is_file():
        print(f"[Seed {seed}] Found existing completed summary, reusing {seed_out / f'attribution_summary_seed{seed}.json'}", flush=True)
        return json.loads((seed_out / f'attribution_summary_seed{seed}.json').read_text(encoding='utf-8'))

    setup_seed(seed)
    gt_doc = json.loads(gt_path.read_text(encoding='utf-8'))
    for im in gt_doc['images']:
        im.pop('image_text', None)

    vec_bank = torch.load(asset_dir / 'val367_intervention_vectors.pt', map_location='cpu', weights_only=True)
    name_to_idx = {name: i for i, name in enumerate(vec_bank['val_file_names'])}
    assert len(name_to_idx) == 367

    # Prepare loader annotation file
    seed_out = out_dir / f'seed{seed}'
    seed_out.mkdir(parents=True, exist_ok=True)
    loader_ann = copy.deepcopy(gt_doc)
    for im in loader_ann['images']:
        idx = name_to_idx[im['file_name']]
        im['image_text'] = vec_bank['matched'][idx].tolist()
    loader_ann_path = seed_out / 'loader_val.json'
    loader_ann_path.write_text(json.dumps(loader_ann), encoding='utf-8')

    cfg_dict = yaml.safe_load(review_cfg_path.read_text(encoding='utf-8'))
    cfg_dict.update(
        device=str(device), resume=None, tuning=None,
        output_dir=str(seed_out / 'unused_out'), use_swanlab=False
    )
    cfg_dict['HGNetv2']['pretrained'] = False
    cfg_dict['val_dataloader'].update(total_batch_size=16, num_workers=0, drop_last=False, shuffle=False)
    cfg_dict['val_dataloader']['dataset'].update(
        img_folder=str(work_root / 'images/val'),
        ann_file=str(loader_ann_path)
    )
    diag_cfg_path = seed_out / 'diag_config.yml'
    diag_cfg_path.write_text(yaml.safe_dump(cfg_dict, sort_keys=False), encoding='utf-8')

    cfg = YAMLConfig(str(diag_cfg_path))
    model = cfg.model.to(device)
    ckpt = torch.load(weight_path, map_location='cpu', weights_only=True)
    model.load_state_dict(ckpt['model'], strict=True)
    ckpt_sha = sha256_file(weight_path)
    del ckpt

    model.eval()
    before_digest = state_digest(model)
    criterion = cfg.criterion.to(device)
    criterion.set_model(model)
    criterion.set_epoch(0)
    postprocessor = cfg.postprocessor.to(device)
    val_loader = cfg.val_dataloader

    tracer = FourLayerTracer(model)
    collector = Collector()

    all_predictions = {c: [] for c in CONDITIONS}
    layer_records = {c: [] for c in CONDITIONS}
    id_to_filename = {im['id']: im['file_name'] for im in gt_doc['images']}

    t0 = time.monotonic()
    for batch_idx, (samples, targets) in enumerate(val_loader):
        image_ids = [int(t['image_id'].item()) for t in targets]
        val_indices = [name_to_idx[id_to_filename[iid]] for iid in image_ids]

        cond_vectors = {
            'matched': vec_bank['matched'][val_indices],
            'repeat': vec_bank['matched'][val_indices],
            'similar_mismatch': vec_bank['similar_mismatch'][val_indices],
            'shuffled': vec_bank['shuffled'][val_indices],
            'mean': vec_bank['mean'].unsqueeze(0).expand(len(image_ids), -1),
            'contradictory_symptom': vec_bank['contradictory_symptom'][val_indices],
            'contradictory_4attr': vec_bank['contradictory_4attr'][val_indices],
            'branch_off': vec_bank['matched'][val_indices],
        }

        tracer.begin_batch()
        for cond in CONDITIONS:
            tracer.begin_condition(cond)
            cond_targets = [
                dict(t, image_text=vec) for t, vec in zip(targets, cond_vectors[cond], strict=True)
            ]
            evaluate_fn(model, criterion, postprocessor, [(samples, cond_targets)], collector, device, yolo_metrice=False)
            assert tracer.last_record is not None
            rec = tracer.last_record
            for i_local, iid in enumerate(image_ids):
                res = collector.results[iid]
                for box, label, score in zip(res['boxes'].cpu().tolist(), res['labels'].cpu().tolist(), res['scores'].cpu().tolist(), strict=True):
                    all_predictions[cond].append({
                        'image_id': iid,
                        'category_id': int(label),
                        'bbox': [box[0], box[1], box[2] - box[0], box[3] - box[1]],
                        'score': float(score),
                    })
                row_trace = {'seed': seed, 'condition': cond, 'image_id': iid, 'file_name': id_to_filename[iid], 'alpha': rec['alpha']}
                for k, v in rec.items():
                    if isinstance(v, list):
                        row_trace[k] = v[i_local]
                layer_records[cond].append(row_trace)
        print(f"[Seed {seed}] Batch {batch_idx + 1}/{len(val_loader)} traced across all 8 conditions.", flush=True)

    after_digest = state_digest(model)
    tracer.close()
    assert before_digest == after_digest, 'Model parameters or buffers mutated during inference!'
    assert all_predictions['matched'] == all_predictions['repeat'], 'Deterministic repeat check failed!'

    # Aggregate 4-layer metrics, COCO APs, and box-level GT alignments
    trace_fields = [
        'text_l2', 'text_cos_vs_matched', 'text_l2_vs_matched',
        'query_rms', 'query_cos_vs_matched', 'query_rel_l2_vs_matched',
        'key_rms', 'attention_logits_rms', 'attention_mean', 'attention_std',
        'attention_rms_delta_vs_matched', 'attention_max_delta_vs_matched',
        'feature_in_rms', 'delta_before_alpha_rms', 'applied_residual_rel_l2', 'computed_residual_rel_l2',
        'p3_out_rel_l2_vs_matched', 'p3_out_max_abs_vs_matched',
        'decoder_logits_rms_delta_vs_matched', 'decoder_logits_max_abs_vs_matched',
        'decoder_prob_mean_abs_vs_matched', 'decoder_prob_max_abs_vs_matched',
        'decoder_box_norm_max_abs_vs_matched',
    ]

    coco_by_cond = {}
    layer_summary_by_cond = {}
    box_audit_by_cond = {}
    gt_maps_by_cond = {}
    pairwise_vs_matched = {}

    for cond in CONDITIONS:
        coco_by_cond[cond] = coco_eval_metrics(gt_doc, all_predictions[cond])
        rows = layer_records[cond]
        layer_summary_by_cond[cond] = {
            'alpha': rows[0]['alpha'],
            **{
                f: {
                    'mean': float(statistics.mean(r[f] for r in rows)),
                    'std': float(statistics.stdev(r[f] for r in rows)),
                    'min': float(min(r[f] for r in rows)),
                    'max': float(max(r[f] for r in rows)),
                } for f in trace_fields
            }
        }
        box_summary, per_gt = match_gt_boxes(gt_doc, all_predictions[cond], score_thr=0.25)
        box_audit_by_cond[cond] = box_summary
        gt_maps_by_cond[cond] = per_gt

    for cond in CONDITIONS:
        if cond == 'matched':
            continue
        pairwise_vs_matched[cond] = compare_candidates_and_gt(
            all_predictions['matched'], all_predictions[cond],
            gt_maps_by_cond['matched'], gt_maps_by_cond[cond]
        )

    # Save per-image 4-layer CSV and predictions
    all_trace_rows = [r for cond in CONDITIONS for r in layer_records[cond]]
    with (seed_out / f'four_layer_trace_seed{seed}.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, list(all_trace_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_trace_rows)

    with gzip.open(seed_out / f'predictions_8conditions_seed{seed}.json.gz', 'wt', encoding='utf-8', compresslevel=3) as f:
        json.dump(all_predictions, f, separators=(',', ':'))

    seed_summary = {
        'seed': seed,
        'checkpoint_path': str(weight_path.relative_to(work_root).as_posix()),
        'checkpoint_sha256': ckpt_sha,
        'frozen_state_sha256': before_digest,
        'state_unchanged_after_inference': True,
        'repeat_predictions_bitwise_equal': True,
        'val_images': 367,
        'val_gt_boxes': len(gt_doc['annotations']),
        'elapsed_seconds': time.monotonic() - t0,
        'conditions': list(CONDITIONS),
        'coco_metrics': coco_by_cond,
        'four_layer_summaries': layer_summary_by_cond,
        'box_geometry_audits_conf25': box_audit_by_cond,
        'pairwise_intervention_vs_matched': pairwise_vs_matched,
    }
    (seed_out / f'attribution_summary_seed{seed}.json').write_text(
        json.dumps(seed_summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'
    )
    loader_ann_path.unlink(missing_ok=True)
    return seed_summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--work-root', type=Path, required=True)
    parser.add_argument('--asset-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[43, 44])
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda':
        raise RuntimeError('CUDA GPU is required for 3090 attribution diagnostic.')

    work_dir = args.output_dir / 'attribution_runs'
    work_dir.mkdir(parents=True, exist_ok=True)

    summaries = {}
    for seed in args.seeds:
        print(f"=== STARTING 4-LAYER ATTRIBUTION FOR SEED {seed} ===", flush=True)
        summaries[str(seed)] = run_seed_diagnostic(args.work_root, args.asset_dir, work_dir, seed, device)

    combined = {
        'protocol': 'Coffee_RCMA_FourLayer_Attribution_v1_20261124',
        'completed_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'gpu_name': torch.cuda.get_device_name(0),
        'torch_version': torch.__version__,
        'seeds': args.seeds,
        'conditions': list(CONDITIONS),
        'condition_labels': CONDITION_LABELS,
        'per_seed': summaries,
        'test_evaluated': False,
    }
    summary_path = work_dir / 'four_layer_attribution_summary.json'
    summary_path.write_text(json.dumps(combined, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    # Package results zip into Syncthing output dir
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    seed_tag = '_'.join(f's{s}' for s in args.seeds)
    zip_name = f'coffee_rcma_attribution_{seed_tag}_{stamp}_results.zip'
    tmp_zip = args.output_dir / ('.syncthing.' + zip_name + '.tmp')
    final_zip = args.output_dir / zip_name

    with zipfile.ZipFile(tmp_zip, 'w', zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        z.write(summary_path, 'four_layer_attribution_summary.json')
        for path in sorted(args.asset_dir.glob('*')):
            if path.is_file():
                z.write(path, 'assets/' + path.name)
        for seed in args.seeds:
            sdir = work_dir / f'seed{seed}'
            for path in sorted(sdir.glob('*')):
                if path.is_file() and path.name != 'diag_config.yml':
                    z.write(path, f'seed{seed}/' + path.name)
    with zipfile.ZipFile(tmp_zip) as z:
        assert z.testzip() is None
    os.replace(tmp_zip, final_zip)
    print(f"ATTRIBUTION_RESULTS_READY {final_zip}", flush=True)


if __name__ == '__main__':
    main()
