"""Four-layer text attribution and cross-arm 2,182-GT-box diagnostic for 100-epoch RCMA models."""
from pathlib import Path
from collections import defaultdict
import copy
import math

import numpy as np
import torch

from coffee_full100_common import NAMES, coco_score

CONDITIONS = [
    'matched',
    'repeat',
    'similar_mismatch',
    'shuffled',
    'mean',
    'contradictory_symptom',
    'contradictory_4attr',
    'branch_off',
]


def size_bucket(area: float) -> str:
    if area < 32.0 * 32.0:
        return 'small'
    elif area < 96.0 * 96.0:
        return 'medium'
    return 'large'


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


def match_predictions_to_gt(gt_doc, predictions, score_thr=0.25):
    imgs = {im['id']: im for im in gt_doc['images']}
    gt_by_img_cls = defaultdict(list)
    all_gts = []
    for ann in gt_doc['annotations']:
        gt_by_img_cls[(ann['image_id'], ann['category_id'])].append(ann)
        all_gts.append(ann)

    pred_by_img = defaultdict(list)
    pred_by_img_cls = defaultdict(list)
    for idx, p in enumerate(predictions):
        if p['score'] >= score_thr:
            p_copy = dict(p, pred_idx=idx)
            pred_by_img[p['image_id']].append(p_copy)
            pred_by_img_cls[(p['image_id'], p['category_id'])].append(p_copy)

    gt_matches = {}
    used_preds_same_cls = set()

    for (img_id, cls_id), gts in gt_by_img_cls.items():
        preds = sorted(pred_by_img_cls.get((img_id, cls_id), []), key=lambda x: -x['score'])
        matched_gt_ids = set()
        for p in preds:
            best_iou = 0.0
            best_gt = None
            for g in gts:
                if g['id'] in matched_gt_ids:
                    continue
                iou = bbox_iou_xywh(g['bbox'], p['bbox'])
                if iou > best_iou:
                    best_iou = iou
                    best_gt = g
            if best_gt is not None and best_iou >= 0.10:
                matched_gt_ids.add(best_gt['id'])
                used_preds_same_cls.add(p['pred_idx'])
                gx, gy, gw, gh = best_gt['bbox']
                px, py, pw, ph = p['bbox']
                gcx, gcy = gx + 0.5 * gw, gy + 0.5 * gh
                pcx, pcy = px + 0.5 * pw, py + 0.5 * ph
                norm_dx = abs(pcx - gcx) / max(gw, 1e-6)
                norm_dy = abs(pcy - gcy) / max(gh, 1e-6)
                norm_center_dist = math.hypot(norm_dx, norm_dy)
                w_ratio = pw / max(gw, 1e-6)
                h_ratio = ph / max(gh, 1e-6)
                area_ratio = (pw * ph) / max(gw * gh, 1e-6)
                status = (
                    'hit_75'
                    if best_iou >= 0.75
                    else ('band_50_75' if best_iou >= 0.50 else 'low_iou_0_50')
                )
                gt_matches[best_gt['id']] = {
                    'gt_id': best_gt['id'],
                    'image_id': img_id,
                    'file_name': imgs[img_id]['file_name'],
                    'category_id': cls_id,
                    'category_name': NAMES[cls_id],
                    'gt_bbox': best_gt['bbox'],
                    'gt_area': best_gt['area'],
                    'size_bucket': size_bucket(best_gt['area']),
                    'matched': True,
                    'status': status,
                    'iou': best_iou,
                    'score': p['score'],
                    'pred_bbox': p['bbox'],
                    'norm_dx': norm_dx,
                    'norm_dy': norm_dy,
                    'norm_center_dist': norm_center_dist,
                    'w_ratio': w_ratio,
                    'h_ratio': h_ratio,
                    'area_ratio': area_ratio,
                    'abs_log_w_ratio': abs(math.log(max(w_ratio, 1e-6))),
                    'abs_log_h_ratio': abs(math.log(max(h_ratio, 1e-6))),
                    'cross_class_confused': False,
                    'confused_with_class': None,
                    'confused_iou': 0.0,
                    'confused_score': 0.0,
                }

    for g in all_gts:
        if g['id'] in gt_matches:
            continue
        img_id = g['image_id']
        cls_id = g['category_id']
        best_other_iou = 0.0
        best_other_pred = None
        for p in pred_by_img.get(img_id, []):
            if p['category_id'] == cls_id:
                continue
            iou = bbox_iou_xywh(g['bbox'], p['bbox'])
            if iou > best_other_iou:
                best_other_iou = iou
                best_other_pred = p
        cross_confused = best_other_pred is not None and best_other_iou >= 0.50
        gt_matches[g['id']] = {
            'gt_id': g['id'],
            'image_id': img_id,
            'file_name': imgs[img_id]['file_name'],
            'category_id': cls_id,
            'category_name': NAMES[cls_id],
            'gt_bbox': g['bbox'],
            'gt_area': g['area'],
            'size_bucket': size_bucket(g['area']),
            'matched': False,
            'status': 'missed',
            'iou': 0.0,
            'score': 0.0,
            'pred_bbox': None,
            'norm_dx': None,
            'norm_dy': None,
            'norm_center_dist': None,
            'w_ratio': None,
            'h_ratio': None,
            'area_ratio': None,
            'abs_log_w_ratio': None,
            'abs_log_h_ratio': None,
            'cross_class_confused': cross_confused,
            'confused_with_class': NAMES[best_other_pred['category_id']] if cross_confused else None,
            'confused_iou': best_other_iou if cross_confused else 0.0,
            'confused_score': best_other_pred['score'] if cross_confused else 0.0,
        }

    duplicate_fp = defaultdict(int)
    unmatched_fp = defaultdict(int)
    for (img_id, cls_id), preds in pred_by_img_cls.items():
        gts = gt_by_img_cls.get((img_id, cls_id), [])
        for p in preds:
            if p['pred_idx'] in used_preds_same_cls:
                continue
            max_iou = max([bbox_iou_xywh(g['bbox'], p['bbox']) for g in gts], default=0.0)
            if max_iou >= 0.50:
                duplicate_fp[NAMES[cls_id]] += 1
            else:
                unmatched_fp[NAMES[cls_id]] += 1

    return gt_matches, dict(duplicate_fp), dict(unmatched_fp)


def summarize_box_matches(gt_matches, duplicate_fp, unmatched_fp):
    records = list(gt_matches.values())

    def group_stats(subset):
        n_total = len(subset)
        if n_total == 0:
            return {'total_gt': 0}
        hit_75 = [r for r in subset if r['status'] == 'hit_75']
        band_50_75 = [r for r in subset if r['status'] == 'band_50_75']
        low_iou = [r for r in subset if r['status'] == 'low_iou_0_50']
        missed = [r for r in subset if r['status'] == 'missed']
        confused = [r for r in subset if r['cross_class_confused']]
        matched = [r for r in subset if r['matched']]

        def geom(rows):
            if not rows:
                return None
            return {
                'count': len(rows),
                'mean_iou': float(np.mean([r['iou'] for r in rows])),
                'mean_score': float(np.mean([r['score'] for r in rows])),
                'mean_norm_dx': float(np.mean([r['norm_dx'] for r in rows])),
                'mean_norm_dy': float(np.mean([r['norm_dy'] for r in rows])),
                'mean_norm_center_dist': float(np.mean([r['norm_center_dist'] for r in rows])),
                'median_norm_center_dist': float(np.median([r['norm_center_dist'] for r in rows])),
                'mean_w_ratio': float(np.mean([r['w_ratio'] for r in rows])),
                'mean_h_ratio': float(np.mean([r['h_ratio'] for r in rows])),
                'mean_abs_log_w_ratio': float(np.mean([r['abs_log_w_ratio'] for r in rows])),
                'mean_abs_log_h_ratio': float(np.mean([r['abs_log_h_ratio'] for r in rows])),
            }

        return {
            'total_gt': n_total,
            'hit_75_count': len(hit_75),
            'hit_75_rate_pct': 100.0 * len(hit_75) / n_total,
            'band_50_75_count': len(band_50_75),
            'band_50_75_rate_pct': 100.0 * len(band_50_75) / n_total,
            'hit_50_count': len(hit_75) + len(band_50_75),
            'hit_50_rate_pct': 100.0 * (len(hit_75) + len(band_50_75)) / n_total,
            'low_iou_0_50_count': len(low_iou),
            'missed_count': len(missed),
            'missed_rate_pct': 100.0 * len(missed) / n_total,
            'cross_class_confused_count': len(confused),
            'geometry_all_matched': geom(matched),
            'geometry_hit_75': geom(hit_75),
            'geometry_band_50_75': geom(band_50_75),
        }

    by_class = {cls_name: group_stats([r for r in records if r['category_name'] == cls_name]) for cls_name in NAMES}
    by_size = {sz: group_stats([r for r in records if r['size_bucket'] == sz]) for sz in ['small', 'medium', 'large']}
    by_class_and_size = {}
    for cls_name in NAMES:
        by_class_and_size[cls_name] = {
            sz: group_stats([r for r in records if r['category_name'] == cls_name and r['size_bucket'] == sz])
            for sz in ['small', 'medium', 'large']
        }
    return {
        'overall': group_stats(records),
        'by_class': by_class,
        'by_size': by_size,
        'by_class_and_size': by_class_and_size,
        'duplicate_fp_by_class': duplicate_fp,
        'unmatched_fp_by_class': unmatched_fp,
    }


def compare_gt_matches_pair(ref_matches, cur_matches):
    n_total = len(ref_matches)
    status_transitions = defaultdict(int)
    status_changed_by_class = defaultdict(int)
    iou_diffs = []
    score_diffs = []
    center_shifts = []
    top_changes = []

    for gt_id, r_ref in ref_matches.items():
        r_cur = cur_matches[gt_id]
        st_pair = f"{r_ref['status']}->{r_cur['status']}"
        status_transitions[st_pair] += 1
        if r_ref['status'] != r_cur['status']:
            status_changed_by_class[r_ref['category_name']] += 1
        d_iou = r_cur['iou'] - r_ref['iou']
        d_score = r_cur['score'] - r_ref['score']
        iou_diffs.append(d_iou)
        score_diffs.append(d_score)
        c_shift = 0.0
        if r_ref['matched'] and r_cur['matched']:
            gx, gy, gw, gh = r_ref['gt_bbox']
            px1, py1, pw1, ph1 = r_ref['pred_bbox']
            px2, py2, pw2, ph2 = r_cur['pred_bbox']
            c_shift = math.hypot(
                ((px2 + 0.5 * pw2) - (px1 + 0.5 * pw1)) / max(gw, 1e-6),
                ((py2 + 0.5 * ph2) - (py1 + 0.5 * ph1)) / max(gh, 1e-6),
            )
            center_shifts.append(c_shift)
        if abs(d_iou) > 1e-4 or abs(d_score) > 1e-4 or r_ref['status'] != r_cur['status']:
            top_changes.append(
                {
                    'gt_id': gt_id,
                    'file_name': r_ref['file_name'],
                    'category_name': r_ref['category_name'],
                    'size_bucket': r_ref['size_bucket'],
                    'ref_status': r_ref['status'],
                    'cur_status': r_cur['status'],
                    'ref_iou': r_ref['iou'],
                    'cur_iou': r_cur['iou'],
                    'delta_iou': d_iou,
                    'ref_score': r_ref['score'],
                    'cur_score': r_cur['score'],
                    'delta_score': d_score,
                    'norm_center_shift': c_shift,
                }
            )

    top_changes.sort(key=lambda x: (-abs(x['delta_iou']), -abs(x['delta_score'])))
    iou_arr = np.array(iou_diffs, dtype=np.float64)
    score_arr = np.array(score_diffs, dtype=np.float64)
    c_arr = np.array(center_shifts, dtype=np.float64) if center_shifts else np.zeros(1)
    return {
        'total_gt_boxes': n_total,
        'status_transitions': dict(status_transitions),
        'status_changed_count': int(sum(v for k, v in status_transitions.items() if k.split('->')[0] != k.split('->')[1])),
        'status_changed_by_class': dict(status_changed_by_class),
        'mean_delta_iou': float(iou_arr.mean()),
        'mean_abs_delta_iou': float(np.abs(iou_arr).mean()),
        'max_abs_delta_iou': float(np.abs(iou_arr).max()),
        'mean_delta_score': float(score_arr.mean()),
        'mean_abs_delta_score': float(np.abs(score_arr).mean()),
        'max_abs_delta_score': float(np.abs(score_arr).max()),
        'mean_norm_center_shift': float(c_arr.mean()),
        'max_norm_center_shift': float(c_arr.max()),
        'boxes_with_abs_delta_iou_gt_0p01': int((np.abs(iou_arr) > 0.01).sum()),
        'boxes_with_abs_delta_iou_gt_0p05': int((np.abs(iou_arr) > 0.05).sum()),
        'top_25_changed_boxes': top_changes[:25],
    }


def inspect_rcma_parameters(rcma_mod):
    if rcma_mod is None:
        return None
    with torch.no_grad():
        alpha = float(rcma_mod.alpha.detach().cpu().item())
        alpha_logit = float(rcma_mod.alpha_logit.detach().cpu().item())
        qw = rcma_mod.query.weight.detach().cpu()
        qb = rcma_mod.query.bias.detach().cpu()
        kw = rcma_mod.key.weight.detach().cpu()
        kb = rcma_mod.key.bias.detach().cpu()
        vw = rcma_mod.value_fuse.weight.detach().cpu()
        dw = rcma_mod.delta.weight.detach().cpu()
        db = rcma_mod.delta.bias.detach().cpu()
        return {
            'alpha': alpha,
            'alpha_logit': alpha_logit,
            'alpha_max': float(rcma_mod.alpha_max),
            'query_weight_rms': float(qw.pow(2).mean().sqrt().item()),
            'query_weight_l2': float(qw.norm().item()),
            'query_bias_rms': float(qb.pow(2).mean().sqrt().item()),
            'key_weight_rms': float(kw.pow(2).mean().sqrt().item()),
            'key_bias_rms': float(kb.pow(2).mean().sqrt().item()),
            'value_fuse_weight_rms': float(vw.pow(2).mean().sqrt().item()),
            'delta_weight_rms': float(dw.pow(2).mean().sqrt().item()),
            'delta_bias_rms': float(db.pow(2).mean().sqrt().item()),
        }


@torch.no_grad()
def run_checkpoint_attribution(
    eval_model,
    postprocessor,
    val_loader,
    gt_val,
    intervention_path: Path,
    device,
    seed: int,
    arm: str,
    checkpoint_tag: str,
    debug_cpu: bool = False,
):
    """Run 8-condition 4-layer attribution on a loaded evaluation model."""
    from engine.solver.det_engine import _build_resize_pad_metadata
    from engine.solver.sample_adapter import move_samples_to_device, select_model_input_for_model

    if eval_model.rcma is None:
        return {'enabled': False, 'arm': arm, 'seed': seed, 'checkpoint_tag': checkpoint_tag}

    bank = torch.load(intervention_path, map_location='cpu', weights_only=True)
    name_to_idx = {name: i for i, name in enumerate(bank['val_file_names'])}
    img_id_to_idx = {im['id']: name_to_idx[im['file_name']] for im in gt_val['images']}
    n_val = len(bank['val_file_names'])
    mean_expanded = bank['mean'].unsqueeze(0).expand(n_val, -1).contiguous()
    cond_vectors = {
        'matched': bank['matched'],
        'repeat': bank['matched'],
        'similar_mismatch': bank['similar_mismatch'],
        'shuffled': bank['shuffled'],
        'mean': mean_expanded,
        'contradictory_symptom': bank['contradictory_symptom'],
        'contradictory_4attr': bank['contradictory_4attr'],
        'branch_off': bank['matched'],
    }
    active_conditions = ['matched', 'contradictory_4attr', 'branch_off'] if debug_cpu else CONDITIONS

    # Allow external text_features probing even on 'visual' arm during attribution probe
    eval_model.to(device)
    eval_model._allow_external_text_probe = True
    eval_model.eval()
    rcma_mod = eval_model.rcma
    param_stats = inspect_rcma_parameters(rcma_mod)

    hook_cache = {'current_condition': 'matched'}

    def rcma_probe_hook(module, args, output):
        x = args[0]
        tf = args[1] if len(args) > 1 else None
        if tf is None:
            return
        tf_checked = module._check_text_feature(x, tf)
        q = module.query(tf_checked).view(x.shape[0], module.attn_dim, 1, 1)
        k = module.key(x)
        base_v = module.value_dw(module.value_pw(x))
        edge = x - module.edge_pool(x)
        edge_v = module.edge_dw(module.edge_pw(edge))
        v = module.value_fuse(torch.cat((base_v, edge_v), dim=1))
        attn = torch.sigmoid((q.to(dtype=k.dtype) * k) / math.sqrt(module.attn_dim))
        delta = module.delta(attn * v)
        alpha = module.alpha.to(device=x.device, dtype=x.dtype)
        if hook_cache.get('current_condition') == 'branch_off':
            mod_term = torch.zeros_like(x)
            actual_out = x
        else:
            mod_term = alpha * delta.to(dtype=x.dtype)
            actual_out = output
        hook_cache['x_in'] = x.detach().cpu()
        hook_cache['x_out'] = actual_out.detach().cpu()
        hook_cache['query'] = q.squeeze(-1).squeeze(-1).detach().cpu()
        hook_cache['attn'] = attn.detach().cpu()
        hook_cache['mod_term'] = mod_term.detach().cpu()
        if hook_cache.get('current_condition') == 'branch_off':
            return x

    handle = rcma_mod.register_forward_hook(rcma_probe_hook)
    try:
        ref_traces = {}
        ref_predictions = []
        condition_summaries = {}

        for cond_name in active_conditions:
            vec_table = cond_vectors[cond_name]
            predictions = []
            layer1_cos, layer1_l2, layer1_q_l2, layer1_q_rel = [], [], [], []
            layer2_attn_mean, layer2_attn_std, layer2_attn_diff_rms, layer2_attn_diff_max = [], [], [], []
            layer2_mod_rel_p3, layer2_p3_diff_rel, layer2_p3_diff_max = [], [], []
            layer3_logit_diff_mean, layer3_logit_diff_max, layer3_prob_diff_mean, layer3_prob_diff_max = [], [], [], []
            layer3_top1_score_diff_mean, layer3_top1_label_flip = [], []

            for samples, targets in val_loader:
                samples = move_samples_to_device(samples, device, non_blocking=True)
                targets = move_samples_to_device(targets, device, non_blocking=True)
                images = select_model_input_for_model(samples, model=eval_model, key='rgb')
                img_ids = [int(t['image_id'].item()) for t in targets]
                batch_vecs = torch.stack([vec_table[img_id_to_idx[iid]] for iid in img_ids]).to(
                    device=device, dtype=torch.float32
                )
                hook_cache.clear()
                hook_cache['current_condition'] = cond_name
                outputs = eval_model(images, text_features=batch_vecs)
                pred_logits = outputs['pred_logits'].detach().cpu()
                pred_probs = pred_logits.sigmoid()

                sizes = torch.stack([t['orig_size'] for t in targets])
                resize_pad = _build_resize_pad_metadata(targets, images)
                results = postprocessor(outputs, sizes, for_eval=True, resize_pad=resize_pad)

                x_in = hook_cache['x_in']
                x_out = hook_cache['x_out']
                q_proj = hook_cache['query']
                attn = hook_cache['attn']
                mod_term = hook_cache['mod_term']
                batch_vecs_cpu = batch_vecs.detach().cpu()

                for b_idx, (iid, res) in enumerate(zip(img_ids, results)):
                    for box, c, score in zip(
                        res['boxes'].cpu().tolist(),
                        res['labels'].cpu().tolist(),
                        res['scores'].cpu().tolist(),
                    ):
                        predictions.append(
                            {
                                'image_id': int(iid),
                                'category_id': int(c),
                                'bbox': [box[0], box[1], box[2] - box[0], box[3] - box[1]],
                                'score': float(score),
                            }
                        )

                    v_cur = batch_vecs_cpu[b_idx]
                    q_cur = q_proj[b_idx]
                    a_cur = attn[b_idx]
                    xin_cur = x_in[b_idx]
                    xout_cur = x_out[b_idx]
                    mod_cur = mod_term[b_idx]
                    logits_cur = pred_logits[b_idx]
                    probs_cur = pred_probs[b_idx]

                    xin_rms = float(xin_cur.pow(2).mean().sqrt().item())
                    mod_rms = float(mod_cur.pow(2).mean().sqrt().item())
                    mod_rel = mod_rms / max(xin_rms, 1e-12)
                    a_mean = float(a_cur.mean().item())
                    a_std = float(a_cur.std().item())

                    if cond_name == 'matched':
                        ref_traces[iid] = {
                            'v': v_cur,
                            'q': q_cur,
                            'a_mean': a_mean,
                            'a_std': a_std,
                            'a_tensor': a_cur,
                            'xout_tensor': xout_cur,
                            'xin_rms': xin_rms,
                            'mod_rel': mod_rel,
                            'logits': logits_cur,
                            'probs': probs_cur,
                        }
                        cos_val, l2_val, q_l2_val, q_rel_val = 1.0, 0.0, 0.0, 0.0
                        a_diff_rms, a_diff_max, p3_diff_rel, p3_diff_max = 0.0, 0.0, 0.0, 0.0
                        l_diff_mean, l_diff_max, p_diff_mean, p_diff_max = 0.0, 0.0, 0.0, 0.0
                        top1_s_diff, top1_flip = 0.0, 0.0
                    else:
                        ref = ref_traces[iid]
                        v_ref = ref['v']
                        q_ref = ref['q']
                        if v_cur.norm().item() < 1e-8:
                            cos_val = 0.0
                        else:
                            cos_val = float(
                                torch.dot(v_ref, v_cur).item()
                                / max(v_ref.norm().item() * v_cur.norm().item(), 1e-12)
                            )
                        l2_val = float((v_cur - v_ref).norm().item())
                        q_l2_val = float((q_cur - q_ref).norm().item())
                        q_rel_val = q_l2_val / max(float(q_ref.norm().item()), 1e-12)

                        da = (a_cur - ref['a_tensor']).abs()
                        a_diff_rms = float(da.pow(2).mean().sqrt().item())
                        a_diff_max = float(da.max().item())

                        dx = (xout_cur - ref['xout_tensor']).abs()
                        p3_diff_rms = float(dx.pow(2).mean().sqrt().item())
                        p3_diff_rel = p3_diff_rms / max(ref['xin_rms'], 1e-12)
                        p3_diff_max = float(dx.max().item())

                        dl = (logits_cur - ref['logits']).abs()
                        dp = (probs_cur - ref['probs']).abs()
                        l_diff_mean = float(dl.mean().item())
                        l_diff_max = float(dl.max().item())
                        p_diff_mean = float(dp.mean().item())
                        p_diff_max = float(dp.max().item())

                        ref_max_p, ref_max_c = ref['probs'].max(dim=-1)
                        cur_max_p, cur_max_c = probs_cur.max(dim=-1)
                        top1_Idx = int(ref_max_p.argmax().item())
                        top1_s_diff = float(abs(cur_max_p[top1_Idx] - ref_max_p[top1_Idx]).item())
                        top1_flip = float((cur_max_c != ref_max_c).float().mean().item())

                    layer1_cos.append(cos_val)
                    layer1_l2.append(l2_val)
                    layer1_q_l2.append(q_l2_val)
                    layer1_q_rel.append(q_rel_val)
                    layer2_attn_mean.append(a_mean)
                    layer2_attn_std.append(a_std)
                    layer2_attn_diff_rms.append(a_diff_rms)
                    layer2_attn_diff_max.append(a_diff_max)
                    layer2_mod_rel_p3.append(mod_rel)
                    layer2_p3_diff_rel.append(p3_diff_rel)
                    layer2_p3_diff_max.append(p3_diff_max)
                    layer3_logit_diff_mean.append(l_diff_mean)
                    layer3_logit_diff_max.append(l_diff_max)
                    layer3_prob_diff_mean.append(p_diff_mean)
                    layer3_prob_diff_max.append(p_diff_max)
                    layer3_top1_score_diff_mean.append(top1_s_diff)
                    layer3_top1_label_flip.append(top1_flip)

            if cond_name == 'matched':
                ref_predictions = copy.deepcopy(predictions)

            coco_res = coco_score(gt_val, predictions)
            gt_matches, dup_fp, unm_fp = match_predictions_to_gt(gt_val, predictions, score_thr=0.25)
            box_diag = summarize_box_matches(gt_matches, dup_fp, unm_fp)
            if cond_name == 'matched':
                ref_gt_matches = gt_matches
                box_shift = compare_gt_matches_pair(ref_gt_matches, gt_matches)
            else:
                box_shift = compare_gt_matches_pair(ref_gt_matches, gt_matches)

            condition_summaries[cond_name] = {
                'condition': cond_name,
                'layer1_text_and_query': {
                    'clip_cos_to_matched_mean': float(np.mean(layer1_cos)),
                    'clip_l2_to_matched_mean': float(np.mean(layer1_l2)),
                    'rcma_query64_l2_diff_mean': float(np.mean(layer1_q_l2)),
                    'rcma_query64_rel_diff_mean': float(np.mean(layer1_q_rel)),
                },
                'layer2_rcma_p3_feature': {
                    'rcma_alpha': param_stats['alpha'],
                    'sigmoid_attn_mean': float(np.mean(layer2_attn_mean)),
                    'sigmoid_attn_spatial_std_mean': float(np.mean(layer2_attn_std)),
                    'sigmoid_attn_diff_to_matched_rms_mean': float(np.mean(layer2_attn_diff_rms)),
                    'sigmoid_attn_diff_to_matched_max_mean': float(np.mean(layer2_attn_diff_max)),
                    'rcma_residual_to_p3in_rms_ratio_mean': float(np.mean(layer2_mod_rel_p3)),
                    'p3out_diff_to_matched_rel_rms_mean': float(np.mean(layer2_p3_diff_rel)),
                    'p3out_diff_to_matched_max_abs_mean': float(np.mean(layer2_p3_diff_max)),
                },
                'layer3_decoder_scores': {
                    'logit_abs_diff_to_matched_mean': float(np.mean(layer3_logit_diff_mean)),
                    'logit_abs_diff_to_matched_max_mean': float(np.mean(layer3_logit_diff_max)),
                    'prob_abs_diff_to_matched_mean': float(np.mean(layer3_prob_diff_mean)),
                    'prob_abs_diff_to_matched_max_mean': float(np.mean(layer3_prob_diff_max)),
                    'top1_query_prob_abs_diff_mean': float(np.mean(layer3_top1_score_diff_mean)),
                    'query_label_flip_rate_mean': float(np.mean(layer3_top1_label_flip)),
                },
                'layer4_boxes_and_ap': {
                    'AP50_95_pct': 100.0 * coco_res['AP50_95'],
                    'AP50_pct': 100.0 * coco_res['AP50'],
                    'AP75_pct': 100.0 * coco_res['AP75'],
                    'AP_small_pct': 100.0 * coco_res['AP_small'],
                    'per_class_pct': [
                        {
                            'name': c['name'],
                            'AP50_95_pct': 100.0 * c['AP50_95'],
                            'AP50_pct': 100.0 * c['AP50'],
                            'AP75_pct': 100.0 * c['AP75'],
                        }
                        for c in coco_res['per_class']
                    ],
                    'box_alignment_summary': box_diag if cond_name == 'matched' else None,
                    'box_shift_vs_matched': box_shift,
                },
            }

        ref_ap = condition_summaries['matched']['layer4_boxes_and_ap']
        for cond_name, cs in condition_summaries.items():
            ap = cs['layer4_boxes_and_ap']
            ap['delta_AP50_95_pp_vs_matched'] = ap['AP50_95_pct'] - ref_ap['AP50_95_pct']
            ap['delta_AP50_pp_vs_matched'] = ap['AP50_pct'] - ref_ap['AP50_pct']
            ap['delta_AP75_pp_vs_matched'] = ap['AP75_pct'] - ref_ap['AP75_pct']

        return {
            'enabled': True,
            'seed': seed,
            'arm': arm,
            'checkpoint_tag': checkpoint_tag,
            'rcma_parameter_inspection': param_stats,
            'conditions': condition_summaries,
        }
    finally:
        handle.remove()
        eval_model._allow_external_text_probe = False
        eval_model.cpu()
