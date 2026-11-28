"""Action B (Validation & Train Split ONLY, test_evaluated=False):
1. Positive Control on 367 validation images (frozen 100-epoch s42_paired):
   Controlled scaling of RCMA query logit gain (q_mul) and residual gate (alpha_override)
   under matched vs contradictory_4attr text, measuring RMS(ΔA), ΔP3_rel, box status flips,
   center shifts, and validation mAP50-95.
2. Direct Backward Gradient Norm Measurement (s42/s43/s44 paired, at both fresh init and
   100-epoch checkpoint) over 5 real training batches (no optimizer.step, no checkpoint writes).
"""
from __future__ import annotations

from pathlib import Path
import argparse
import contextlib
import copy
import datetime
import io
import json
import math
import os
import shutil
import sys
import time

import numpy as np
import torch
import yaml

os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

ASSET_DIR = Path(__file__).resolve().parent
DEFAULT_WORK_ROOT = ASSET_DIR.parent
NAMES = ['roya', 'coco', 'minador']


def write_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def atomic_copy(src: Path, dst_dir: Path, dst_name: str | None = None):
    dst_dir.mkdir(parents=True, exist_ok=True)
    name = dst_name or src.name
    tmp = dst_dir / ('.syncthing.' + name + '.tmp')
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst_dir / name)
    print('SYNCED:', dst_dir / name, flush=True)


def evaluate_coco_ap(gt_doc: dict, predictions: list[dict]) -> dict:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt = copy.deepcopy(gt_doc)
    preds = copy.deepcopy(predictions)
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
        ev = COCOeval(coco, dt, 'bbox')
        ev.params.maxDets = [1, 10, 300]
        ev.params.catIds = [0, 1, 2]
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    p = ev.eval['precision']

    def mv(arr):
        arr = arr[arr >= 0]
        return float(arr.mean()) if arr.size else None

    return {
        'AP50_95': mv(p[:, :, :, 0, -1]),
        'AP50': mv(p[np.isclose(ev.params.iouThrs, 0.5), :, :, 0, -1]),
        'AP75': mv(p[np.isclose(ev.params.iouThrs, 0.75), :, :, 0, -1]),
    }


@contextlib.contextmanager
def override_rcma_scaling(rcma, q_mul: float, alpha_override: float | None, record_store: dict):
    """Temporarily replace rcma.forward to apply controlled query scaling and alpha override,
    recording intermediate logits, attention A, P3_in, and P3_out per batch."""
    orig_forward = rcma.forward

    def scaled_forward(x: torch.Tensor, text_feature: torch.Tensor | None = None) -> torch.Tensor:
        if text_feature is None:
            return x
        tf = rcma._check_text_feature(x, text_feature)
        query = (rcma.query(tf) * float(q_mul)).view(x.shape[0], rcma.attn_dim, 1, 1)
        key = rcma.key(x)
        base_value = rcma.value_dw(rcma.value_pw(x))
        edge = x - rcma.edge_pool(x)
        edge_value = rcma.edge_dw(rcma.edge_pw(edge))
        value = rcma.value_fuse(torch.cat((base_value, edge_value), dim=1))
        logits = (query.to(dtype=key.dtype) * key) / math.sqrt(rcma.attn_dim)
        attention = torch.sigmoid(logits)
        delta = rcma.delta(attention * value)
        if alpha_override is None:
            alpha = rcma.alpha.to(device=x.device, dtype=x.dtype)
        else:
            alpha = torch.tensor(float(alpha_override), device=x.device, dtype=x.dtype)
        out = x + alpha * delta.to(dtype=x.dtype)
        record_store['logits'].append(logits.detach().float().cpu())
        record_store['attn'].append(attention.detach().float().cpu())
        record_store['p3_in'].append(x.detach().float().cpu())
        record_store['p3_out'].append(out.detach().float().cpu())
        return out

    rcma.forward = scaled_forward
    try:
        yield
    finally:
        rcma.forward = orig_forward


@torch.no_grad()
def run_val_pass_with_scaling(model, postprocessor, val_loader, device, vec_by_img_id: dict, q_mul: float, alpha_override: float | None):
    from engine.solver.det_engine import _build_resize_pad_metadata
    from engine.solver.sample_adapter import move_samples_to_device, select_model_input_for_model

    model.eval()
    rec = {'logits': [], 'attn': [], 'p3_in': [], 'p3_out': []}
    preds = []
    with override_rcma_scaling(model.rcma, q_mul=q_mul, alpha_override=alpha_override, record_store=rec):
        for samples, targets in val_loader:
            samples = move_samples_to_device(samples, device, non_blocking=True)
            targets = move_samples_to_device(targets, device, non_blocking=True)
            images = select_model_input_for_model(samples, model=model, key='rgb')
            vecs = torch.stack([vec_by_img_id[int(t['image_id'].item())] for t in targets]).to(
                device=device, dtype=torch.float32
            )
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
                    preds.append({
                        'image_id': iid,
                        'category_id': int(c),
                        'bbox': [box[0], box[1], box[2] - box[0], box[3] - box[1]],
                        'score': float(score),
                    })
    preds.sort(key=lambda r: (r['image_id'], r['category_id'], -r['score'], r['bbox'][0], r['bbox'][1]))
    return preds, rec


def measure_grad_norms(model, criterion, train_loader, device, n_batches: int = 5) -> dict:
    """Run n_batches real forward+backward passes (no optimizer.step!) and measure exact parameter gradient norms."""
    from engine.solver.sample_adapter import move_samples_to_device, select_model_input_for_model

    model.train()
    criterion.train()

    key_params = [
        'rcma.query.weight',
        'rcma.query.bias',
        'rcma.key.weight',
        'rcma.value_pw.weight',
        'rcma.value_fuse.weight',
        'rcma.delta.weight',
        'rcma.alpha_logit',
    ]
    accum = {k: {'l2': [], 'rms': []} for k in key_params}
    group_accum = {g: [] for g in ('backbone', 'encoder_non_rcma', 'decoder', 'rcma_all')}

    for bi, (samples, targets) in enumerate(train_loader):
        if bi >= n_batches:
            break
        model.zero_grad(set_to_none=True)
        samples = move_samples_to_device(samples, device, non_blocking=True)
        targets = move_samples_to_device(targets, device, non_blocking=True)
        images = select_model_input_for_model(samples, model=model, key='rgb')
        vecs = torch.stack([t['image_text'] for t in targets]).to(device=device, dtype=torch.float32)
        outputs = model(images, targets=targets, text_features=vecs)
        loss_dict = criterion(outputs, targets)
        weight_dict = getattr(criterion, 'weight_dict', {})
        losses = sum(loss_dict[k] * weight_dict.get(k, 1.0) for k in loss_dict.keys())
        losses.backward()

        named = dict(model.named_parameters())
        for k in key_params:
            p = named.get(k)
            if p is not None and p.grad is not None:
                g = p.grad.detach().float()
                accum[k]['l2'].append(float(g.norm().item()))
                accum[k]['rms'].append(float(torch.sqrt(torch.mean(g * g)).item()))

        grp_vals = {g: [] for g in group_accum}
        for name, p in model.named_parameters():
            if not p.requires_grad or p.grad is None:
                continue
            rms = float(torch.sqrt(torch.mean(p.grad.detach().float() ** 2)).item())
            if name.startswith('rcma.'):
                grp_vals['rcma_all'].append(rms)
            elif name.startswith('backbone.'):
                grp_vals['backbone'].append(rms)
            elif name.startswith('encoder.'):
                grp_vals['encoder_non_rcma'].append(rms)
            elif name.startswith('decoder.'):
                grp_vals['decoder'].append(rms)
        for g, vals in grp_vals.items():
            if vals:
                group_accum[g].append(float(np.mean(vals)))

    model.zero_grad(set_to_none=True)

    out = {
        'n_batches': n_batches,
        'rcma_params': {
            k: {
                'grad_l2_mean': float(np.mean(v['l2'])) if v['l2'] else None,
                'grad_rms_mean': float(np.mean(v['rms'])) if v['rms'] else None,
            }
            for k, v in accum.items()
        },
        'module_mean_grad_rms': {
            g: float(np.mean(vals)) if vals else None for g, vals in group_accum.items()
        },
    }
    dec_rms = out['module_mean_grad_rms'].get('decoder') or 1e-12
    q_rms = out['rcma_params']['rcma.query.weight']['grad_rms_mean'] or 0.0
    k_rms = out['rcma_params']['rcma.key.weight']['grad_rms_mean'] or 0.0
    a_rms = out['rcma_params']['rcma.alpha_logit']['grad_rms_mean'] or 0.0
    out['ratios_vs_decoder_rms'] = {
        'rcma_query_over_decoder': q_rms / dec_rms,
        'rcma_key_over_decoder': k_rms / dec_rms,
        'rcma_alpha_logit_over_decoder': a_rms / dec_rms,
    }
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work-root', type=Path, default=DEFAULT_WORK_ROOT)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--n-grad-batches', type=int, default=5)
    args = p.parse_args()

    t0 = time.time()
    work_root = args.work_root.resolve()
    out_dir = args.output_dir.resolve()
    probe_work = work_root / 'coffee_full100_runs' / 'posctrl_and_grad_audit'
    probe_work.mkdir(parents=True, exist_ok=True)

    runtime = work_root / 'coffee_deim_assets/runtime/DEIM'
    sys.path.insert(0, str(runtime.parent))
    sys.path.insert(0, str(runtime))
    sys.path.insert(0, str(work_root / 'full100_v1'))

    import coffee_full100_model
    from coffee_full100_attribution import compare_gt_matches_pair, match_predictions_to_gt
    from engine.core import YAMLConfig

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    assert device == 'cuda', 'CUDA required on 3090'

    # Load validation GT & intervention vectors (STRICTLY VAL SPLIT ONLY)
    s42_dir = work_root / 'coffee_full100_runs' / 'coffee_rcma_full100_paired_seed42'
    gt_val = json.loads((s42_dir / 'COCO_val.json').read_text(encoding='utf-8'))
    iv_bank = torch.load(work_root / 'full100_v1/val367_intervention_vectors.pt', map_location='cpu', weights_only=True)
    matched_vecs = iv_bank['matched'].float()
    contra_vecs = iv_bank['contradictory_4attr'].float()
    assert len(gt_val['images']) == 367 and matched_vecs.shape[0] == 367
    matched_map = {im['id']: matched_vecs[idx] for idx, im in enumerate(gt_val['images'])}
    contra_map = {im['id']: contra_vecs[idx] for idx, im in enumerate(gt_val['images'])}

    results = {
        'protocol': 'Action B: Validation Positive Control (alpha/query scaling) + Direct Backward Gradient Norm Audit',
        'test_evaluated': False,
        'evaluated_at': datetime.datetime.now().astimezone().isoformat(),
        'part1_val_positive_control_s42_paired': [],
        'part2_direct_backward_grad_norms': {},
    }

    # --- PART 1: Validation Positive Control on frozen 100-epoch s42_paired ---
    print('=== PART 1: VALIDATION POSITIVE CONTROL (s42_paired, 367 val images) ===', flush=True)
    cfg_dict = yaml.safe_load((s42_dir / 'review_config.yml').read_text(encoding='utf-8'))
    cfg_dict['device'] = device
    cfg_dict['resume'] = None
    cfg_dict['HGNetv2']['pretrained'] = False
    cfg_dict['val_dataloader']['total_batch_size'] = 16
    cfg_dict['val_dataloader']['num_workers'] = 0
    cfg_dict['val_dataloader']['shuffle'] = False
    tmp_cfg = probe_work / 'posctrl_val_s42.yml'
    tmp_cfg.write_text(yaml.safe_dump(cfg_dict, sort_keys=False), encoding='utf-8')

    fresh = YAMLConfig(str(tmp_cfg))
    model = fresh.model.to(device)
    ckpt = torch.load(s42_dir / 'best_ema_weights.pth', map_location='cpu', weights_only=True)
    sd = ckpt.get('ema', {}).get('module') or ckpt.get('model') or ckpt
    model.load_state_dict(sd, strict=True)
    val_loader = fresh.val_dataloader
    postprocessor = fresh.postprocessor
    orig_alpha = float(model.rcma.alpha.item())
    print(f'Loaded s42_paired best_ema_weights.pth (orig alpha = {orig_alpha:.6f})', flush=True)

    grid = [
        ('orig_1x', 1.0, None),
        ('alpha_0.01_q1', 1.0, 0.01),
        ('alpha_0.05_q1', 1.0, 0.05),
        ('alpha_0.20_q1', 1.0, 0.20),
        ('alpha_0.05_q20', 20.0, 0.05),
        ('alpha_0.20_q100', 100.0, 0.20),
        ('alpha_0.50_q500', 500.0, 0.50),
    ]

    for tag, q_mul, a_ov in grid:
        eff_alpha = orig_alpha if a_ov is None else a_ov
        preds_m, rec_m = run_val_pass_with_scaling(model, postprocessor, val_loader, device, matched_map, q_mul, a_ov)
        preds_c, rec_c = run_val_pass_with_scaling(model, postprocessor, val_loader, device, contra_map, q_mul, a_ov)

        # Feature metrics across batches
        logit_rms_list, da_rms_list, dp3_rel_list, branch_rel_list = [], [], [], []
        for lm, am, pin, pm, ac, pc in zip(
            rec_m['logits'], rec_m['attn'], rec_m['p3_in'], rec_m['p3_out'], rec_c['attn'], rec_c['p3_out']
        ):
            logit_rms_list.append(float(torch.sqrt(torch.mean(lm ** 2)).item()))
            da_rms_list.append(float(torch.sqrt(torch.mean((ac - am) ** 2)).item()))
            pin_rms = float(torch.sqrt(torch.mean(pin ** 2)).item()) + 1e-12
            dp3_rel_list.append(float(torch.sqrt(torch.mean((pc - pm) ** 2)).item()) / pin_rms)
            branch_rel_list.append(float(torch.sqrt(torch.mean((pm - pin) ** 2)).item()) / pin_rms)

        ap_m = evaluate_coco_ap(gt_val, preds_m)
        ap_c = evaluate_coco_ap(gt_val, preds_c)
        match_m = match_predictions_to_gt(gt_val, preds_m)[0]
        match_c = match_predictions_to_gt(gt_val, preds_c)[0]
        cmp = compare_gt_matches_pair(match_m, match_c)

        row = {
            'setting': tag,
            'q_mul': q_mul,
            'effective_alpha': eff_alpha,
            'logit_rms_matched': float(np.mean(logit_rms_list)),
            'attn_diff_rms': float(np.mean(da_rms_list)),
            'p3_text_diff_rel_rms': float(np.mean(dp3_rel_list)),
            'p3_branch_total_rel_rms': float(np.mean(branch_rel_list)),
            'matched_AP50_95_pct': ap_m['AP50_95'] * 100.0,
            'contra_AP50_95_pct': ap_c['AP50_95'] * 100.0,
            'delta_AP50_95_contra_minus_matched_pp': (ap_c['AP50_95'] - ap_m['AP50_95']) * 100.0,
            'matched_AP75_pct': ap_m['AP75'] * 100.0,
            'contra_AP75_pct': ap_c['AP75'] * 100.0,
            'gt_status_changed_count': cmp['status_changed_count'],
            'max_abs_delta_iou': cmp['max_abs_delta_iou'],
            'mean_norm_center_shift': cmp['mean_norm_center_shift'],
        }
        results['part1_val_positive_control_s42_paired'].append(row)
        print(
            f"[{tag:15s}] alpha={eff_alpha:.4f} q={q_mul:5.1f} | logit_rms={row['logit_rms_matched']:.4e} "
            f"dA_rms={row['attn_diff_rms']:.3e} dP3_rel={row['p3_text_diff_rel_rms']:.3e} | "
            f"mAP(m)={row['matched_AP50_95_pct']:.3f}% mAP(c)={row['contra_AP50_95_pct']:.3f}% "
            f"dAP={row['delta_AP50_95_contra_minus_matched_pp']:+.4f}pp | flips={row['gt_status_changed_count']}/2182",
            flush=True,
        )

    del model, fresh
    torch.cuda.empty_cache()

    # --- PART 2: Direct Backward Gradient Norm Measurement across Seeds 42, 43, 44 ---
    print('\n=== PART 2: DIRECT BACKWARD GRADIENT NORM AUDIT (Seeds 42/43/44, init vs 100ep) ===', flush=True)
    for seed in (42, 43, 44):
        run_dir = work_root / 'coffee_full100_runs' / f'coffee_rcma_full100_paired_seed{seed}'
        cfg_d = yaml.safe_load((run_dir / 'review_config.yml').read_text(encoding='utf-8'))
        cfg_d['device'] = device
        cfg_d['resume'] = None
        cfg_d['HGNetv2']['pretrained'] = False
        cfg_d['train_dataloader']['total_batch_size'] = 16
        cfg_d['train_dataloader']['num_workers'] = 0
        cfg_d['train_dataloader']['shuffle'] = False
        g_cfg = probe_work / f'grad_audit_s{seed}.yml'
        g_cfg.write_text(yaml.safe_dump(cfg_d, sort_keys=False), encoding='utf-8')

        fresh_g = YAMLConfig(str(g_cfg))
        model_g = fresh_g.model.to(device)
        criterion_g = fresh_g.criterion.to(device)
        train_loader_g = fresh_g.train_dataloader

        # State A: Freshly initialized RCMA (before 100ep training, with COCO backbone weights if available or init state)
        # Load init_weights if present, else fresh model state (which has exact alpha_init=0.001)
        g_init = measure_grad_norms(model_g, criterion_g, train_loader_g, device, n_batches=args.n_grad_batches)
        print(
            f"[Seed {seed} | fresh_init] alpha={float(model_g.rcma.alpha.item()):.6f} | "
            f"grad_rms: query={g_init['rcma_params']['rcma.query.weight']['grad_rms_mean']:.3e}, "
            f"key={g_init['rcma_params']['rcma.key.weight']['grad_rms_mean']:.3e}, "
            f"alpha_logit={g_init['rcma_params']['rcma.alpha_logit']['grad_rms_mean']:.3e}, "
            f"decoder={g_init['module_mean_grad_rms']['decoder']:.3e} | "
            f"query/decoder={g_init['ratios_vs_decoder_rms']['rcma_query_over_decoder']:.3e}",
            flush=True,
        )

        # State B: Trained 100-epoch best_ema_weights.pth
        ckpt_g = torch.load(run_dir / 'best_ema_weights.pth', map_location='cpu', weights_only=True)
        sd_g = ckpt_g.get('ema', {}).get('module') or ckpt_g.get('model') or ckpt_g
        model_g.load_state_dict(sd_g, strict=True)
        g_100ep = measure_grad_norms(model_g, criterion_g, train_loader_g, device, n_batches=args.n_grad_batches)
        print(
            f"[Seed {seed} | best_100ep] alpha={float(model_g.rcma.alpha.item()):.6f} | "
            f"grad_rms: query={g_100ep['rcma_params']['rcma.query.weight']['grad_rms_mean']:.3e}, "
            f"key={g_100ep['rcma_params']['rcma.key.weight']['grad_rms_mean']:.3e}, "
            f"alpha_logit={g_100ep['rcma_params']['rcma.alpha_logit']['grad_rms_mean']:.3e}, "
            f"decoder={g_100ep['module_mean_grad_rms']['decoder']:.3e} | "
            f"query/decoder={g_100ep['ratios_vs_decoder_rms']['rcma_query_over_decoder']:.3e}",
            flush=True,
        )

        results['part2_direct_backward_grad_norms'][f'seed{seed}'] = {
            'fresh_init': g_init,
            'best_100ep': g_100ep,
        }
        del model_g, fresh_g
        torch.cuda.empty_cache()

    results['elapsed_seconds'] = round(time.time() - t0, 2)
    out_json = probe_work / 'posctrl_and_grad_summary.json'
    write_json(out_json, results)
    atomic_copy(out_json, out_dir, 'posctrl_and_grad_summary.json')
    print(f'\nDONE in {results["elapsed_seconds"]}s! Synced to {out_dir / "posctrl_and_grad_summary.json"}', flush=True)


if __name__ == '__main__':
    main()
