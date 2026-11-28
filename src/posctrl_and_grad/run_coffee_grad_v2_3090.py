"""Action B-v2 (20-second Exact Training-Loss Backward Gradient Norm Re-Audit, test_evaluated=False):
Fixes every point raised by Codex independent audit:
1. Uses exact DEIM training loss `sum(loss_dict.values())` (matching engine/solver/det_engine.py, NO double weight_dict).
2. Initializes `coco_init` via `initialize_full_coco(model, official_deim_hgnetv2_m_coco.pth, work_root, False, seed=seed)`
   so it matches the exact initial training state of each seed.
3. Caches the exact same 5 deterministic training batches (no random flip randomness between init and 100ep).
4. Reports both per-batch mean and sample SD, exact best_ema checkpoint epoch, and both param-mean RMS and global L2/sqrt(N) RMS for decoder.
"""
from __future__ import annotations

from pathlib import Path
import argparse
import datetime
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


def stats_mean_sd(vals: list[float]) -> dict:
    arr = np.array(vals, dtype=np.float64)
    return {
        'mean': float(arr.mean()),
        'sd': float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        'per_batch': [float(x) for x in arr.tolist()],
    }


def measure_grad_norms_exact(model, criterion, cached_batches, epoch_step: int, device, epoch_idx: int, rng_snapshot: tuple) -> dict:
    """Run exact DEIM training loss `criterion(outputs, targets, **metas)` + `sum(loss_dict.values()).backward()`
    on identical cached batches with identical CPU/CUDA RNG state for paired denoising noise."""
    from engine.solver.sample_adapter import move_samples_to_device, select_model_input_for_model

    cpu_rng, cuda_rng = rng_snapshot
    torch.set_rng_state(cpu_rng)
    torch.cuda.set_rng_state_all(cuda_rng)

    if hasattr(criterion, 'set_model'):
        criterion.set_model(model)
    if hasattr(criterion, 'set_epoch'):
        criterion.set_epoch(int(epoch_idx))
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
    group_param_mean_rms = {g: [] for g in ('backbone', 'encoder_non_rcma', 'decoder', 'rcma_all')}
    group_global_rms = {g: [] for g in ('backbone', 'encoder_non_rcma', 'decoder', 'rcma_all')}
    batch_losses = []

    for step_i, (samples_cpu, targets_cpu) in enumerate(cached_batches):
        model.zero_grad(set_to_none=True)
        samples = move_samples_to_device(samples_cpu, device, non_blocking=True)
        targets = move_samples_to_device(targets_cpu, device, non_blocking=True)
        images = select_model_input_for_model(samples, model=model, key='rgb')
        vecs = torch.stack([t['image_text'] for t in targets]).to(device=device, dtype=torch.float32)

        global_step = int(epoch_idx) * int(epoch_step) + step_i
        metas = dict(epoch=int(epoch_idx), step=step_i, global_step=global_step, epoch_step=int(epoch_step))

        outputs = model(images, targets=targets, text_features=vecs)
        loss_dict = criterion(outputs, targets, **metas)
        # EXACT match to DEIM engine/solver/det_engine.py line 387-388:
        loss = sum(loss_dict.values())
        assert torch.isfinite(loss), f'Nonfinite loss at epoch={epoch_idx} step={step_i}'
        batch_losses.append(float(loss.detach().item()))
        loss.backward()

        named = dict(model.named_parameters())
        for k in key_params:
            p = named.get(k)
            if p is not None and p.grad is not None:
                g = p.grad.detach().float()
                accum[k]['l2'].append(float(g.norm().item()))
                accum[k]['rms'].append(float(torch.sqrt(torch.mean(g * g)).item()))

        grp_rms_list = {g: [] for g in group_param_mean_rms}
        grp_sq_sum = {g: 0.0 for g in group_global_rms}
        grp_numel = {g: 0 for g in group_global_rms}
        for name, p in model.named_parameters():
            if not p.requires_grad or p.grad is None:
                continue
            g = p.grad.detach().float()
            sq = float(torch.sum(g * g).item())
            n = g.numel()
            rms = math.sqrt(sq / max(n, 1))
            if name.startswith('rcma.'):
                grp = 'rcma_all'
            elif name.startswith('backbone.'):
                grp = 'backbone'
            elif name.startswith('encoder.'):
                grp = 'encoder_non_rcma'
            elif name.startswith('decoder.'):
                grp = 'decoder'
            else:
                continue
            grp_rms_list[grp].append(rms)
            grp_sq_sum[grp] += sq
            grp_numel[grp] += n

        for grp in group_param_mean_rms:
            if grp_rms_list[grp]:
                group_param_mean_rms[grp].append(float(np.mean(grp_rms_list[grp])))
                group_global_rms[grp].append(math.sqrt(grp_sq_sum[grp] / max(grp_numel[grp], 1)))

    model.zero_grad(set_to_none=True)

    dec_pm = stats_mean_sd(group_param_mean_rms['decoder'])
    dec_gl = stats_mean_sd(group_global_rms['decoder'])
    q_rms = stats_mean_sd(accum['rcma.query.weight']['rms'])
    k_rms = stats_mean_sd(accum['rcma.key.weight']['rms'])
    a_rms = stats_mean_sd(accum['rcma.alpha_logit']['rms'])

    return {
        'n_batches': len(cached_batches),
        'loss_formula': 'sum(loss_dict.values())  # exact match to DEIM det_engine.py',
        'total_loss': stats_mean_sd(batch_losses),
        'rcma_alpha_value': float(model.rcma.alpha.item()),
        'rcma_params': {
            k: {
                'grad_l2': stats_mean_sd(v['l2']),
                'grad_rms': stats_mean_sd(v['rms']),
            }
            for k, v in accum.items()
        },
        'module_param_mean_grad_rms': {
            g: stats_mean_sd(vals) for g, vals in group_param_mean_rms.items()
        },
        'module_global_grad_rms': {
            g: stats_mean_sd(vals) for g, vals in group_global_rms.items()
        },
        'ratios_vs_decoder_param_mean_rms': {
            'rcma_query_over_decoder': q_rms['mean'] / max(dec_pm['mean'], 1e-12),
            'rcma_key_over_decoder': k_rms['mean'] / max(dec_pm['mean'], 1e-12),
            'rcma_alpha_logit_over_decoder': a_rms['mean'] / max(dec_pm['mean'], 1e-12),
        },
        'ratios_vs_decoder_global_rms': {
            'rcma_query_over_decoder': q_rms['mean'] / max(dec_gl['mean'], 1e-12),
            'rcma_key_over_decoder': k_rms['mean'] / max(dec_gl['mean'], 1e-12),
            'rcma_alpha_logit_over_decoder': a_rms['mean'] / max(dec_gl['mean'], 1e-12),
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work-root', type=Path, default=DEFAULT_WORK_ROOT)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--n-grad-batches', type=int, default=5)
    args = p.parse_args()

    t0 = time.time()
    work_root = args.work_root.resolve()
    out_dir = args.output_dir.resolve()
    probe_work = work_root / 'coffee_full100_runs' / 'grad_audit_v2'
    probe_work.mkdir(parents=True, exist_ok=True)

    runtime = work_root / 'coffee_deim_assets/runtime/DEIM'
    sys.path.insert(0, str(runtime.parent))
    sys.path.insert(0, str(runtime))
    sys.path.insert(0, str(work_root / 'full100_v1'))

    import coffee_full100_model
    from coffee_full100_checks import initialize_full_coco
    from engine.core import YAMLConfig
    from engine.misc import dist_utils

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    assert device == 'cuda', 'CUDA required on 3090'
    coco_weight = work_root / 'coffee_deim_assets/official_deim_hgnetv2_m_coco.pth'
    assert coco_weight.is_file(), f'Missing {coco_weight}'

    results = {
        'protocol': 'Action B-v2: Exact DEIM Training-Loss Backward Gradient Norm Re-Audit (test_evaluated=False)',
        'test_evaluated': False,
        'evaluated_at': datetime.datetime.now().astimezone().isoformat(),
        'loss_formula': 'sum(loss_dict.values()) (matches engine/solver/det_engine.py, no double weight_dict)',
        'init_protocol': 'initialize_full_coco(model, official_deim_hgnetv2_m_coco.pth, work_root, False, seed=seed)',
        'denominator_definitions': {
            'param_mean_rms': 'unweighted mean of per-parameter RMS sqrt(mean(g^2)) across all trainable decoder params',
            'global_rms': 'global RMS sqrt(sum(||g||_2^2) / sum(numel)) across all trainable decoder params',
        },
        'seeds': {},
    }

    for seed in (42, 43, 44):
        run_dir = work_root / 'coffee_full100_runs' / f'coffee_rcma_full100_paired_seed{seed}'
        cfg_d = yaml.safe_load((run_dir / 'review_config.yml').read_text(encoding='utf-8'))
        cfg_d['device'] = device
        cfg_d['resume'] = None
        cfg_d['HGNetv2']['pretrained'] = False
        cfg_d['train_dataloader']['total_batch_size'] = 16
        cfg_d['train_dataloader']['num_workers'] = 0
        cfg_d['train_dataloader']['shuffle'] = False
        g_cfg = probe_work / f'grad_v2_s{seed}.yml'
        g_cfg.write_text(yaml.safe_dump(cfg_d, sort_keys=False), encoding='utf-8')

        dist_utils.setup_seed(seed)
        fresh = YAMLConfig(str(g_cfg))
        # IMPORTANT: keep model on CPU during initialize_full_coco (which asserts torch.equal against CPU tensors)!
        model = fresh.model.cpu()
        criterion = fresh.criterion.to(device)

        # State A: Exact per-seed training initial state (official COCO weights + matched 3-class head + RCMA seed)
        init_info = initialize_full_coco(model, coco_weight, work_root, False, seed=seed)
        saved_init_path = run_dir / 'initialization.json'
        assert saved_init_path.is_file(), f'Missing {saved_init_path}'
        saved_init = json.loads(saved_init_path.read_text(encoding='utf-8'))
        for k_sha in ('shared_initial_sha256', 'class_head_initial_sha256', 'new_RCMA_initial_sha256'):
            assert init_info[k_sha] == saved_init[k_sha], f'SHA mismatch on {k_sha} for seed {seed}'
        model = model.to(device)

        # Cache identical real training batches once per seed AFTER RNG seed restoration in initialize_full_coco
        train_loader = fresh.train_dataloader
        epoch_step = len(train_loader)
        cached_batches = []
        for bi, (samples, targets) in enumerate(train_loader):
            if bi >= args.n_grad_batches:
                break
            cached_batches.append((samples, targets))
        assert len(cached_batches) == args.n_grad_batches, f'Expected {args.n_grad_batches} batches, got {len(cached_batches)}'

        rng_snapshot = (
            torch.get_rng_state().clone(),
            [s.clone() for s in torch.cuda.get_rng_state_all()],
        )

        g_coco_init = measure_grad_norms_exact(model, criterion, cached_batches, epoch_step, device, epoch_idx=0, rng_snapshot=rng_snapshot)
        print(
            f"[Seed {seed} | coco_init ] loss={g_coco_init['total_loss']['mean']:.3f} | "
            f"query_rms={g_coco_init['rcma_params']['rcma.query.weight']['grad_rms']['mean']:.3e} ± {g_coco_init['rcma_params']['rcma.query.weight']['grad_rms']['sd']:.2e} | "
            f"key_rms={g_coco_init['rcma_params']['rcma.key.weight']['grad_rms']['mean']:.3e} | "
            f"q/dec(pm)={g_coco_init['ratios_vs_decoder_param_mean_rms']['rcma_query_over_decoder']:.3e} "
            f"q/dec(gl)={g_coco_init['ratios_vs_decoder_global_rms']['rcma_query_over_decoder']:.3e}",
            flush=True,
        )

        # State B: Trained 100-epoch best_ema_weights.pth (exact 'epoch' key written by run_coffee_full100_one.py line 768)
        ckpt = torch.load(run_dir / 'best_ema_weights.pth', map_location='cpu', weights_only=True)
        assert 'epoch' in ckpt and isinstance(ckpt['epoch'], int) and 0 <= ckpt['epoch'] < 100, f'Invalid epoch in {run_dir / "best_ema_weights.pth"}'
        ep_val = int(ckpt['epoch'])
        sd = ckpt['model']
        model.load_state_dict(sd, strict=True)
        model = model.to(device)
        g_100ep = measure_grad_norms_exact(model, criterion, cached_batches, epoch_step, device, epoch_idx=ep_val, rng_snapshot=rng_snapshot)
        print(
            f"[Seed {seed} | best_100ep ep={ep_val}] loss={g_100ep['total_loss']['mean']:.3f} | "
            f"query_rms={g_100ep['rcma_params']['rcma.query.weight']['grad_rms']['mean']:.3e} ± {g_100ep['rcma_params']['rcma.query.weight']['grad_rms']['sd']:.2e} | "
            f"key_rms={g_100ep['rcma_params']['rcma.key.weight']['grad_rms']['mean']:.3e} | "
            f"q/dec(pm)={g_100ep['ratios_vs_decoder_param_mean_rms']['rcma_query_over_decoder']:.3e} "
            f"q/dec(gl)={g_100ep['ratios_vs_decoder_global_rms']['rcma_query_over_decoder']:.3e}",
            flush=True,
        )

        results['seeds'][f'seed{seed}'] = {
            'best_ema_epoch_zero_based': ep_val,
            'epoch_step': epoch_step,
            'coco_init_sha256_verified_against_training_run': True,
            'transferred_nonclass_source_tensors': init_info.get('transferred_nonclass_source_tensors'),
            'coco_init': g_coco_init,
            'best_100ep': g_100ep,
        }
        del model, fresh, cached_batches
        torch.cuda.empty_cache()

    results['elapsed_seconds'] = round(time.time() - t0, 2)
    out_json = probe_work / 'grad_audit_v2_summary.json'
    write_json(out_json, results)
    atomic_copy(out_json, out_dir, 'grad_audit_v2_summary.json')
    print(f'\nGRAD V2 DONE in {results["elapsed_seconds"]}s!', flush=True)


if __name__ == '__main__':
    main()
