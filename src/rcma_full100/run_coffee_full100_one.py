"""Single-job worker for 100-epoch 4-arm paired RCMA training, horizon checkpointing, and 4-layer attribution."""
from pathlib import Path
import argparse
import copy
import datetime
import importlib.metadata
import json
import math
import os
import platform
import random
import shutil
import sys
import time

os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

ASSET_DIR = Path(__file__).resolve().parent
DEFAULT_WORK_ROOT = ASSET_DIR.parent
sys.path.insert(0, str(ASSET_DIR))

from coffee_full100_common import (
    JOBS,
    RECIPE,
    acquire_process_lock,
    assert_finite_model_state,
    coco_score,
    dump_predictions,
    materialize_inputs,
    parse_job,
    prepare_data,
    read,
    run_folder,
    run_lock_path,
    seal_run,
    sha,
    write,
)
from coffee_full100_attribution import (
    inspect_rcma_parameters,
    match_predictions_to_gt,
    run_checkpoint_attribution,
    summarize_box_matches,
)


class Tee:
    def __init__(self, a, b):
        self.a, self.b = a, b

    def write(self, s):
        self.a.write(s)
        self.b.write(s)
        return len(s)

    def flush(self):
        self.a.flush()
        self.b.flush()

    def isatty(self):
        return False


class BudgetReached(Exception):
    pass


def capture_rng(torch, np):
    n = np.random.get_state()
    return {
        'python': random.getstate(),
        'numpy': {
            'type': n[0],
            'keys': n[1].tolist(),
            'position': int(n[2]),
            'has_gauss': int(n[3]),
            'cached_gauss': float(n[4]),
        },
        'torch_cpu': torch.get_rng_state(),
        'torch_cuda': torch.cuda.get_rng_state_all()
        if torch.cuda.is_available()
        else [],
    }


def restore_rng(state, torch, np):
    random.setstate(state['python'])
    n = state['numpy']
    np.random.set_state(
        (
            n['type'],
            np.array(n['keys'], dtype=np.uint32),
            n['position'],
            n['has_gauss'],
            n['cached_gauss'],
        )
    )
    torch.set_rng_state(state['torch_cpu'])
    if state['torch_cuda']:
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA RNG state cannot resume on CPU')
        torch.cuda.set_rng_state_all(state['torch_cuda'])


def install_metadata(
    DetSolver,
    experiment,
    torch,
    np,
    pending_rng=None,
    budget=100,
    prefix_limit=20,
    pending_feature_audit=None,
    pending_extra=None,
):
    from engine.solver._solver import ModelSaverFunc
    from engine.misc import dist_utils

    original_reset = DetSolver._reset_epoch_state
    original_state = DetSolver.state_dict
    original_save_best = DetSolver.save_best_model

    def reset(self, epoch):
        if epoch >= budget:
            raise BudgetReached('Full training budget reached')
        self._coffee_actual_epoch = int(epoch)
        if self._coffee_pending_feature_audit is not None:
            self.model.feature_audit = dict(self._coffee_pending_feature_audit)
            if self.ema is not None:
                self.ema.module.feature_audit.update(self._coffee_pending_feature_audit)
            self._coffee_pending_feature_audit = None
        if not hasattr(self, '_coffee_probe_before'):
            model = self.model.module if hasattr(self.model, 'module') else self.model
            from coffee_full100_checks import regression_parameter

            self._coffee_probe_before = (
                next(p for p in model.parameters() if p.requires_grad)
                .detach()
                .cpu()
                .clone()
            )
            self._coffee_regression_before = (
                regression_parameter(model).detach().cpu().clone()
            )
        if self._coffee_pending_rng is not None:
            restore_rng(self._coffee_pending_rng, torch, np)
            self._coffee_pending_rng = None
        return original_reset(self, epoch)

    def state_dict(self):
        state = original_state(self)
        actual = getattr(self, '_coffee_actual_epoch', None)
        if actual is not None:
            state['last_epoch'] = actual
        state['coffee_experiment'] = dict(experiment, actual_epoch_zero_based=actual)
        state['coffee_rng'] = capture_rng(torch, np)
        state['coffee_feature_audit'] = dict(self.model.feature_audit)
        if self.ema is not None:
            for key in ['evaluation_batches', 'evaluation_rcma_calls']:
                state['coffee_feature_audit'][key] = self.ema.module.feature_audit[key]
        state['coffee_experiment_extra'] = {
            'best_post20_ap': getattr(self, '_coffee_best_post20_ap', -1.0),
            'best_post20_epoch': getattr(self, '_coffee_best_post20_epoch', -1),
        }
        return state

    def save_best_model(self, test_stats, best_stat, epoch):
        updated_best = original_save_best(self, test_stats, best_stat, epoch)
        # Snapshot prefix20 best checkpoint right after epoch (prefix_limit - 1) finishes
        if self.output_dir and dist_utils.is_main_process():
            out_dir = Path(self.output_dir)
            if epoch == prefix_limit - 1:
                stg1 = out_dir / 'best_stg1.pth'
                prefix_dst = out_dir / 'best_prefix20.pth'
                if stg1.is_file():
                    shutil.copyfile(stg1, prefix_dst)
            # Track best checkpoint specifically in epochs [prefix_limit .. budget-1]
            if epoch >= prefix_limit and test_stats and 'coco_eval_bbox' in test_stats:
                cur_ap = float(test_stats['coco_eval_bbox'][0])
                best_post20 = getattr(self, '_coffee_best_post20_ap', -1.0)
                if cur_ap > best_post20:
                    self._coffee_best_post20_ap = cur_ap
                    self._coffee_best_post20_epoch = int(epoch)
                    with ModelSaverFunc(self):
                        dist_utils.save_on_master(
                            self.state_dict(), out_dir / 'best_post20.pth'
                        )
            # Log per-epoch RCMA internal parameter diagnostics without touching RNG
            raw_m = self.model.module if hasattr(self.model, 'module') else self.model
            ema_m = self.ema.module if self.ema is not None else raw_m
            bbox_stats = test_stats.get('coco_eval_bbox', []) if test_stats else []
            history_row = {
                'epoch': int(epoch),
                'val_AP50_95': float(bbox_stats[0]) if len(bbox_stats) > 0 else None,
                'val_AP50': float(bbox_stats[1]) if len(bbox_stats) > 1 else None,
                'val_AP75': float(bbox_stats[2]) if len(bbox_stats) > 2 else None,
                'val_AP_small': float(bbox_stats[3]) if len(bbox_stats) > 3 else None,
                'raw_rcma': inspect_rcma_parameters(getattr(raw_m, 'rcma', None)),
                'ema_rcma': inspect_rcma_parameters(getattr(ema_m, 'rcma', None)),
            }
            with (out_dir / 'rcma_epoch_history.jsonl').open('a', encoding='utf-8') as f:
                f.write(json.dumps(history_row) + '\n')
        return updated_best

    DetSolver._reset_epoch_state = reset
    DetSolver.state_dict = state_dict
    DetSolver.save_best_model = save_best_model
    DetSolver._coffee_pending_rng = pending_rng
    DetSolver._coffee_pending_feature_audit = pending_feature_audit
    extra = pending_extra or {}
    DetSolver._coffee_best_post20_ap = float(extra.get('best_post20_ap', -1.0))
    DetSolver._coffee_best_post20_epoch = int(extra.get('best_post20_epoch', -1))


def evaluate_checkpoint_file(
    ckpt_path: Path,
    review_cfg_path: Path,
    gt_val: dict,
    device: str,
    pred_out_path: Path | None = None,
):
    import torch
    from engine.core import YAMLConfig
    from coffee_full100_model import evaluate

    fresh = YAMLConfig(str(review_cfg_path))
    eval_model = fresh.model.to(device)
    state = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    ema_state = state['ema']['module'] if 'ema' in state else state['model']
    eval_model.load_state_dict(ema_state, strict=True)
    assert_finite_model_state(ema_state, torch)
    epoch = (
        state['coffee_experiment']['actual_epoch_zero_based']
        if 'coffee_experiment' in state
        else state.get('epoch', -1)
    )
    del state

    criterion = fresh.criterion.to(device)
    criterion.set_model(eval_model)
    criterion.set_epoch(0)
    post = fresh.postprocessor.to(device)
    loader = fresh.val_dataloader
    evaluator = fresh.evaluator
    predictions = []
    original = evaluator.update

    def capture(batch_predictions):
        for image_id, pred in batch_predictions.items():
            for box, c, score in zip(
                pred['boxes'].cpu().tolist(),
                pred['labels'].cpu().tolist(),
                pred['scores'].cpu().tolist(),
            ):
                predictions.append(
                    {
                        'image_id': int(image_id),
                        'category_id': int(c),
                        'bbox': [box[0], box[1], box[2] - box[0], box[3] - box[1]],
                        'score': float(score),
                    }
                )
        return original(batch_predictions)

    evaluator.update = capture
    stats, _ = evaluate(eval_model, criterion, post, loader, evaluator, device)
    eval_model.cpu()
    assert predictions, 'Validation produced no predictions'
    predictions.sort(
        key=lambda r: (
            r['image_id'],
            r['category_id'],
            -r['score'],
            r['bbox'][0],
            r['bbox'][1],
            r['bbox'][2],
            r['bbox'][3],
        )
    )
    if pred_out_path is not None:
        dump_predictions(pred_out_path, predictions)
    common = coco_score(gt_val, predictions)
    assert (
        abs(float(stats['coco_eval_bbox'][0]) - common['AP50_95']) < 1e-6
        and abs(float(stats['coco_eval_bbox'][1]) - common['AP50']) < 1e-6
    )
    gt_matches, dup_fp, unm_fp = match_predictions_to_gt(gt_val, predictions, score_thr=0.25)
    box_summary = summarize_box_matches(gt_matches, dup_fp, unm_fp)
    return {
        'eval_model': eval_model,
        'postprocessor': post,
        'val_loader': loader,
        'epoch_zero_based': int(epoch),
        'all12_COCO_metrics': [float(v) for v in stats['coco_eval_bbox']],
        'common_COCO': common,
        'box_alignment_summary': box_summary,
        'predictions': predictions,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['check', 'train', 'resume', 'review'], default='check')
    p.add_argument('--work-root', type=Path, default=DEFAULT_WORK_ROOT)
    p.add_argument('--job', choices=JOBS, required=True)
    p.add_argument('--debug-cpu', action='store_true')
    args = p.parse_args()

    seed, arm = parse_job(args.job)
    work_root = args.work_root.resolve()
    assets = work_root / 'coffee_deim_assets'
    project = assets / 'runtime/DEIM'

    sys.path.insert(0, str(project.parent))
    sys.path.insert(0, str(project))
    for relative, expected_digest in read(assets / 'source_lock.json').items():
        assert sha(project.parent / relative) == expected_digest, (
            'DEIM source differs: ' + relative
        )

    lock, records, gts, _ = prepare_data(work_root)
    gts, fixed_query, cohort_path, bank_path = materialize_inputs(
        gts, arm, work_root, ASSET_DIR
    )
    weight = assets / 'official_deim_hgnetv2_m_coco.pth'
    assert sha(weight) == read(assets / 'weight_provenance.json')['sha256']
    print(
        f'INPUT CHECK PASS: job={args.job} seed={seed} arm={arm} bank={bank_path.name}',
        flush=True,
    )
    if args.mode == 'check':
        return

    run = run_folder(work_root, args.job, args.debug_cpu)
    _run_guard = acquire_process_lock(
        run_lock_path(work_root, run), 'This full100 group already has an active process.'
    )

    if args.mode == 'train':
        run.mkdir(parents=True, exist_ok=False)
    else:
        assert run.is_dir()
        if args.mode == 'resume' and (run / 'COMPLETE.json').exists():
            raise RuntimeError('Already complete; use review')

    console = (
        run
        / (
            'console_'
            + args.mode
            + '_'
            + datetime.datetime.now().strftime('%H%M%S_%f')
            + '.log'
        )
    ).open('w', encoding='utf-8')
    oldout, olderr = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = Tee(oldout, console), Tee(olderr, console)
    os.environ.setdefault('YOLO_CONFIG_DIR', str(run / 'cache/ultralytics'))
    os.environ.setdefault('MPLCONFIGDIR', str(run / 'cache/matplotlib'))

    try:
        import torch
        import numpy as np
        import yaml

        torch.set_num_threads(2)
        device = 'cpu' if args.debug_cpu else 'cuda'
        if device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable')

        if args.debug_cpu:
            chosen = []
            for c in range(3):
                i = next(
                    a['image_id']
                    for a in gts['train']['annotations']
                    if a['category_id'] == c
                )
                if i not in chosen:
                    chosen.append(i)
            for im in gts['train']['images']:
                if len(chosen) >= 8:
                    break
                if im['id'] not in chosen:
                    chosen.append(im['id'])
            ids = {
                'train': set(chosen),
                'val': {im['id'] for im in gts['val']['images'][:2]},
            }
            for split in ['train', 'val']:
                gts[split]['images'] = [
                    im for im in gts[split]['images'] if im['id'] in ids[split]
                ]
                gts[split]['annotations'] = [
                    a for a in gts[split]['annotations'] if a['image_id'] in ids[split]
                ]
                if args.mode == 'train':
                    write(run / f'DEBUG_{split}.json', gts[split])

        epochs = 4 if args.debug_cpu else 100
        run_limit = 4 if args.debug_cpu else 100
        prefix_limit = 2 if args.debug_cpu else 20
        batch = 2 if args.debug_cpu else 16

        experiment = {
            'dataset_manifest_sha256': lock['files']['provenance/split_manifest.json'],
            'arm': arm,
            'model_size': 'M',
            'recipe_version': RECIPE,
            'phase': 'full100',
            'run_limit': run_limit,
            'prefix_limit': prefix_limit,
            'full_COCO_pretrain_sha256': read(assets / 'weight_provenance.json')['sha256'],
            'classes': 3,
            'seed': seed,
            'RCMA_initialization_seed': 4201 + seed - 42,
            'epochs': epochs,
            'batch': batch,
            'debug_cpu': args.debug_cpu,
            'initialization': 'Official full COCO shared detector initialization; matched class heads',
            'RCMA_enabled': arm != 'rgb',
            'source_lock_sha256': sha(assets / 'source_lock.json'),
            'base_config_sha256': sha(assets / 'base_config.json'),
            'caption_cohort_sha256': sha(cohort_path),
            'text_bank_sha256': sha(bank_path),
            'cohort': '1592 training + 367 validation images, full fixed grouped split',
            'text_inference': 'Explicit cached whole-image RGB-only caption vector at train and validation',
            'test_evaluated': False,
        }

        if args.mode == 'train':
            cfgdict = copy.deepcopy(read(assets / 'base_config.json'))
            cfgdict.update(
                num_classes=3,
                remap_mscoco_category=False,
                seed=seed,
                device=device,
                epoches=epochs,
                use_amp=False,
                use_ema=True,
                use_swanlab=False,
                use_amp_fallback_fp32=False,
                resume=None,
                tuning=None,
                output_dir=str(run.resolve()),
                output_dir_reserved=True,
                flat_epoch=49,
                no_aug_epoch=10,
                warmup_iter=3 * math.ceil(1592 / batch),
                lr_gamma=0.1,
                checkpoint_freq=100,
                yolo_metrice=False,
                print_freq=10,
                plot_train_batch_freq=25,
            )
            cfgdict['HGNetv2'].update(pretrained=False)
            cfgdict['baseline_log_monitor'] = {'enabled': False}
            if args.debug_cpu:
                cfgdict.update(warmup_iter=0, flat_epoch=1, no_aug_epoch=1, lr_gamma=1.0)
                cfgdict['train_dataloader']['collate_fn'].update(
                    stop_epoch=3, mixup_epochs=[4, 49]
                )
                cfgdict['eval_spatial_size'] = [128, 128]
                cfgdict['val_dataloader']['dataset']['transforms']['ops'][0]['size'] = [
                    128,
                    128,
                ]
                cfgdict['optimizer']['lr'] = 0.00001
                for group in cfgdict['optimizer']['params']:
                    if 'lr' in group:
                        group['lr'] = 0.000001
                cfgdict['train_dataloader']['dataset']['transforms'] = {
                    'type': 'Compose',
                    'ops': [
                        {'type': 'Resize', 'size': [128, 128]},
                        {'type': 'SanitizeBoundingBoxes', 'min_size': 1},
                        {'type': 'ConvertPILImage', 'dtype': 'float32', 'scale': True},
                        {'type': 'ConvertBoxes', 'fmt': 'cxcywh', 'normalize': True},
                    ],
                }
                cfgdict['train_dataloader']['collate_fn']['mixup_prob'] = 0.0
                cfgdict['train_dataloader']['collate_fn']['copyblend_prob'] = 0.0
            import coffee_full100_model
            from coffee_full100_model import configure_rcma_model

            cfgdict = configure_rcma_model(
                cfgdict, arm, fixed_query, 128 if args.debug_cpu else 640, seed=seed
            )
            write(run / 'experiment.json', experiment)
        else:
            assert read(run / 'experiment.json') == experiment, (
                'Run recipe/data/source differs'
            )
            assert sha(run / 'config.yml') == read(run / 'config_lock.json')['sha256'], (
                'Original run config changed'
            )
            cfgdict = yaml.safe_load((run / 'config.yml').read_text(encoding='utf-8'))
            assert cfgdict['epoches'] == epochs and cfgdict['num_classes'] == 3
            cfgdict['device'] = device
            cfgdict['output_dir'] = str(run.resolve())
            cfgdict['HGNetv2']['pretrained'] = False

        for split in ['train', 'val']:
            dl = cfgdict[split + '_dataloader']
            dl.update(
                total_batch_size=batch,
                num_workers=0,
                drop_last=False,
                pin_memory=not args.debug_cpu,
            )
            dl['dataset']['img_folder'] = str(work_root / 'images' / split)
            if not args.debug_cpu and args.mode == 'train':
                write(run / f'RCMA_{split}.json', gts[split])
            dl['dataset']['ann_file'] = str(
                run / f'DEBUG_{split}.json'
                if args.debug_cpu
                else run / f'RCMA_{split}.json'
            )
            dl['collate_fn']['base_size'] = 128 if args.debug_cpu else 640
            dl['collate_fn']['base_size_repeat'] = None

        pending_rng = None
        pending_feature_audit = None
        pending_extra = None
        resumed_from = None
        if args.mode == 'resume':
            resumed_from = run / 'last.pth'
            checkpoint = torch.load(resumed_from, map_location='cpu', weights_only=True)
            tag = dict(checkpoint['coffee_experiment'])
            actual = tag.pop('actual_epoch_zero_based')
            assert tag == experiment and actual == checkpoint['last_epoch'] and 0 <= actual < epochs
            if actual >= run_limit - 1:
                raise RuntimeError('Full budget reached; use --mode review')
            pending_rng = checkpoint['coffee_rng']
            pending_feature_audit = checkpoint['coffee_feature_audit']
            pending_extra = checkpoint.get('coffee_experiment_extra', {})
            cfgdict['resume'] = str(resumed_from.resolve())
            del checkpoint
        else:
            cfgdict['resume'] = None

        cfgpath = run / ('config.yml' if args.mode == 'train' else 'config_' + args.mode + '.yml')
        cfgpath.write_text(yaml.safe_dump(cfgdict, sort_keys=False), encoding='utf-8')
        if args.mode == 'train':
            write(run / 'config_lock.json', {'sha256': sha(cfgpath)})
        write(
            run / ('environment_' + args.mode + '.json'),
            {
                'python': platform.python_version(),
                'torch': str(torch.__version__),
                'torchvision': importlib.metadata.version('torchvision'),
                'device': device,
                'GPU': torch.cuda.get_device_name() if device == 'cuda' else None,
                'argv': sys.argv,
                'test_evaluated': False,
            },
        )

        import coffee_full100_model
        from coffee_full100_checks import (
            audit_training,
            initialize_full_coco,
            preflight,
            regression_parameter,
            state_digest,
        )
        from engine.core import YAMLConfig
        from engine.misc import dist_utils
        from engine.solver.det_solver import DetSolver
        from coffee_full100_model import evaluate
        import engine.solver.det_solver as solver_module

        solver_module.evaluate = evaluate
        dist_utils.setup_seed(seed)
        install_metadata(
            DetSolver,
            experiment,
            torch,
            np,
            pending_rng=pending_rng,
            budget=run_limit,
            prefix_limit=prefix_limit,
            pending_feature_audit=pending_feature_audit,
            pending_extra=pending_extra,
        )
        cfg = YAMLConfig(str(cfgpath))
        model = cfg.model
        assert model.decoder.num_classes == 3
        if args.mode == 'train':
            initialization = initialize_full_coco(
                model, weight, work_root, args.debug_cpu, seed=seed
            )
            write(run / 'initialization.json', initialization)
            write(
                run / 'preflight.json',
                preflight(model, cfg.criterion, device, 128 if args.debug_cpu else 640),
            )
        write(run / 'COCO_val.json', gts['val'])
        shutil_source = work_root / 'provenance/split_manifest.json'
        (run / 'split_manifest.json').write_bytes(shutil_source.read_bytes())

        parameter_probe = next(p for p in model.parameters() if p.requires_grad)
        regression_probe = regression_parameter(model)
        if not args.debug_cpu:
            torch.cuda.reset_peak_memory_stats()
        solver = DetSolver(cfg)
        start = time.monotonic()

        if args.mode != 'review':
            write(
                run / 'STATUS.json',
                {
                    'state': 'running',
                    'mode': args.mode,
                    'target_epochs': run_limit,
                    'schedule_epochs': epochs,
                },
            )
            try:
                solver.fit(
                    json.dumps(cfg.__dict__, ensure_ascii=False, indent=2, default=str)
                )
            except BudgetReached:
                print('FULL 100-EPOCH BUDGET REACHED.', flush=True)

            delta = float(
                (parameter_probe.detach().cpu() - solver._coffee_probe_before)
                .abs()
                .max()
            )
            assert delta > 0, 'No effective model parameter update'
            write(
                run / 'optimizer_update_check.json',
                {'parameter_max_abs_delta': delta, 'pass': True},
            )
            regression_delta = float(
                (regression_probe.detach().cpu() - solver._coffee_regression_before)
                .abs()
                .max()
            )
            assert regression_delta > 0
            write(
                run / 'regression_update_check.json',
                {'pass': True, 'regression_max_abs_delta': regression_delta},
            )
        else:
            last = torch.load(run / 'last.pth', map_location='cpu', weights_only=True)
            assert last['coffee_experiment'] == dict(
                experiment, actual_epoch_zero_based=run_limit - 1
            )
            if not (run / 'regression_update_check.json').exists():
                regression_key = next(
                    key for key, value in model.named_parameters() if value is regression_probe
                )
                original_regression = torch.load(
                    weight, map_location='cpu', weights_only=True
                )['model'][regression_key]
                regression_delta = float(
                    (last['model'][regression_key] - original_regression).abs().max()
                )
                assert regression_delta > 0
                write(
                    run / 'regression_update_check.json',
                    {
                        'pass': True,
                        'regression_max_abs_delta': regression_delta,
                        'recovered_from_last_checkpoint': True,
                    },
                )
            if not (run / 'optimizer_update_check.json').exists():
                first_key = next(
                    key for key, value in model.named_parameters() if value is parameter_probe
                )
                original = torch.load(weight, map_location='cpu', weights_only=True)[
                    'model'
                ][first_key]
                delta = float((last['model'][first_key] - original).abs().max())
                assert delta > 0
                write(
                    run / 'optimizer_update_check.json',
                    {
                        'pass': True,
                        'parameter_max_abs_delta': delta,
                        'recovered_from_last_checkpoint': True,
                    },
                )
            model.feature_audit = dict(last['coffee_feature_audit'])
            del last

        entries = [
            json.loads(line)
            for line in (run / 'log.txt').read_text(encoding='utf-8').splitlines()
            if line.strip()
        ]
        assert [r['epoch'] for r in entries] == list(range(run_limit)), (
            'Incomplete or duplicate epoch log'
        )
        assert all(
            math.isfinite(v)
            for r in entries
            for k, v in r.items()
            if k.startswith('train_') and isinstance(v, (int, float))
        )
        if args.mode != 'review' and solver.ema is not None:
            for key in ['evaluation_batches', 'evaluation_rcma_calls']:
                model.feature_audit[key] = solver.ema.module.feature_audit[key]
        write(
            run / 'rcma_training_audit.json',
            audit_training(entries, arm, model.feature_audit),
        )
        write(run / 'feature_audit.json', model.feature_audit)

        best_epoch = max(entries, key=lambda r: r['test_coco_eval_bbox'][0])['epoch']
        best_pre20_entry = max(
            entries[:prefix_limit], key=lambda r: r['test_coco_eval_bbox'][0]
        )
        best_post20_entry = max(
            entries[prefix_limit:], key=lambda r: r['test_coco_eval_bbox'][0]
        )

        candidates = []
        for name in ['best_stg1.pth', 'best_stg2.pth', 'last.pth']:
            f = run / name
            if f.exists():
                state = torch.load(f, map_location='cpu', weights_only=True)
                tag = state['coffee_experiment']
                assert all(tag[k] == v for k, v in experiment.items())
                if name != 'last.pth':
                    candidates.append(
                        (float(state.get('best_stat', {}).get('coco_eval_bbox', -1.0)), f)
                    )
                del state
        chosen = max(candidates, key=lambda x: x[0])[1] if candidates else run / 'last.pth'

        cfgdict['resume'] = None
        cfgdict['HGNetv2']['pretrained'] = False
        reviewcfg = run / 'review_config.yml'
        reviewcfg.write_text(yaml.safe_dump(cfgdict, sort_keys=False), encoding='utf-8')

        # Save best_ema_weights.pth and check RCMA parameter updates
        state = torch.load(chosen, map_location='cpu', weights_only=True)
        initialization = read(run / 'initialization.json')
        new_keys = initialization['new_RCMA_parameter_keys']
        new_branch_digest = state_digest(
            {key: state['ema']['module'][key] for key in new_keys}
        )
        if arm != 'rgb':
            assert (
                new_keys
                and new_branch_digest != initialization['new_RCMA_initial_sha256']
            ), 'The added RCMA parameters did not update'
        write(
            run / 'RCMA_update_check.json',
            {
                'pass': True,
                'enabled': arm != 'rgb',
                'initial_sha256': initialization['new_RCMA_initial_sha256'],
                'selected_EMA_sha256': new_branch_digest,
            },
        )
        assert_finite_model_state(state['ema']['module'], torch)
        selected_epoch = state['coffee_experiment']['actual_epoch_zero_based']
        torch.save(
            {
                'model': state['ema']['module'],
                'num_classes': 3,
                'epoch': selected_epoch,
                'dataset_manifest_sha256': experiment['dataset_manifest_sha256'],
                'class_names': lock['classes'],
                'arm': arm,
                'seed': seed,
                'recipe_version': experiment['recipe_version'],
                'text_bank_sha256': experiment['text_bank_sha256'],
            },
            run / 'best_ema_weights.pth',
        )
        del state

        # Evaluate overall 100-epoch best checkpoint
        best_eval = evaluate_checkpoint_file(
            chosen,
            reviewcfg,
            gts['val'],
            device,
            pred_out_path=run / 'validation_predictions.jsonl.gz',
        )
        common = best_eval['common_COCO']
        write(run / 'common_COCO_metrics.json', common)

        # Evaluate additional checkpoint horizons (prefix20, post20, final_epoch99)
        horizons = {
            'best_full100': {
                'checkpoint_file': chosen.name,
                'epoch_zero_based': best_eval['epoch_zero_based'],
                'common_COCO': common,
                'box_alignment_summary': best_eval['box_alignment_summary'],
            }
        }
        if (run / 'best_prefix20.pth').is_file():
            p20_eval = evaluate_checkpoint_file(
                run / 'best_prefix20.pth',
                reviewcfg,
                gts['val'],
                device,
                pred_out_path=run / 'validation_predictions_prefix20.jsonl.gz',
            )
            horizons['best_prefix20'] = {
                'checkpoint_file': 'best_prefix20.pth',
                'epoch_zero_based': p20_eval['epoch_zero_based'],
                'common_COCO': p20_eval['common_COCO'],
                'box_alignment_summary': p20_eval['box_alignment_summary'],
            }
        if (run / 'best_post20.pth').is_file():
            post20_eval = evaluate_checkpoint_file(
                run / 'best_post20.pth',
                reviewcfg,
                gts['val'],
                device,
                pred_out_path=run / 'validation_predictions_post20.jsonl.gz',
            )
            horizons['best_post20'] = {
                'checkpoint_file': 'best_post20.pth',
                'epoch_zero_based': post20_eval['epoch_zero_based'],
                'common_COCO': post20_eval['common_COCO'],
                'box_alignment_summary': post20_eval['box_alignment_summary'],
            }
        else:
            post20_eval = None

        last_eval = evaluate_checkpoint_file(
            run / 'last.pth',
            reviewcfg,
            gts['val'],
            device,
            pred_out_path=run / 'validation_predictions_last100.jsonl.gz',
        )
        horizons['final_epoch100'] = {
            'checkpoint_file': 'last.pth',
            'epoch_zero_based': last_eval['epoch_zero_based'],
            'common_COCO': last_eval['common_COCO'],
            'box_alignment_summary': last_eval['box_alignment_summary'],
        }

        # Run 4-layer attribution on best_full100 and (if distinct) best_post20 / final_epoch100
        intervention_path = ASSET_DIR / 'val367_intervention_vectors.pt'
        attribution_results = {}
        if arm != 'rgb' and intervention_path.is_file():
            print(f'Running 4-layer attribution on best_full100 ({args.job})...', flush=True)
            attribution_results['best_full100'] = run_checkpoint_attribution(
                best_eval['eval_model'],
                best_eval['postprocessor'],
                best_eval['val_loader'],
                gts['val'],
                intervention_path,
                device,
                seed=seed,
                arm=arm,
                checkpoint_tag=f'best_full100_ep{best_eval["epoch_zero_based"]}',
                debug_cpu=args.debug_cpu,
            )
            if (
                post20_eval is not None
                and post20_eval['epoch_zero_based'] != best_eval['epoch_zero_based']
            ):
                print(f'Running 4-layer attribution on best_post20 ({args.job})...', flush=True)
                attribution_results['best_post20'] = run_checkpoint_attribution(
                    post20_eval['eval_model'],
                    post20_eval['postprocessor'],
                    post20_eval['val_loader'],
                    gts['val'],
                    intervention_path,
                    device,
                    seed=seed,
                    arm=arm,
                    checkpoint_tag=f'best_post20_ep{post20_eval["epoch_zero_based"]}',
                    debug_cpu=args.debug_cpu,
                )
            if last_eval['epoch_zero_based'] not in {
                best_eval['epoch_zero_based'],
                post20_eval['epoch_zero_based'] if post20_eval else -1,
            }:
                print(f'Running 4-layer attribution on final_epoch100 ({args.job})...', flush=True)
                attribution_results['final_epoch100'] = run_checkpoint_attribution(
                    last_eval['eval_model'],
                    last_eval['postprocessor'],
                    last_eval['val_loader'],
                    gts['val'],
                    intervention_path,
                    device,
                    seed=seed,
                    arm=arm,
                    checkpoint_tag=f'final_epoch100_ep{last_eval["epoch_zero_based"]}',
                    debug_cpu=args.debug_cpu,
                )
        write(run / 'four_layer_attribution.json', attribution_results)
        write(run / 'checkpoint_horizons_summary.json', horizons)

        summary = {
            'state': 'complete',
            'arm': arm,
            'seed': seed,
            'scope': '100-epoch 4-arm paired RCMA training and 4-layer attribution',
            'completed_epoch_logs': len(entries),
            'target_epochs': run_limit,
            'schedule_epochs': epochs,
            'prefix_limit': prefix_limit,
            'best_log_epoch_zero_based': int(best_epoch),
            'best_prefix20_log_epoch_zero_based': int(best_pre20_entry['epoch']),
            'best_prefix20_log_AP50_95': float(best_pre20_entry['test_coco_eval_bbox'][0]),
            'best_post20_log_epoch_zero_based': int(best_post20_entry['epoch']),
            'best_post20_log_AP50_95': float(best_post20_entry['test_coco_eval_bbox'][0]),
            'checkpoint_selected': chosen.name,
            'checkpoint_epoch_zero_based': int(selected_epoch),
            'strict_fresh_EMA_reload_passed': True,
            'phase': 'full100',
            'COCO_AP50_95': common['AP50_95'],
            'COCO_AP50': common['AP50'],
            'COCO_AP75': common['AP75'],
            'COCO_AP_small': common['AP_small'],
            'all12_COCO_metrics': best_eval['all12_COCO_metrics'],
            'per_class': common['per_class'],
            'train_images': len(gts['train']['images']),
            'val_images': len(gts['val']['images']),
            'candidates': len(best_eval['predictions']),
            'test_evaluated': False,
            'full_COCO_pretrain_sha256': experiment['full_COCO_pretrain_sha256'],
            'dataset_manifest_sha256': experiment['dataset_manifest_sha256'],
            'text_bank_sha256': experiment['text_bank_sha256'],
            'seconds_this_invocation': time.monotonic() - start,
            'peak_GPU_allocated_GB': float(torch.cuda.max_memory_allocated() / 1024**3)
            if not args.debug_cpu
            else 0.0,
            'peak_GPU_reserved_GB': float(torch.cuda.max_memory_reserved() / 1024**3)
            if not args.debug_cpu
            else 0.0,
            'resumed': args.mode == 'resume',
            'result_selection': 'Best stage checkpoint by validation AP; prefix20, post20, and final_epoch100 also evaluated',
            'common_COCO': common,
            'horizons': {
                k: {
                    'checkpoint_file': v['checkpoint_file'],
                    'epoch_zero_based': v['epoch_zero_based'],
                    'AP50_95': v['common_COCO']['AP50_95'],
                    'AP50': v['common_COCO']['AP50'],
                    'AP75': v['common_COCO']['AP75'],
                    'AP_small': v['common_COCO']['AP_small'],
                    'per_class': v['common_COCO']['per_class'],
                    'box_alignment_overall': v['box_alignment_summary']['overall'],
                    'box_alignment_by_class': v['box_alignment_summary']['by_class'],
                }
                for k, v in horizons.items()
            },
            'four_layer_attribution': attribution_results,
            'feature_audit': model.feature_audit,
        }
        write(run / 'summary.json', summary)
        write(
            run / 'COMPLETE.json',
            {'state': 'complete', 'job': args.job, 'seed': seed, 'arm': arm, 'epoch': selected_epoch},
        )
        seal_run(run)
        write(
            run / 'STATUS.json',
            {'state': 'complete', 'job': args.job, 'seed': seed, 'arm': arm, 'epoch': selected_epoch},
        )
        print(
            f'RUN COMPLETE: {args.job} best_ep={selected_epoch} AP50_95={100*common["AP50_95"]:.3f}% '
            f'prefix20_best={100*summary["best_prefix20_log_AP50_95"]:.3f}% (ep {summary["best_prefix20_log_epoch_zero_based"]}) '
            f'post20_best={100*summary["best_post20_log_AP50_95"]:.3f}% (ep {summary["best_post20_log_epoch_zero_based"]})',
            flush=True,
        )
    finally:
        sys.stdout, sys.stderr = oldout, olderr
        console.close()


if __name__ == '__main__':
    main()
