"""Orchestrator for 100-epoch 4-arm paired RCMA training across seeds 42/43/44 with incremental Syncthing sync."""
from pathlib import Path
import argparse
import datetime
import json
import os
import shutil
import statistics
import subprocess
import sys
import zipfile

ASSET_DIR = Path(__file__).resolve().parent
DEFAULT_WORK_ROOT = ASSET_DIR.parent
sys.path.insert(0, str(ASSET_DIR))

from coffee_full100_common import (
    ALL_ARMS,
    ALL_SEEDS,
    DEFAULT_ARMS,
    DEFAULT_SEEDS,
    RECIPE,
    acquire_process_lock,
    load_predictions,
    parse_job,
    read,
    run_folder,
    run_lock_path,
    validate_run,
    write,
)
from coffee_full100_attribution import (
    compare_gt_matches_pair,
    match_predictions_to_gt,
)


def atomic_copy_to_sync(src: Path, output_dir: Path | None, dst_name: str | None = None):
    if output_dir is None:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    name = dst_name or src.name
    tmp = output_dir / ('.syncthing.' + name + '.tmp')
    shutil.copyfile(src, tmp)
    os.replace(tmp, output_dir / name)
    print('SYNCED TO OUTPUT:', output_dir / name, flush=True)


def determine_action(work_root: Path, run: Path, job: str, debug: bool = False) -> str:
    seed, arm = parse_job(job)
    guard = acquire_process_lock(run_lock_path(work_root, run))
    guard.close()
    if not run.exists():
        return 'train'
    if (run / 'COMPLETE.json').is_file() and (run / 'completion_receipt.json').is_file():
        validate_run(run, job, debug)
        return 'skip'
    if not (run / 'last.pth').is_file():
        backup = run.parent / f'{run.name}.incomplete_{datetime.datetime.now():%Y%m%d_%H%M%S}'
        print(f'Moving incomplete run without last.pth to {backup}', flush=True)
        shutil.move(str(run), str(backup))
        return 'train'
    import torch

    try:
        state = torch.load(run / 'last.pth', map_location='cpu', weights_only=True)
        experiment = read(run / 'experiment.json')
        tag = dict(state['coffee_experiment'])
        epoch = tag.pop('actual_epoch_zero_based')
        assert tag == experiment and tag['arm'] == arm and tag['seed'] == seed
        assert tag['debug_cpu'] == debug and tag['recipe_version'] == RECIPE
        assert epoch == state['last_epoch'] and 0 <= epoch < tag['run_limit']
        assert 'coffee_rng' in state
        entries = [
            json.loads(line)
            for line in (run / 'log.txt').read_text(encoding='utf-8').splitlines()
            if line.strip()
        ]
        # If disk filled up after saving last.pth but before writing the last log line, or vice versa
        if [row['epoch'] for row in entries] != list(range(epoch + 1)):
            if len(entries) > epoch + 1 and [row['epoch'] for row in entries[: epoch + 1]] == list(range(epoch + 1)):
                (run / 'log.txt').write_text(
                    '\n'.join(json.dumps(r) for r in entries[: epoch + 1]) + '\n',
                    encoding='utf-8',
                )
            else:
                raise RuntimeError('log.txt epoch mismatch after crash')
    except Exception as exc:
        backup = run.parent / f'{run.name}.corrupt_{datetime.datetime.now():%Y%m%d_%H%M%S}'
        print(f'Incomplete run {run.name} unusable ({exc}); moving to {backup} and restarting cleanly.', flush=True)
        shutil.move(str(run), str(backup))
        return 'train'
    return 'review' if epoch == tag['run_limit'] - 1 else 'resume'


def verify_seed_pairing(work_root: Path, seed: int, arms: list[str], debug: bool = False):
    initial = {}
    for arm in arms:
        run = run_folder(work_root, f's{seed}_{arm}', debug)
        if (run / 'initialization.json').is_file():
            initial[arm] = read(run / 'initialization.json')
    if len(initial) < 2:
        return True
    for key in [
        'shared_initial_sha256',
        'class_head_initial_sha256',
        'CPU_RNG_sha256',
        'Python_RNG_sha256',
        'NumPy_RNG_sha256',
        'CUDA_RNG_sha256',
    ]:
        vals = {str(v[key]) for v in initial.values()}
        assert len(vals) == 1, f'Seed {seed} mismatch on {key}: {vals}'
    rcma_arms = [a for a in initial if a != 'rgb']
    if len(rcma_arms) >= 2:
        rcma_vals = {initial[a]['new_RCMA_initial_sha256'] for a in rcma_arms}
        assert len(rcma_vals) == 1, f'Seed {seed} RCMA init mismatch: {rcma_vals}'
    return True


def summarize_seed(work_root: Path, seed: int, arms: list[str], debug: bool = False):
    verify_seed_pairing(work_root, seed, arms, debug)
    arm_summaries = {}
    for arm in arms:
        job = f's{seed}_{arm}'
        run = run_folder(work_root, job, debug)
        if (run / 'COMPLETE.json').is_file() and (run / 'completion_receipt.json').is_file():
            arm_summaries[arm] = validate_run(run, job, debug)

    horizon_keys = ['best_full100', 'best_prefix20', 'best_post20', 'final_epoch100']
    paired_diffs = {}
    if 'paired' in arm_summaries:
        for h_key in horizon_keys:
            p_h = arm_summaries['paired'].get('horizons', {}).get(h_key)
            if not p_h:
                continue
            paired_diffs[h_key] = {}
            for ctrl in ['rgb', 'shuffled', 'visual']:
                if ctrl in arm_summaries:
                    c_h = arm_summaries[ctrl].get('horizons', {}).get(h_key)
                    if c_h:
                        paired_diffs[h_key][f'paired_minus_{ctrl}'] = {
                            'd_AP50_95_pp': 100.0 * (p_h['AP50_95'] - c_h['AP50_95']),
                            'd_AP50_pp': 100.0 * (p_h['AP50'] - c_h['AP50']),
                            'd_AP75_pp': 100.0 * (p_h['AP75'] - c_h['AP75']),
                            'd_AP_small_pp': 100.0 * (p_h['AP_small'] - c_h['AP_small']),
                            'per_class_d_AP50_95_pp': {
                                pc['name']: 100.0 * (pc['AP50_95'] - cc['AP50_95'])
                                for pc, cc in zip(p_h['per_class'], c_h['per_class'])
                            },
                            'per_class_d_AP75_pp': {
                                pc['name']: 100.0 * (pc['AP75'] - cc['AP75'])
                                for pc, cc in zip(p_h['per_class'], c_h['per_class'])
                            },
                        }

    # Cross-arm 2,182-GT-box alignment comparisons for this seed
    cross_arm_box_comparisons = {}
    if 'paired' in arm_summaries:
        p_run = run_folder(work_root, f's{seed}_paired', debug)
        gt_val = read(p_run / 'COCO_val.json')
        for h_tag, pred_file in [
            ('best_full100', 'validation_predictions.jsonl.gz'),
            ('best_prefix20', 'validation_predictions_prefix20.jsonl.gz'),
            ('best_post20', 'validation_predictions_post20.jsonl.gz'),
            ('final_epoch100', 'validation_predictions_last100.jsonl.gz'),
        ]:
            if not (p_run / pred_file).is_file():
                continue
            p_preds = load_predictions(p_run / pred_file)
            p_matches, _, _ = match_predictions_to_gt(gt_val, p_preds, score_thr=0.25)
            cross_arm_box_comparisons[h_tag] = {}
            for ctrl in ['rgb', 'shuffled', 'visual']:
                if ctrl not in arm_summaries:
                    continue
                c_run = run_folder(work_root, f's{seed}_{ctrl}', debug)
                if not (c_run / pred_file).is_file():
                    continue
                c_preds = load_predictions(c_run / pred_file)
                c_matches, _, _ = match_predictions_to_gt(gt_val, c_preds, score_thr=0.25)
                cross_arm_box_comparisons[h_tag][f'paired_vs_{ctrl}'] = (
                    compare_gt_matches_pair(c_matches, p_matches)
                )

    result = {
        'state': 'complete' if len(arm_summaries) == len(arms) else 'partial',
        'seed': seed,
        'debug_cpu': debug,
        'completed_arms': list(arm_summaries.keys()),
        'requested_arms': list(arms),
        'paired_initialization_and_RNG_verified': True,
        'test_evaluated': False,
        'arms': arm_summaries,
        'paired_differences_by_horizon': paired_diffs,
        'cross_arm_box_comparisons_by_horizon': cross_arm_box_comparisons,
    }
    out_file = (
        work_root
        / 'coffee_full100_runs'
        / f'{"debug_" if debug else ""}seed{seed}_full100_comparison.json'
    )
    write(out_file, result)
    return result, out_file


def describe_vals(values):
    vals = list(values)
    return {
        'values': vals,
        'n': len(vals),
        'mean': statistics.mean(vals) if vals else None,
        'sample_SD': statistics.stdev(vals) if len(vals) >= 2 else 0.0,
    }


def summarize_all_seeds(work_root: Path, seeds: list[int], arms: list[str], debug: bool = False):
    seed_results = {}
    for seed in seeds:
        res, _ = summarize_seed(work_root, seed, arms, debug)
        seed_results[seed] = res

    horizon_keys = ['best_full100', 'best_prefix20', 'best_post20', 'final_epoch100']
    multi_seed_stats = {}
    for h_key in horizon_keys:
        per_arm = {}
        for arm in arms:
            avail_seeds = [
                s
                for s in seeds
                if arm in seed_results[s]['arms']
                and h_key in seed_results[s]['arms'][arm].get('horizons', {})
            ]
            if not avail_seeds:
                continue
            per_arm[arm] = {
                'seeds': avail_seeds,
                'AP50_95_pct': describe_vals(
                    [
                        100.0 * seed_results[s]['arms'][arm]['horizons'][h_key]['AP50_95']
                        for s in avail_seeds
                    ]
                ),
                'AP50_pct': describe_vals(
                    [
                        100.0 * seed_results[s]['arms'][arm]['horizons'][h_key]['AP50']
                        for s in avail_seeds
                    ]
                ),
                'AP75_pct': describe_vals(
                    [
                        100.0 * seed_results[s]['arms'][arm]['horizons'][h_key]['AP75']
                        for s in avail_seeds
                    ]
                ),
                'AP_small_pct': describe_vals(
                    [
                        100.0 * seed_results[s]['arms'][arm]['horizons'][h_key]['AP_small']
                        for s in avail_seeds
                    ]
                ),
            }
        paired_minus = {}
        for ctrl in ['rgb', 'shuffled', 'visual']:
            diff_key = f'paired_minus_{ctrl}'
            avail_seeds = [
                s
                for s in seeds
                if diff_key
                in seed_results[s].get('paired_differences_by_horizon', {}).get(h_key, {})
            ]
            if not avail_seeds:
                continue
            paired_minus[ctrl] = {
                'seeds': avail_seeds,
                'd_AP50_95_pp': describe_vals(
                    [
                        seed_results[s]['paired_differences_by_horizon'][h_key][diff_key][
                            'd_AP50_95_pp'
                        ]
                        for s in avail_seeds
                    ]
                ),
                'd_AP50_pp': describe_vals(
                    [
                        seed_results[s]['paired_differences_by_horizon'][h_key][diff_key][
                            'd_AP50_pp'
                        ]
                        for s in avail_seeds
                    ]
                ),
                'd_AP75_pp': describe_vals(
                    [
                        seed_results[s]['paired_differences_by_horizon'][h_key][diff_key][
                            'd_AP75_pp'
                        ]
                        for s in avail_seeds
                    ]
                ),
                'd_AP_small_pp': describe_vals(
                    [
                        seed_results[s]['paired_differences_by_horizon'][h_key][diff_key][
                            'd_AP_small_pp'
                        ]
                        for s in avail_seeds
                    ]
                ),
            }
        multi_seed_stats[h_key] = {
            'per_arm': per_arm,
            'paired_minus_controls': paired_minus,
        }

    overall = {
        'state': 'complete'
        if all(seed_results[s]['state'] == 'complete' for s in seeds)
        else 'partial',
        'debug_cpu': debug,
        'seeds': seeds,
        'arms': arms,
        'test_evaluated': False,
        'multi_seed_statistics_by_horizon': multi_seed_stats,
        'per_seed': seed_results,
    }
    out_file = (
        work_root
        / 'coffee_full100_runs'
        / f'{"debug_" if debug else ""}multi_seed_full100_comparison.json'
    )
    write(out_file, overall)
    return overall, out_file


def pack_archive(work_root: Path, seeds: list[int], arms: list[str], tag: str, debug: bool = False):
    ts = datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    dest = work_root / 'coffee_full100_runs' / f'coffee_rcma_full100_{tag}_summary_{ts}_results.zip'
    with zipfile.ZipFile(dest, 'x', zipfile.ZIP_DEFLATED, compresslevel=3) as zf:
        for seed in seeds:
            for arm in arms:
                run = run_folder(work_root, f's{seed}_{arm}', debug)
                if not run.exists():
                    continue
                for path in sorted(run.rglob('*')):
                    if not path.is_file() or 'cache' in path.relative_to(run).parts:
                        continue
                    if path.suffix in ['.pt', '.pth', '.zip', '.lock'] or path.name.startswith(
                        ('events.out.tfevents', 'train_batch_')
                    ):
                        continue
                    zf.write(
                        path,
                        'runs/' + run.name + '/' + path.relative_to(run).as_posix(),
                    )
        runs_root = work_root / 'coffee_full100_runs'
        if runs_root.is_dir():
            for json_file in sorted(runs_root.glob('*.json')):
                zf.write(json_file, json_file.name)
        for path in sorted(ASSET_DIR.glob('*.py')):
            zf.write(path, 'tool/' + path.name)
        zf.writestr(
            'archive_note.json',
            json.dumps(
                {
                    'error': None,
                    'debug_cpu': debug,
                    'test_evaluated': False,
                    'seeds': seeds,
                    'arms': arms,
                    'weights': 'Native checkpoints remain in coffee_full100_runs.',
                },
                indent=2,
            ),
        )
    print('ARCHIVE READY:', dest, flush=True)
    return dest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['check', 'run', 'summarize'], default='run')
    p.add_argument('--work-root', type=Path, default=DEFAULT_WORK_ROOT)
    p.add_argument('--output-dir', type=Path, default=None)
    p.add_argument('--seeds', type=int, nargs='+', default=list(DEFAULT_SEEDS))
    p.add_argument('--arms', type=str, nargs='+', default=list(DEFAULT_ARMS))
    p.add_argument('--debug-cpu', action='store_true')
    args = p.parse_args()

    work_root = args.work_root.resolve()
    output_dir = args.output_dir.resolve() if args.output_dir else None
    seeds = [int(s) for s in args.seeds]
    arms = [str(a) for a in args.arms]
    for s in seeds:
        assert s in ALL_SEEDS, f'Unsupported seed {s}'
    for a in arms:
        assert a in ALL_ARMS, f'Unsupported arm {a}'

    worker_script = ASSET_DIR / 'run_coffee_full100_one.py'

    if args.mode == 'check':
        for seed in seeds:
            for arm in arms:
                job = f's{seed}_{arm}'
                cmd = [
                    sys.executable,
                    str(worker_script),
                    '--mode',
                    'check',
                    '--work-root',
                    str(work_root),
                    '--job',
                    job,
                ]
                if args.debug_cpu:
                    cmd.append('--debug-cpu')
                subprocess.run(cmd, check=True)
        print('ALL REQUESTED JOBS PASSED PREFLIGHT CHECK.', flush=True)
        return

    if args.mode == 'run':
        for seed in seeds:
            for arm in arms:
                job = f's{seed}_{arm}'
                run = run_folder(work_root, job, args.debug_cpu)
                act = determine_action(work_root, run, job, args.debug_cpu)
                print(
                    f'=== [{datetime.datetime.now().isoformat(timespec="seconds")}] JOB {job}: action={act} ===',
                    flush=True,
                )
                if act != 'skip':
                    cmd = [
                        sys.executable,
                        str(worker_script),
                        '--mode',
                        act,
                        '--work-root',
                        str(work_root),
                        '--job',
                        job,
                    ]
                    if args.debug_cpu:
                        cmd.append('--debug-cpu')
                    subprocess.run(cmd, check=True)
                validate_run(run, job, args.debug_cpu)
                verify_seed_pairing(work_root, seed, arms, args.debug_cpu)

                # Immediately publish single-arm summary and partial seed comparison to Syncthing output_dir
                if output_dir is not None:
                    atomic_copy_to_sync(
                        run / 'summary.json',
                        output_dir,
                        dst_name=f'arm_{job}_summary.json',
                    )
                    if (run / 'rcma_epoch_history.jsonl').is_file():
                        atomic_copy_to_sync(
                            run / 'rcma_epoch_history.jsonl',
                            output_dir,
                            dst_name=f'arm_{job}_rcma_epoch_history.jsonl',
                        )
                _, seed_comp_path = summarize_seed(work_root, seed, arms, args.debug_cpu)
                _, multi_comp_path = summarize_all_seeds(
                    work_root, seeds, arms, args.debug_cpu
                )
                if output_dir is not None:
                    atomic_copy_to_sync(seed_comp_path, output_dir)
                    atomic_copy_to_sync(multi_comp_path, output_dir)

            # All requested arms for this seed completed -> package seed archive and sync
            seed_zip = pack_archive(
                work_root, [seed], arms, tag=f'seed{seed}', debug=args.debug_cpu
            )
            if output_dir is not None:
                atomic_copy_to_sync(seed_zip, output_dir)

    _, multi_comp_path = summarize_all_seeds(work_root, seeds, arms, args.debug_cpu)
    all_zip = pack_archive(work_root, seeds, arms, tag='all_seeds', debug=args.debug_cpu)
    if output_dir is not None:
        atomic_copy_to_sync(multi_comp_path, output_dir)
        atomic_copy_to_sync(all_zip, output_dir)
    print('ALL REQUESTED FULL-100 RUNS COMPLETE.', flush=True)


if __name__ == '__main__':
    main()
