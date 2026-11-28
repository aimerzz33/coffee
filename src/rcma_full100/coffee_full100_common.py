"""Shared data preparation, COCO evaluation, and run verification for 100-epoch 4-arm paired RCMA experiments."""
from pathlib import Path
import contextlib
import copy
import gzip
import hashlib
import io
import json
import math
import os
import time

NAMES = ['roya', 'coco', 'minador']
RECIPE = 'Coffee_DEIM_RCMA_Full100_v1_20261124'
DEFAULT_SEEDS = (42, 43, 44)
DEFAULT_ARMS = ('rgb', 'paired', 'shuffled', 'visual')
ALL_ARMS = ('rgb', 'visual', 'paired', 'shuffled')
ALL_SEEDS = (42, 43, 44)
JOBS = tuple(f's{seed}_{arm}' for seed in ALL_SEEDS for arm in ALL_ARMS)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
        encoding='utf-8',
    )
    for attempt in range(20):
        try:
            temporary.replace(path)
            break
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.05)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=True).encode()
    ).hexdigest()


def parse_job(job):
    seed_text, arm = job.split('_', 1)
    if not seed_text.startswith('s'):
        raise ValueError('Invalid job ' + str(job))
    seed = int(seed_text[1:])
    if seed not in ALL_SEEDS or arm not in ALL_ARMS:
        raise ValueError('Unknown full100 job ' + str(job))
    return seed, arm


def assert_finite_model_state(state, torch):
    for key, value in state.items():
        if value.is_floating_point() and key != 'decoder.anchors':
            assert torch.isfinite(value).all(), key
    if 'decoder.anchors' in state:
        anchors = state['decoder.anchors']
        mask = state['decoder.valid_mask'].expand_as(anchors)
        assert torch.isfinite(anchors[mask]).all()
        assert torch.isinf(anchors[~mask]).all()


def resolve_text_bank_path(work_root: Path, asset_dir: Path) -> Path:
    candidates = [
        asset_dir / 'text_bank.pt',
        work_root / 'coffee_pair43_assets' / 'text_bank.pt',
        work_root / 'coffee_pair44_assets' / 'text_bank.pt',
        work_root / 'coffee_rcma20_text' / 'text_bank.pt',
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError('Could not locate text_bank.pt in work_root or asset_dir')


def prepare_data(work_root: Path):
    assets = work_root / 'coffee_deim_assets'
    lock = read(assets / 'dataset_lock.json')
    for relative, expected_digest in lock['files'].items():
        if sha(work_root / relative) != expected_digest:
            raise RuntimeError('Dataset changed: ' + relative)
    records = read(work_root / 'provenance/split_manifest.json')
    groups = {
        split: {r['group_id'] for r in records if r['split'] == split}
        for split in ['train', 'val', 'test']
    }
    assert all(
        not (groups[a] & groups[b])
        for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]
    )
    gts = {}
    paths = {}
    mapping = {}
    cache_dir = work_root / 'coffee_full100_cache' / 'annotations'
    for split in ['train', 'val']:
        selected = sorted(
            [r for r in records if r['split'] == split], key=lambda r: r['stem']
        )
        document = {
            'info': {'description': 'Fixed CoffeeLeaf grouped repair, unchanged labels'},
            'licenses': [],
            'images': [],
            'annotations': [],
            'categories': [{'id': i, 'name': name} for i, name in enumerate(NAMES)],
        }
        for image_id, row in enumerate(selected, 1):
            for path_key, hash_key in [
                ('image_path', 'image_sha256'),
                ('label_path', 'label_sha256'),
            ]:
                if sha(work_root / row[path_key]) != row[hash_key]:
                    raise RuntimeError('Data changed: ' + row[path_key])
            width, height = row['width'], row['height']
            filename = Path(row['image_path']).name
            document['images'].append(
                {'id': image_id, 'file_name': filename, 'width': width, 'height': height}
            )
            mapping[f'{split}/{image_id}'] = {
                'stem': row['stem'],
                'group_id': row['group_id'],
                'image_path': row['image_path'],
            }
            count = 0
            for line in (
                (work_root / row['label_path'])
                .read_text(encoding='utf-8')
                .splitlines()
            ):
                if not line.strip():
                    continue
                values = [float(v) for v in line.split()]
                assert len(values) == 5 and all(math.isfinite(v) for v in values)
                cls, cx, cy, w, h = values
                assert cls == int(cls) and 0 <= cls < 3 and w > 0 and h > 0
                x0 = max(0.0, (cx - w / 2) * width)
                y0 = max(0.0, (cy - h / 2) * height)
                x1 = min(float(width), (cx + w / 2) * width)
                y1 = min(float(height), (cy + h / 2) * height)
                assert x1 > x0 and y1 > y0
                document['annotations'].append(
                    {
                        'id': len(document['annotations']) + 1,
                        'image_id': image_id,
                        'category_id': int(cls),
                        'bbox': [x0, y0, x1 - x0, y1 - y0],
                        'area': (x1 - x0) * (y1 - y0),
                        'iscrowd': 0,
                    }
                )
                count += 1
            assert count == row['boxes']
        expected = read(work_root / 'dataset_info.json')['statistics'][split]
        assert (
            len(document['images']) == expected['images']
            and len(document['annotations']) == expected['boxes']
        )
        annotated = {a['image_id'] for a in document['annotations']}
        assert (
            sum(im['id'] not in annotated for im in document['images'])
            == expected['background_images']
        )
        path = cache_dir / f'instances_{split}.json'
        write(path, document)
        gts[split] = document
        paths[split] = path
    write(cache_dir / 'image_mapping.json', mapping)
    return lock, records, gts, paths


def materialize_inputs(gts, arm: str, work_root: Path, asset_dir: Path):
    import torch

    if arm not in ALL_ARMS:
        raise ValueError('Unknown experiment arm: ' + str(arm))
    cohort_path = asset_dir / 'cohort.json'
    bank_path = resolve_text_bank_path(work_root, asset_dir)
    cohort = read(cohort_path)
    if cohort['counts'] != {'train': 1592, 'val': 367}:
        raise RuntimeError('Expected full fixed coffee split (1592 train, 367 val).')
    if 'shuffled_assignment' not in cohort or len(cohort['shuffled_assignment']) != 1959:
        raise RuntimeError('cohort.json missing full 1959 shuffled_assignment map.')

    bank = torch.load(bank_path, map_location='cpu', weights_only=True)
    expected_ids = [row['case_id'] for row in cohort['rows']]
    if bank['ids'] != expected_ids:
        raise RuntimeError('text_bank.pt IDs do not match cohort.json rows.')
    raw_vectors = bank['qwen'] if 'qwen' in bank else bank['vectors']
    if raw_vectors.shape != (1959, 512) or not torch.allclose(
        raw_vectors.norm(dim=1), torch.ones(1959), atol=1e-5
    ):
        raise RuntimeError('Invalid CLIP matrix in text_bank.pt')
    vectors = {key: raw_vectors[index].tolist() for index, key in enumerate(bank['ids'])}

    # Verify cross-group property of shuffled_assignment
    row_by_id = {row['case_id']: row for row in cohort['rows']}
    for cid, donor_id in cohort['shuffled_assignment'].items():
        assert row_by_id[cid]['split'] == row_by_id[donor_id]['split']
        assert row_by_id[cid]['group_id'] != row_by_id[donor_id]['group_id']

    documents = {}
    for split in ['train', 'val']:
        rows = {
            Path(row['image_path']).name: row
            for row in cohort['rows']
            if row['split'] == split
        }
        document = copy.deepcopy(gts[split])
        document['images'] = [
            image for image in document['images'] if image['file_name'] in rows
        ]
        ids = {image['id'] for image in document['images']}
        document['annotations'] = [
            ann for ann in document['annotations'] if ann['image_id'] in ids
        ]
        for image in document['images']:
            key = rows[image['file_name']]['case_id']
            donor = cohort['shuffled_assignment'][key] if arm == 'shuffled' else key
            image['image_text'] = vectors[donor]
        assert len(document['images']) == cohort['counts'][split]
        documents[split] = document
    return documents, bank['training_mean'].tolist(), cohort_path, bank_path


def coco_score(gt, predictions):
    gt = copy.deepcopy(gt)
    predictions = copy.deepcopy(predictions)
    import numpy as np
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
            dt.dataset = {**gt, 'annotations': []}
            dt.createIndex()
        evaluator = COCOeval(coco, dt, 'bbox')
        evaluator.params.maxDets = [1, 10, 300]
        evaluator.params.imgIds = [image['id'] for image in gt['images']]
        evaluator.params.catIds = [0, 1, 2]
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    precision = evaluator.eval['precision']
    stats12 = [float(x) for x in evaluator.stats.tolist()]

    def mean_valid(values):
        values = values[values >= 0]
        return float(values.mean()) if values.size else None

    per_class = []
    for index, name in enumerate(NAMES):
        p = precision[:, :, index, 0, -1]
        p_small = precision[:, :, index, 1, -1]
        p_medium = precision[:, :, index, 2, -1]
        p_large = precision[:, :, index, 3, -1]
        per_class.append(
            {
                'id': index,
                'name': name,
                'AP50_95': mean_valid(p),
                'AP50': mean_valid(p[np.isclose(evaluator.params.iouThrs, 0.5)]),
                'AP75': mean_valid(p[np.isclose(evaluator.params.iouThrs, 0.75)]),
                'AP_small': mean_valid(p_small),
                'AP_medium': mean_valid(p_medium),
                'AP_large': mean_valid(p_large),
            }
        )
    result = {
        'AP50_95': mean_valid(precision[:, :, :, 0, -1]),
        'AP50': mean_valid(precision[np.isclose(evaluator.params.iouThrs, 0.5), :, :, 0, -1]),
        'AP75': mean_valid(precision[np.isclose(evaluator.params.iouThrs, 0.75), :, :, 0, -1]),
        'AP_small': stats12[3],
        'AP_medium': stats12[4],
        'AP_large': stats12[5],
        'all12_stats': stats12,
        'per_class': per_class,
        'maxDets': [1, 10, 300],
        'IoU_thresholds': [float(v) for v in evaluator.params.iouThrs],
        'recall_points': len(evaluator.params.recThrs),
        'images': len(gt['images']),
        'boxes': len(gt['annotations']),
        'metric': 'pycocotools COCO precision tensor, area=all, maxDet=300; avoids summarize() default maxDet100',
    }
    return result


def dump_predictions(path, predictions):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, 'wt', encoding='utf-8', compresslevel=3) as stream:
        for row in predictions:
            stream.write(json.dumps(row, separators=(',', ':')) + '\n')


def load_predictions(path):
    rows = []
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def run_folder(work_root: Path, job: str, debug: bool = False) -> Path:
    seed, arm = parse_job(job)
    prefix = 'debug_' if debug else ''
    return (
        work_root
        / 'coffee_full100_runs'
        / f'{prefix}coffee_rcma_full100_{arm}_seed{seed}'
    )


def run_lock_path(work_root: Path, run: Path) -> Path:
    return work_root / 'coffee_full100_locks' / (run.name + '.lock')


def acquire_process_lock(path, message='Another process owns this experiment lock.'):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open('a+b')
    try:
        handle.seek(0, 2)
        if handle.tell() == 0:
            handle.write(b'0')
            handle.flush()
        handle.seek(0)
        if os.name == 'nt':
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        handle.close()
        raise RuntimeError(message) from error
    return handle


def seal_run(run: Path):
    names = [
        'summary.json',
        'experiment.json',
        'initialization.json',
        'preflight.json',
        'config.yml',
        'config_lock.json',
        'COCO_val.json',
        'log.txt',
        'optimizer_update_check.json',
        'regression_update_check.json',
        'rcma_training_audit.json',
        'RCMA_update_check.json',
        'feature_audit.json',
        'validation_predictions.jsonl.gz',
        'common_COCO_metrics.json',
        'checkpoint_ horizons_summary.json'.replace(' ', ''),
        'COMPLETE.json',
        'best_ema_weights.pth',
    ]
    write(
        run / 'completion_receipt.json',
        {'files': {name: sha(run / name) for name in names if (run / name).is_file()}},
    )


def validate_run(run: Path, job: str, debug: bool = False):
    seed, arm = parse_job(job)
    summary = read(run / 'summary.json')
    experiment = read(run / 'experiment.json')
    target = 4 if debug else 100
    assert summary['state'] == 'complete' and summary['arm'] == experiment['arm'] == arm
    assert summary['seed'] == seed
    assert summary['completed_epoch_logs'] == summary['target_epochs'] == target
    assert summary['schedule_epochs'] == experiment['epochs'] == target
    assert experiment['recipe_version'] == RECIPE and experiment['run_limit'] == target
    assert experiment['seed'] == seed and experiment['debug_cpu'] == debug
    assert summary['strict_fresh_EMA_reload_passed'] and not summary['test_evaluated']
    for name, expected in read(run / 'completion_receipt.json')['files'].items():
        assert sha(run / name) == expected, 'Completed run changed ' + name
    assert read(run / 'rcma_training_audit.json')['pass']
    assert read(run / 'RCMA_update_check.json')['pass']
    logs = [
        json.loads(line)
        for line in (run / 'log.txt').read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]
    assert [row['epoch'] for row in logs] == list(range(target))
    return summary
