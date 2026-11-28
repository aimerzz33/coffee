"""Full COCO transfer, matched class heads, and finite-loss preflight checks."""
from pathlib import Path
import copy
import hashlib
import json
import random

import numpy as np
import torch


def state_digest(state):
    digest = hashlib.sha256()
    for key, tensor in sorted(state.items()):
        digest.update(key.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def rng_digests():
    numpy_state = np.random.get_state()
    numpy_digest = hashlib.sha256(numpy_state[0].encode())
    numpy_digest.update(numpy_state[1].tobytes())
    numpy_digest.update(repr(numpy_state[2:]).encode())
    return {
        'CPU_RNG_sha256': state_digest({'cpu': torch.get_rng_state()}),
        'Python_RNG_sha256': hashlib.sha256(repr(random.getstate()).encode()).hexdigest(),
        'NumPy_RNG_sha256': numpy_digest.hexdigest(),
        'CUDA_RNG_sha256': state_digest(
            {str(index): value for index, value in enumerate(torch.cuda.get_rng_state_all())}
        )
        if torch.cuda.is_available()
        else None,
    }


def regression_parameter(model):
    return model.decoder.dec_bbox_head[-1].layers[-1].weight


def is_classification_key(key):
    return key.startswith(
        ('decoder.enc_score_head.', 'decoder.dec_score_head.', 'decoder.denoising_class_embed.')
    )


def matched_class_heads(work_root: Path, seed=42):
    from engine.backbone.hgnetv2 import HGNetv2
    from engine.deim.hybrid_encoder import HybridEncoder
    from engine.deim.dfine_decoder import DFINETransformer
    from engine.deim.deim import DEIM

    base = json.loads(
        (work_root / 'coffee_deim_assets/base_config.json').read_text(encoding='utf-8')
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        reference = DEIM(
            HGNetv2(**base['HGNetv2']),
            HybridEncoder(**base['HybridEncoder']),
            DFINETransformer(num_classes=3, **base['DFINETransformer']),
            num_classes=3,
        )
    return {
        key: value.clone()
        for key, value in reference.state_dict().items()
        if is_classification_key(key)
    }


def initialize_full_coco(model, weight: Path, work_root: Path, debug=False, seed=42):
    from coffee_full100_common import sha

    current = model.state_dict()
    source = torch.load(weight, map_location='cpu', weights_only=True)['model']
    transferred = {}
    for key, value in source.items():
        if is_classification_key(key) or key in ['decoder.anchors', 'decoder.valid_mask']:
            continue
        assert key in current and current[key].shape == value.shape, key
        transferred[key] = value.clone()
    heads = matched_class_heads(work_root, seed)
    assert set(heads) == {key for key in current if is_classification_key(key)}
    result = model.load_state_dict(dict(transferred, **heads), strict=False)
    assert not result.unexpected_keys
    installed = model.state_dict()
    assert all(torch.equal(installed[key], value) for key, value in transferred.items())
    assert all(torch.equal(installed[key], value) for key, value in heads.items())
    missing = set(dict(model.named_parameters())) - set(transferred) - set(heads)
    assert all(key.startswith('rcma.') for key in missing), missing
    assert bool(missing) == (model.arm != 'rgb')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return {
        'full_pretrain_sha256': sha(weight),
        'arm': model.arm,
        'seed': seed,
        'transferred_nonclass_source_tensors': len(transferred),
        'all_existing_nonclass_source_tensors_verified': True,
        'shared_initial_sha256': state_digest(transferred),
        'class_head_initial_sha256': state_digest(heads),
        'total_parameters': sum(value.numel() for value in model.parameters()),
        'new_RCMA_parameter_keys': sorted(missing),
        'new_RCMA_initial_sha256': state_digest({key: installed[key] for key in missing}),
        'regenerated_cache_and_new_keys': result.missing_keys,
        **rng_digests(),
    }


def preflight(model, criterion, device, size):
    model.to(device)
    criterion.to(device)
    snapshot = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    before = state_digest(snapshot)
    audit = copy.deepcopy(model.feature_audit)
    training = model.training
    criterion_training = criterion.training
    prior_model = criterion.model
    rng = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    )
    empty = {
        'labels': torch.empty(0, dtype=torch.long, device=device),
        'boxes': torch.empty(0, 4, device=device),
        'image_text': torch.nn.functional.normalize(torch.ones(512, device=device), dim=0),
    }
    positive = {
        'labels': torch.tensor([0], dtype=torch.long, device=device),
        'boxes': torch.tensor([[0.5, 0.5, 0.2, 0.2]], device=device),
        'image_text': torch.nn.functional.normalize(
            torch.arange(512, device=device, dtype=torch.float32), dim=0
        ),
    }
    results = {}
    try:
        criterion.set_model(model)
        criterion.set_epoch(0)
        model.train()
        criterion.train()
        images = torch.zeros(2, 3, size, size, device=device)
        for name, targets in [
            ('all_empty', [empty, empty]),
            ('positive_and_empty', [positive, empty]),
        ]:
            model.zero_grad(set_to_none=True)
            output = model(images, targets)
            losses = criterion(output, targets)
            total = sum(losses.values())
            assert torch.isfinite(total)
            total.backward()
            gradients = [
                parameter.grad
                for parameter in model.parameters()
                if parameter.grad is not None
            ]
            assert gradients and all(torch.isfinite(value).all() for value in gradients)
            results[name] = {
                'total_loss': float(total.detach()),
                'feature_shapes': model.feature_audit['last_feature_shapes'],
                'pass': True,
            }
            if model.arm != 'rgb' and name == 'positive_and_empty':
                for branch in [
                    'query.weight',
                    'edge_pw.weight',
                    'key.weight',
                    'delta.weight',
                    'alpha_logit',
                ]:
                    gradient = dict(model.rcma.named_parameters())[branch].grad
                    assert gradient is not None and float(gradient.abs().sum()) > 0, branch
                    results[name][branch + '_gradient_abs_sum'] = float(
                        gradient.abs().sum()
                    )
        model.eval()
        features = torch.randn(2, 512, device=device)
        with torch.no_grad():
            first = model(images, text_features=features)['pred_boxes']
            second = model(images, text_features=features.flip(0))['pred_boxes']
        difference = float((first - second).abs().max())
        assert (difference > 0) == (model.arm in ['paired', 'shuffled']), difference
        results['eval_text_changes_boxes'] = difference
    finally:
        model.zero_grad(set_to_none=True)
        model.load_state_dict(snapshot, strict=True)
        model.feature_audit = audit
        criterion.reset_model()
        if prior_model is not None:
            criterion.set_model(prior_model)
        model.train(training)
        criterion.train(criterion_training)
        random.setstate(rng[0])
        np.random.set_state(rng[1])
        torch.set_rng_state(rng[2])
        if rng[3]:
            torch.cuda.set_rng_state_all(rng[3])
    assert state_digest(model.state_dict()) == before
    results['model_state_and_RNG_restored'] = True
    return results


def audit_training(entries, arm, audit):
    assert entries and all(np.isfinite(row['train_loss']) for row in entries)
    assert audit['training_batches'] > 0 and audit['evaluation_batches'] > 0
    assert audit['training_rcma_calls'] == (
        audit['training_batches'] if arm != 'rgb' else 0
    )
    size = audit['last_input_shape'][-1]
    assert [row[-1] for row in audit['last_feature_shapes']] == [
        size // stride for stride in [8, 16, 32]
    ]
    return {
        'pass': True,
        'arm': arm,
        'epochs': len(entries),
        'feature_forward_audit': dict(audit),
    }
