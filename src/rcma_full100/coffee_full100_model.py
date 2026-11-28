"""TRP-Net RCMA adaptation at DEIM encoder P3, with explicit inference text and duplicate-registration guard."""
import copy

import torch
from torch import nn

from engine.core import GLOBAL_CONFIG, register
from engine.data.dataset.coco_dataset import CocoDetection
from engine.deim.deim import DEIM
from coffee_rcma20_block import RCMA

# Clear any prior registration in case module is reloaded in the same process
GLOBAL_CONFIG.pop('ImageCaptionDataset', None)
GLOBAL_CONFIG.pop('ImageCaptionDEIM', None)


@register()
class ImageCaptionDataset(CocoDetection):
    def load_item(self, index):
        image, target = super().load_item(index)
        metadata = self.coco.imgs[self.ids[index]]
        vector = torch.tensor(metadata['image_text'], dtype=torch.float32)
        if vector.shape != (512,) or not torch.isfinite(vector).all():
            raise ValueError('Missing or invalid cached image-level text vector.')
        target['image_text'] = vector
        return image, target


@register()
class ImageCaptionDEIM(DEIM):
    def __init__(
        self,
        backbone,
        encoder,
        decoder,
        o2m_c=False,
        num_classes=3,
        arm='rgb',
        fixed_query=None,
        module_seed=4201,
    ):
        super().__init__(backbone, encoder, decoder, o2m_c=o2m_c, num_classes=num_classes)
        if arm not in ['rgb', 'visual', 'paired', 'shuffled'] or o2m_c:
            raise ValueError('Unsupported RCMA experiment arm or one-to-many branch.')
        self.arm = arm
        self.register_buffer('fixed_query', torch.tensor(fixed_query, dtype=torch.float32))
        if self.fixed_query.shape != (512,) or self.fixed_query.norm() < 0.1:
            raise ValueError('Use the frozen nonzero training-mean caption vector.')
        self.rcma = None
        if arm != 'rgb':
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(module_seed)
                self.rcma = RCMA(
                    channels=256,
                    text_dim=512,
                    attn_dim=64,
                    alpha_init=0.001,
                    alpha_max=0.02,
                )
        self.feature_audit = {
            'training_batches': 0,
            'training_rcma_calls': 0,
            'evaluation_batches': 0,
            'evaluation_rcma_calls': 0,
            'last_input_shape': None,
            'last_feature_shapes': None,
        }

    def forward(self, images, targets=None, text_features=None):
        features = list(self.encoder(self.backbone(images)))
        if self.rcma is not None:
            if self.arm == 'visual' and text_features is None:
                text_features = self.fixed_query.expand(images.shape[0], -1)
            elif self.arm == 'visual' and text_features is not None:
                # During standard training/eval, visual arm always uses fixed_query unless explicitly probed
                if getattr(self, '_allow_external_text_probe', False):
                    pass
                else:
                    text_features = self.fixed_query.expand(images.shape[0], -1)
            elif text_features is None and targets is not None:
                text_features = torch.stack([target['image_text'] for target in targets])
            if text_features is None or text_features.shape != (images.shape[0], 512):
                raise ValueError('This multimodal detector requires text_features with shape [B,512].')
            if not torch.isfinite(text_features).all():
                raise ValueError('Nonfinite inference text features.')
            features[0] = self.rcma(features[0], text_features)
        training = self.training and torch.is_grad_enabled()
        prefix = 'training' if training else 'evaluation'
        self.feature_audit[prefix + '_batches'] += 1
        self.feature_audit[prefix + '_rcma_calls'] += int(self.rcma is not None)
        self.feature_audit['last_input_shape'] = list(images.shape)
        self.feature_audit['last_feature_shapes'] = [list(value.shape) for value in features]
        return self.decoder(features, targets if self.training else None)


def configure_rcma_model(config, arm, fixed_query, size, seed=42):
    result = copy.deepcopy(config)
    result['model'] = 'ImageCaptionDEIM'
    result['ImageCaptionDEIM'] = dict(
        result['DEIM'],
        arm=arm,
        fixed_query=fixed_query,
        module_seed=4201 + seed - 42,
    )
    for split in ['train', 'val']:
        result[split + '_dataloader']['dataset']['type'] = 'ImageCaptionDataset'
    result['train_dataloader']['dataset']['transforms'] = {
        'type': 'Compose',
        'ops': [
            {'type': 'RandomHorizontalFlip', 'p': 0.5},
            {'type': 'Resize', 'size': [size, size]},
            {'type': 'SanitizeBoundingBoxes', 'min_size': 1},
            {'type': 'ConvertPILImage', 'dtype': 'float32', 'scale': True},
            {'type': 'ConvertBoxes', 'fmt': 'cxcywh', 'normalize': True},
        ],
    }
    result['train_dataloader']['collate_fn'].update(
        mixup_prob=0.0, copyblend_prob=0.0, base_size_repeat=None
    )
    return result


@torch.no_grad()
def evaluate(
    model,
    criterion,
    postprocessor,
    data_loader,
    coco_evaluator,
    device,
    test_only=False,
    output_dir=None,
    yolo_metrice=False,
    other_platform_model=None,
):
    """Retain native COCO evaluation, feeding cached RGB-only captions explicitly."""
    from engine.solver.det_engine import _build_resize_pad_metadata, _evaluator_update
    from engine.solver.sample_adapter import (
        move_samples_to_device,
        select_model_input_for_model,
    )

    if other_platform_model is not None or yolo_metrice:
        raise ValueError('This experiment uses native PyTorch COCO evaluation.')
    model.eval()
    criterion.eval()
    coco_evaluator.cleanup()
    for samples, targets in data_loader:
        samples = move_samples_to_device(samples, device, non_blocking=True)
        targets = move_samples_to_device(targets, device, non_blocking=True)
        images = select_model_input_for_model(samples, model=model, key='rgb')
        vectors = torch.stack([target['image_text'] for target in targets])
        outputs = model(images, text_features=vectors)
        sizes = torch.stack([target['orig_size'] for target in targets])
        resize_pad = _build_resize_pad_metadata(targets, images)
        results = postprocessor(outputs, sizes, for_eval=True, resize_pad=resize_pad)
        predictions = {
            int(target['image_id'].item()): output
            for target, output in zip(targets, results)
        }
        _evaluator_update(coco_evaluator, predictions, targets)
    coco_evaluator.synchronize_between_processes()
    coco_evaluator.accumulate()
    coco_evaluator.summarize()
    return {'coco_eval_bbox': coco_evaluator.coco_eval['bbox'].stats.tolist()}, coco_evaluator
