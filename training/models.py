"""
Shared model construction for all training/evaluation/inference scripts.

Consolidates what was previously five near-identical copies of a
get_model()/load_model() pair (train_baseline.py, cross_generator_experiment.py,
single_generator_experiment.py, evaluate_videos.py, inference/predict_video.py) —
each now imports build_model()/load_checkpoint() from here instead. See
docs/EXPERIMENT_PLAN.md Step A.
"""

import torch
import torch.nn as nn
import torchvision.models as tv_models

ARCHITECTURES = ("resnet18", "resnet34", "resnet50", "efficientnet_b0")

_RESNET_BUILDERS = {
    "resnet18": tv_models.resnet18,
    "resnet34": tv_models.resnet34,
    "resnet50": tv_models.resnet50,
}
_RESNET_WEIGHTS = {
    "resnet18": tv_models.ResNet18_Weights.IMAGENET1K_V1,
    "resnet34": tv_models.ResNet34_Weights.IMAGENET1K_V1,
    "resnet50": tv_models.ResNet50_Weights.IMAGENET1K_V1,
}


def _inflate_stem_weights(old_stem, new_stem, in_channels):
    """
    Copy the pretrained 3-channel RGB stem kernels into the first 3 input
    channels of the new multi-channel stem; any additional (FFT/residual/
    flow) channels are left at their random init. Today's default
    (inflate_stem=False everywhere) discards the pretrained stem entirely by
    replacing conv1/features[0][0] wholesale — this is the untested,
    nearly-free alternative flagged in docs/EXPERIMENT_PLAN.md Step A2.
    """
    with torch.no_grad():
        n = min(3, in_channels)
        new_stem.weight[:, :n] = old_stem.weight[:, :n]


def build_model(arch="resnet18", in_channels=5, pretrained=True, inflate_stem=False):
    """
    Build a binary-classification model with a modified input stem for
    `in_channels`-channel forensic input (RGB[+FFT+Residual[+Flow]]) and a
    single-logit output head.

    Args:
        arch: one of ARCHITECTURES
        in_channels: 3 (RGB-only), 5 (RGB+FFT+Residual), or 7 (+flow)
        pretrained: load ImageNet weights for the backbone before stem/head
            surgery. Pass False when about to overwrite everything with a
            trained checkpoint's state_dict (see load_checkpoint).
        inflate_stem: if True (and pretrained), copy the pretrained 3-channel
            RGB stem kernels into the new stem's first 3 channels instead of
            discarding them. See _inflate_stem_weights.

    Returns:
        Model, not yet moved to any device.
    """
    if arch not in ARCHITECTURES:
        raise ValueError(f"Unknown arch {arch!r}, must be one of {ARCHITECTURES}")

    if arch == "efficientnet_b0":
        weights = tv_models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = tv_models.efficientnet_b0(weights=weights)
        old_stem = model.features[0][0]
        new_stem = nn.Conv2d(
            in_channels, old_stem.out_channels, kernel_size=old_stem.kernel_size,
            stride=old_stem.stride, padding=old_stem.padding,
            bias=old_stem.bias is not None,
        )
        if pretrained and inflate_stem:
            _inflate_stem_weights(old_stem, new_stem, in_channels)
        model.features[0][0] = new_stem
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
        return model

    weights = _RESNET_WEIGHTS[arch] if pretrained else None
    model = _RESNET_BUILDERS[arch](weights=weights)
    old_stem = model.conv1
    new_stem = nn.Conv2d(
        in_channels, old_stem.out_channels, kernel_size=old_stem.kernel_size,
        stride=old_stem.stride, padding=old_stem.padding, bias=False,
    )
    if pretrained and inflate_stem:
        _inflate_stem_weights(old_stem, new_stem, in_channels)
    model.conv1 = new_stem
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model


def load_checkpoint(weights_path, arch, in_channels, device="cpu"):
    """
    Build `arch` from scratch (no ImageNet weights — about to be overwritten)
    and load trained weights from `weights_path`. Used by evaluation/inference,
    where the checkpoint's own weights are the only ones that matter.
    """
    model = build_model(arch=arch, in_channels=in_channels, pretrained=False)
    state = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model
