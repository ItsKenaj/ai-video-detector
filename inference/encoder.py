#!/usr/bin/env python3
"""
Frozen feature encoders, in the one place both serving and training can import them.

Extracted from `training/frozen_encoder_probe.py` so that scoring a video does not load the
training stack. That module imports sklearn, tqdm and `training.cross_generator_experiment`
(which itself pulls `torch.utils.data`, `cv2`, `preprocessing.features` and `training.models`)
at module level, so `inference/predict_video_frozen.py` was dragging all of it in just to call
`build_encoder`. That contradicted the serving artifact's own design rule -- no sklearn at
serving time, no version coupling to whatever fitted the model (see the module docstring of
`inference/export_frozen_artifact.py`) -- and it would have put the entire training tree into
the deployment image.

This module deliberately imports nothing but torch and torchvision. `frozen_encoder_probe`
re-exports both names, so every existing training script keeps working unchanged.
"""

import torch

DEVICE = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)


def build_encoder(name):
    """Return (frozen feature extractor, preprocessing transform, feature dim)."""
    import torchvision.models as tvm

    if name == "vit_b_16_swag":
        w = tvm.ViT_B_16_Weights.IMAGENET1K_SWAG_LINEAR_V1
        model = tvm.vit_b_16(weights=w)
        model.heads = torch.nn.Identity()
        dim = 768
    elif name == "vit_b_16_in1k":
        w = tvm.ViT_B_16_Weights.IMAGENET1K_V1
        model = tvm.vit_b_16(weights=w)
        model.heads = torch.nn.Identity()
        dim = 768
    elif name == "efficientnet_b0_in1k":
        # Same architecture as the trained baseline, so this arm isolates freezing alone.
        w = tvm.EfficientNet_B0_Weights.IMAGENET1K_V1
        model = tvm.efficientnet_b0(weights=w)
        model.classifier = torch.nn.Identity()
        dim = 1280
    else:
        raise ValueError(name)

    model.eval().to(DEVICE)
    for p in model.parameters():
        p.requires_grad = False
    return model, w.transforms(), dim
