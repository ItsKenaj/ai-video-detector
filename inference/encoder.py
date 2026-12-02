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


# Names used by probe 1 and by M3 (docs/M3_ENCODER_SCALING.md).
TORCHVISION_ENCODERS = (
    "vit_b_16_swag",
    "vit_b_16_in1k",
    "vit_l_16_in1k",
    "efficientnet_b0_in1k",
)
# Optional deps (open_clip / transformers); kept out of the serving import path until used.
# clip_vit_l_14 is kept as-is so results/m3/clip_vit_l_14/ stays reproducible; it builds the
# "ViT-L-14" config (GELU) around the OpenAI weights, which were trained with QuickGELU
# (open_clip warns about the mismatch). clip_vit_l_14_quickgelu is the corrected build.
OPTIONAL_ENCODERS = ("clip_vit_l_14", "clip_vit_l_14_quickgelu", "dinov3_vitl16")
SUPPORTED_ENCODERS = TORCHVISION_ENCODERS + OPTIONAL_ENCODERS


def build_encoder(name):
    """Return (frozen feature extractor, preprocessing transform, feature dim).

    M3 note: vit_l_16_in1k isolates *capacity* under ImageNet-1k (weaker pretraining
    than SWAG). clip_vit_l_14 / dinov3_vitl16 test stronger foundation pretraining;
    they lazy-import optional packages so serving need not ship those weights.
    """
    import torchvision.models as tvm

    if name == "vit_b_16_swag":
        w = tvm.ViT_B_16_Weights.IMAGENET1K_SWAG_LINEAR_V1
        model = tvm.vit_b_16(weights=w)
        model.heads = torch.nn.Identity()
        dim = 768
        tf = w.transforms()
    elif name == "vit_b_16_in1k":
        w = tvm.ViT_B_16_Weights.IMAGENET1K_V1
        model = tvm.vit_b_16(weights=w)
        model.heads = torch.nn.Identity()
        dim = 768
        tf = w.transforms()
    elif name == "vit_l_16_in1k":
        # M3 size control: larger ViT, but ImageNet-1k only — expected to *lose* to
        # SWAG-B/16 if pretraining scale dominates capacity (probe 1's lesson).
        w = tvm.ViT_L_16_Weights.IMAGENET1K_V1
        model = tvm.vit_l_16(weights=w)
        model.heads = torch.nn.Identity()
        dim = 1024
        tf = w.transforms()
    elif name == "efficientnet_b0_in1k":
        # Same architecture as the trained baseline, so this arm isolates freezing alone.
        w = tvm.EfficientNet_B0_Weights.IMAGENET1K_V1
        model = tvm.efficientnet_b0(weights=w)
        model.classifier = torch.nn.Identity()
        dim = 1280
        tf = w.transforms()
    elif name == "clip_vit_l_14":
        model, tf, dim = _build_clip_vit_l_14()
    elif name == "clip_vit_l_14_quickgelu":
        model, tf, dim = _build_clip_vit_l_14("ViT-L-14-quickgelu")
    elif name == "dinov3_vitl16":
        model, tf, dim = _build_dinov3_vitl16()
    else:
        raise ValueError(f"unknown encoder {name!r}; supported={SUPPORTED_ENCODERS}")

    model.eval().to(DEVICE)
    for p in model.parameters():
        p.requires_grad = False
    return model, tf, dim


def _build_clip_vit_l_14(model_name="ViT-L-14"):
    """OpenAI CLIP ViT-L/14 via open_clip (proposal M3). Lazy import.

    `model_name` selects the open_clip architecture config for the OpenAI weights.
    The default "ViT-L-14" uses GELU; the OpenAI checkpoint was trained with QuickGELU, so
    open_clip warns of a mismatch. "ViT-L-14-quickgelu" is the matching config. The default
    is left unchanged so existing caches (results/m3/clip_vit_l_14/) remain reproducible.
    """
    try:
        import open_clip
    except ImportError as e:
        raise SystemExit(
            "clip_vit_l_14 requires open_clip. "
            "Install with: pip install open_clip_torch"
        ) from e

    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained="openai"
    )
    visual = model.visual
    visual.eval()

    class _ClipVisual(torch.nn.Module):
        # Must register `visual` as a submodule so .to(DEVICE) moves weights.
        # A closure over `visual` leaves weights on CPU and breaks MPS batches.
        def __init__(self, visual_mod):
            super().__init__()
            self.visual = visual_mod

        def forward(self, x):
            return self.visual(x)

    # OpenAI CLIP ViT-L/14 projects to 768-d image embeddings (transformer width is 1024).
    probe = _ClipVisual(visual)
    with torch.no_grad():
        dim = int(probe(torch.zeros(1, 3, 224, 224)).shape[-1])
    return probe, preprocess, dim


def _build_dinov3_vitl16():
    """DINOv3 ViT-L/16 via torch.hub / transformers if available (preferred M3 arm)."""
    try:
        # Prefer the official hub entry when present; fall back to transformers.
        model = torch.hub.load("facebookresearch/dinov3", "dinov3_vitl16", pretrained=True)
        dim = int(getattr(model, "embed_dim", 1024))

        def tf(img):
            # Hub models typically expect the caller to use their companion transform;
            # use a torchvision ImageNet-style preprocess matching 224 ViT-L if none ships.
            import torchvision.transforms as T
            return T.Compose([
                T.Resize(256, interpolation=T.InterpolationMode.BICUBIC),
                T.CenterCrop(224),
                T.ToTensor(),
                T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ])(img)

        class _Dino(torch.nn.Module):
            def forward(self, x):
                out = model(x)
                if isinstance(out, dict):
                    return out.get("x_norm_clstoken", out.get("cls", next(iter(out.values()))))
                return out

        return _Dino(), tf, dim
    except Exception as hub_err:
        try:
            from transformers import AutoImageProcessor, AutoModel
        except ImportError as e:
            raise SystemExit(
                "dinov3_vitl16 requires facebookresearch/dinov3 via torch.hub "
                "or `pip install transformers`. "
                f"hub error: {hub_err}"
            ) from e

        name = "facebook/dinov3-vitl16-pretrain-lvd1689m"
        processor = AutoImageProcessor.from_pretrained(name)
        backbone = AutoModel.from_pretrained(name)
        dim = int(backbone.config.hidden_size)

        class _Proc:
            def __call__(self, img):
                # Returns CHW tensor suitable for a stacked batch.
                out = processor(images=img, return_tensors="pt")
                return out["pixel_values"].squeeze(0)

        class _HF(torch.nn.Module):
            def forward(self, x):
                return backbone(pixel_values=x).last_hidden_state[:, 0]

        return _HF(), _Proc(), dim
