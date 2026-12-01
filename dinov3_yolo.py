"""DINOv3 ViT backbone for Ultralytics YOLO26.

Adds two layers that Ultralytics' YAML parser can use:

    DINOv3               -> runs a (pretrained) DINOv3 ViT and returns 3 feature maps from different
                            transformer blocks, all at stride 16.
    SimpleFeaturePyramid -> ViTDet-style adapter that turns those 3 stride-16 maps into the
                            P3/8, P4/16, P5/32 pyramid the YOLO26 neck expects.
    DetailFeaturePyramid -> same pyramid, plus a small ResNet-18 branch on the full-resolution image
                            so P3/P4 get real stride-8/16 detail (see yolo26-dinov3-detail.yaml).
    DINOv3ConvNeXt       -> DINOv3 ConvNeXt (T/S/B/L) returning real stride 8/16/32 maps; no adapter
                            needed (see yolo26-dinov3-convnext.yaml).

The YOLO26 neck + end-to-end Detect head are kept unchanged (see yolo26-dinov3.yaml).

Import this module BEFORE building or loading a model:

    import dinov3_yolo  # registers the layers
    from ultralytics import YOLO
    model = YOLO("yolo26l-dinov3.yaml")

Checkpoints saved by Ultralytics pickle these classes, so `import dinov3_yolo` is also needed
before `YOLO("runs/.../best.pt")`.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# Short names -> Hugging Face repos (gated: accept the DINOv3 license on the model page and run
# `huggingface-cli login`, or pass a local directory path instead).
DINOV3_WEIGHTS = {
    "vits16": "facebook/dinov3-vits16-pretrain-lvd1689m",
    "vits16plus": "facebook/dinov3-vits16plus-pretrain-lvd1689m",
    "vitb16": "facebook/dinov3-vitb16-pretrain-lvd1689m",
    "vitl16": "facebook/dinov3-vitl16-pretrain-lvd1689m",
}

# Only used when pretrained=False (random init, for smoke tests / debugging without the weights).
_RANDOM_INIT_CFG = {
    "vits16": dict(hidden_size=384, num_hidden_layers=12, num_attention_heads=6, intermediate_size=1536),
    "vitb16": dict(hidden_size=768, num_hidden_layers=12, num_attention_heads=12, intermediate_size=3072),
    "vitl16": dict(hidden_size=1024, num_hidden_layers=24, num_attention_heads=16, intermediate_size=4096),
}


class DINOv3(nn.Module):
    """DINOv3 ViT feature extractor.

    Args:
        weights (str): short name in DINOV3_WEIGHTS, a Hugging Face repo id, or a local directory.
        out_indices (list[int]): transformer blocks to tap (1-based). Shallow -> P3, deep -> P5.
        pretrained (bool): load pretrained weights; False builds a randomly initialised ViT.

    Input:  images in [0, 1] RGB, as Ultralytics provides them, shape (B, 3, H, W).
    Output: list of 3 tensors, each (B, hidden_size, H/16, W/16).
    """

    def __init__(self, weights: str = "vits16", out_indices=(4, 8, 12), pretrained: bool = True,
                 return_image: bool = False):
        super().__init__()
        # True -> also return the input image as a 4th output, for DetailFeaturePyramid's CNN branch.
        # Kept as a separate flag so layer 0 stays "just the ViT" (freeze=1 freezes only the ViT).
        self.return_image = return_image
        from transformers import DINOv3ViTBackbone, DINOv3ViTConfig

        out_indices = list(out_indices)
        assert len(out_indices) == 3, "need exactly 3 blocks (for P3, P4, P5)"
        if pretrained:
            repo = DINOV3_WEIGHTS.get(weights, weights)
            self.vit = DINOv3ViTBackbone.from_pretrained(repo, out_indices=out_indices)
        else:
            cfg = DINOv3ViTConfig(
                **_RANDOM_INIT_CFG[weights], patch_size=16, num_register_tokens=4, out_indices=out_indices
            )
            self.vit = DINOv3ViTBackbone(cfg)
        cfg = self.vit.config
        self.out_indices = sorted(out_indices)
        self.patch = cfg.patch_size
        self.num_prefix = 1 + cfg.num_register_tokens  # CLS + register tokens precede the patch tokens
        self.out_channels = cfg.hidden_size
        # DINOv3 LVD-1689M models use ImageNet normalisation; Ultralytics feeds unnormalised [0, 1] images.
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def __getstate__(self):
        # Safety net: if anything ever called the Hugging Face forward (self.vit(...)), it installed
        # unpicklable hook closures. Strip them so torch.save / deepcopy (EMA, checkpoints) still work;
        # Hugging Face reinstalls them lazily if its forward is used again.
        for mod in self.vit.modules():
            for k, hook in list(mod._forward_hooks.items()):
                if "output_capturing_hook" in getattr(hook, "__qualname__", ""):
                    del mod._forward_hooks[k]
            mod.__dict__.pop("_output_capturing_hooks_installed", None)
        return self.__dict__.copy()

    def train(self, mode: bool = True):
        super().train(mode)
        # DINOv3's RoPE applies random shift/jitter/rescale of patch coordinates in train mode (an SSL
        # pretraining augmentation). Keep positions deterministic for detection fine-tuning.
        self.vit.rope_embeddings.eval()
        return self

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        # The blocks are run by hand instead of calling self.vit(...): the Hugging Face forward installs
        # output-capturing hooks (closures) that cannot be pickled, and Ultralytics pickles the whole
        # model when it saves checkpoints. The math is identical to DINOv3ViTBackbone.forward.
        image = x  # raw [0, 1] input, passed on unchanged when return_image=True
        b, _, h, w = x.shape
        ph, pw = (-h) % self.patch, (-w) % self.patch  # Ultralytics uses multiples of 32, but be safe
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph))
        gh, gw = x.shape[-2] // self.patch, x.shape[-1] // self.patch
        x = (x - self.mean.to(x.dtype)) / self.std.to(x.dtype)

        vit = self.vit
        tokens = vit.embeddings(x)
        rope = vit.rope_embeddings(x)  # RoPE -> works at any input resolution, no pos-embed interpolation
        outs = []
        for i, layer in enumerate(vit.model.layer, start=1):
            tokens = layer(tokens, position_embeddings=rope)
            if i in self.out_indices:
                t = vit.norm(tokens)[:, self.num_prefix :, :]
                outs.append(t.transpose(1, 2).reshape(b, -1, gh, gw))
            if i == self.out_indices[-1]:
                break  # skip unused deeper blocks
        if getattr(self, "return_image", False):  # getattr: checkpoints saved before this flag existed
            outs.append(image)
        return outs


class _ConvBNAct(nn.Sequential):
    def __init__(self, c1, c2, k=1, s=1):
        super().__init__(nn.Conv2d(c1, c2, k, s, k // 2, bias=False), nn.BatchNorm2d(c2), nn.SiLU(inplace=True))


class SimpleFeaturePyramid(nn.Module):
    """ViTDet-style simple feature pyramid over 3 stride-16 ViT maps.

    Args:
        c_in (int): ViT hidden size (384 ViT-S, 768 ViT-B, 1024 ViT-L).
        c_out (list[int]): output channels for [P3, P4, P5].

    Input:  list of 3 maps at stride 16 (shallow, middle, deep block).
    Output: list [P3 (stride 8), P4 (stride 16), P5 (stride 32)].
    """

    def __init__(self, c_in: int, c_out=(256, 512, 512)):
        super().__init__()
        c3, c4, c5 = c_out
        self.p3 = nn.Sequential(  # 2x upsample
            nn.ConvTranspose2d(c_in, c_in // 2, 2, 2),
            nn.BatchNorm2d(c_in // 2),
            nn.SiLU(inplace=True),
            _ConvBNAct(c_in // 2, c3, 1),
            _ConvBNAct(c3, c3, 3),
        )
        self.p4 = nn.Sequential(_ConvBNAct(c_in, c4, 1), _ConvBNAct(c4, c4, 3))
        self.p5 = nn.Sequential(_ConvBNAct(c_in, c5, 3, 2), _ConvBNAct(c5, c5, 3))  # 2x downsample

    def forward(self, feats: list[torch.Tensor]) -> list[torch.Tensor]:
        f_shallow, f_mid, f_deep = feats
        return [self.p3(f_shallow), self.p4(f_mid), self.p5(f_deep)]


DINOV3_CONVNEXT_WEIGHTS = {
    "convnext_tiny": "facebook/dinov3-convnext-tiny-pretrain-lvd1689m",
    "convnext_small": "facebook/dinov3-convnext-small-pretrain-lvd1689m",
    "convnext_base": "facebook/dinov3-convnext-base-pretrain-lvd1689m",
    "convnext_large": "facebook/dinov3-convnext-large-pretrain-lvd1689m",
}
_CONVNEXT_CFG = {  # only used when pretrained=False (smoke tests without downloading weights)
    "convnext_tiny": dict(depths=[3, 3, 9, 3], hidden_sizes=[96, 192, 384, 768]),
    "convnext_small": dict(depths=[3, 3, 27, 3], hidden_sizes=[96, 192, 384, 768]),
    "convnext_base": dict(depths=[3, 3, 27, 3], hidden_sizes=[128, 256, 512, 1024]),
    "convnext_large": dict(depths=[3, 3, 27, 3], hidden_sizes=[192, 384, 768, 1536]),
}


class _LayerNorm2d(nn.LayerNorm):
    """LayerNorm over channels for NCHW maps (as ConvNeXt detectors put on each output stage)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class DINOv3ConvNeXt(nn.Module):
    """DINOv3 ConvNeXt backbone (distilled from DINOv3 ViT-7B). Natively multi-scale.

    Args:
        weights (str): short name in DINOV3_CONVNEXT_WEIGHTS, a Hugging Face repo id, or a local dir.
        out_stages (list[int]): ConvNeXt stages to return (0-3 = stride 4, 8, 16, 32). Default P3-P5.
        pretrained (bool): load pretrained weights; False builds a randomly initialised ConvNeXt.

    Input:  images in [0, 1] RGB, (B, 3, H, W).
    Output: list of maps, e.g. ConvNeXt-T: [192 ch @ /8, 384 ch @ /16, 768 ch @ /32].
            No feature pyramid adapter needed - wire them straight to the YOLO neck with Index layers.
    """

    def __init__(self, weights: str = "convnext_tiny", out_stages=(1, 2, 3), pretrained: bool = True):
        super().__init__()
        from transformers import DINOv3ConvNextConfig, DINOv3ConvNextModel

        if pretrained:
            net = DINOv3ConvNextModel.from_pretrained(DINOV3_CONVNEXT_WEIGHTS.get(weights, weights))
        else:
            net = DINOv3ConvNextModel(DINOv3ConvNextConfig(**_CONVNEXT_CFG[weights]))
        # Keep only the conv stages; the pooling / final norm are for image-level features.
        self.stages = net.model.stages
        self.out_stages = sorted(out_stages)
        widths = net.config.hidden_sizes
        self.out_channels = [widths[i] for i in self.out_stages]
        self.norms = nn.ModuleList(_LayerNorm2d(c, eps=1e-6) for c in self.out_channels)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        # Stages are run by hand (not via the Hugging Face forward) so no unpicklable output-capturing
        # hooks get installed - same reason as in DINOv3.forward.
        x = (x - self.mean.to(x.dtype)) / self.std.to(x.dtype)
        outs = []
        for i, stage in enumerate(self.stages):
            x = stage(x)
            if i in self.out_stages:
                outs.append(self.norms[len(outs)](x))
            if i == self.out_stages[-1]:
                break
        return outs


def _match(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Resize x to ref's spatial size if they differ (odd input sizes, padding)."""
    if x.shape[-2:] != ref.shape[-2:]:
        x = F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)
    return x


class DetailStem(nn.Module):
    """Small CNN that sees the full-resolution image: ResNet-18 up to layer3.

    Gives real (not upsampled) stride-8 detail for small vehicles, which a stride-16 ViT can't provide.

    Output: (c3: 128 ch @ stride 8, c4: 256 ch @ stride 16). About 2.8M parameters.
    """

    def __init__(self, pretrained: bool = True):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        try:
            r = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        except Exception as e:  # no internet / blocked download -> train the stem from scratch
            print(f"DetailStem: ImageNet ResNet-18 weights unavailable ({e}); using random init")
            r = resnet18(weights=None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1)  # stride 4, 64 ch
        self.layer2 = r.layer2  # stride 8, 128 ch
        self.layer3 = r.layer3  # stride 16, 256 ch
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor):
        x = (x - self.mean.to(x.dtype)) / self.std.to(x.dtype)
        c3 = self.layer2(self.stem(x))
        c4 = self.layer3(c3)
        return c3, c4


class DetailFeaturePyramid(nn.Module):
    """SimpleFeaturePyramid + a CNN detail branch (a light take on ViT-Adapter's "spatial prior").

    P3 (stride 8)  = upsampled shallow ViT map  ++ CNN stride-8 map   -> fused   (small objects)
    P4 (stride 16) = middle ViT map             ++ CNN stride-16 map  -> fused
    P5 (stride 32) = downsampled deep ViT map                         (large objects; ViT semantics)

    Args:
        c_in (int): ViT hidden size (384 ViT-S, 768 ViT-B, 1024 ViT-L).
        c_out (list[int]): output channels for [P3, P4, P5].
        pretrained_stem (bool): start the CNN branch from ImageNet ResNet-18 weights.

    Input:  [shallow, middle, deep, image] from DINOv3(..., return_image=True).
    Output: [P3, P4, P5], same as SimpleFeaturePyramid, so the YOLO26 neck/head need no changes.
    """

    def __init__(self, c_in: int, c_out=(256, 512, 512), pretrained_stem: bool = True):
        super().__init__()
        c3, c4, c5 = c_out
        self.detail = DetailStem(pretrained_stem)
        self.vit_p3 = nn.Sequential(  # 2x upsample of the shallow ViT map, as in SimpleFeaturePyramid
            nn.ConvTranspose2d(c_in, c_in // 2, 2, 2),
            nn.BatchNorm2d(c_in // 2),
            nn.SiLU(inplace=True),
        )
        self.p3 = nn.Sequential(_ConvBNAct(c_in // 2 + 128, c3, 1), _ConvBNAct(c3, c3, 3), _ConvBNAct(c3, c3, 3))
        self.p4 = nn.Sequential(_ConvBNAct(c_in + 256, c4, 1), _ConvBNAct(c4, c4, 3))
        self.p5 = nn.Sequential(_ConvBNAct(c_in, c5, 3, 2), _ConvBNAct(c5, c5, 3))  # 2x downsample

    def forward(self, feats: list[torch.Tensor]) -> list[torch.Tensor]:
        if len(feats) != 4:
            raise ValueError("DetailFeaturePyramid needs the image: set the DINOv3 layer's 4th arg "
                             "(return_image) to True in the model yaml")
        f_shallow, f_mid, f_deep, image = feats
        d3, d4 = self.detail(image)
        v3 = self.vit_p3(f_shallow)
        p3 = self.p3(torch.cat([v3, _match(d3, v3)], 1))
        p4 = self.p4(torch.cat([f_mid, _match(d4, f_mid)], 1))
        p5 = self.p5(f_deep)
        return [p3, p4, p5]


def register():
    """Make the layers visible to Ultralytics' YAML parser (it resolves names via tasks.globals())."""
    import ultralytics.nn.tasks as tasks

    tasks.DINOv3 = DINOv3
    tasks.SimpleFeaturePyramid = SimpleFeaturePyramid
    tasks.DetailFeaturePyramid = DetailFeaturePyramid
    tasks.DINOv3ConvNeXt = DINOv3ConvNeXt


def make_trainer(backbone_lr_mult: float = 0.1):
    """Return a DetectionTrainer subclass that trains the ViT (model.0) at lr * backbone_lr_mult.

    A low LR for the pretrained ViT keeps its features from being wrecked by the randomly initialised
    neck/head early in training. Use with: model.train(trainer=make_trainer(0.1), ...).
    """
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.utils import LOGGER
    from ultralytics.utils.torch_utils import unwrap_model

    class DINOv3Trainer(DetectionTrainer):
        def build_optimizer(self, model, *args, **kwargs):
            opt = super().build_optimizer(model, *args, **kwargs)
            if backbone_lr_mult == 1.0:
                return opt
            vit_ids = {id(p) for p in unwrap_model(model).model[0].parameters()}
            groups = []
            for g in opt.param_groups:
                base = {k: v for k, v in g.items() if k != "params"}
                rest = [p for p in g["params"] if id(p) not in vit_ids]
                vit = [p for p in g["params"] if id(p) in vit_ids]
                if rest:
                    groups.append({**base, "params": rest})
                if vit:
                    groups.append({**base, "params": vit, "lr": base["lr"] * backbone_lr_mult})
            opt.param_groups.clear()
            for g in groups:
                opt.add_param_group(g)
            LOGGER.info(f"DINOv3 backbone LR multiplier: {backbone_lr_mult} ({len(vit_ids)} ViT tensors)")
            return opt

    return DINOv3Trainer


register()
