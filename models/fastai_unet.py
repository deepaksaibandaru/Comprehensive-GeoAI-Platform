"""Pure-PyTorch runner for Esri arcgis.learn UnetClassifier (FastAI DynamicUnet) checkpoints."""

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
from torchvision.models.resnet import BasicBlock, Bottleneck, ResNet


class _ConvLayer(nn.Module):
    """Conv2d + ReLU matching fastai conv_layer without BatchNorm."""

    def __init__(self, in_ch: int, out_ch: int, ks: int = 3) -> None:
        super().__init__()
        self.add_module("0", nn.Conv2d(in_ch, out_ch, kernel_size=ks, padding=ks // 2))
        self.add_module("1", nn.ReLU(inplace=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._modules["1"](self._modules["0"](x))


class _PixelShuffleICNR(nn.Module):
    """Sub-pixel upsampling matching fastai PixelShuffle_ICNR."""

    def __init__(self, in_ch: int, out_ch: int, scale: int = 2) -> None:
        super().__init__()
        self.conv = _ConvLayer(in_ch, out_ch * (scale ** 2), ks=1)
        self.shuf = nn.PixelShuffle(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.shuf(self.conv(x))


class _UnetBlock(nn.Module):
    """FastAI DynamicUnet decoder block pairing PixelShuffle upsample with encoder skip."""

    def __init__(
        self,
        up_in: int,
        up_out: int,
        skip_ch: int,
        conv1_in: int,
        conv1_out: int,
        conv2_in: int,
        conv2_out: int,
    ) -> None:
        super().__init__()
        self.shuf = _PixelShuffleICNR(up_in, up_out, scale=2)
        self.bn = nn.BatchNorm2d(skip_ch)
        self.relu = nn.ReLU(inplace=True)
        self.conv1 = _ConvLayer(conv1_in, conv1_out, ks=3)
        self.conv2 = _ConvLayer(conv2_in, conv2_out, ks=3)

    def forward(self, up_in: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        up_out = self.shuf(up_in)
        if up_out.shape[-2:] != skip.shape[-2:]:
            up_out = F.interpolate(up_out, size=skip.shape[-2:], mode="nearest")
        cat = self.relu(torch.cat([up_out, self.bn(skip)], dim=1))
        return self.conv2(self.conv1(cat))


class _ResBlock(nn.Module):
    """Residual 2-conv block matching fastai ResBlock (`layers.10.layers.*`)."""

    def __init__(self, in_ch: int, mid_ch: int, out_ch: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            _ConvLayer(in_ch, mid_ch, ks=3),
            _ConvLayer(mid_ch, out_ch, ks=3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.layers(x)


def _infer_resnet_encoder(state_dict: Dict[str, torch.Tensor]) -> Tuple[nn.Sequential, str]:
    """Build an offline torchvision ResNet trunk (`layers.0`) matching checkpoint shapes."""
    is_bottleneck = any(k.startswith("layers.0.4.0.conv3.") for k in state_dict)
    counts: List[int] = []
    for stage_idx in (4, 5, 6, 7):
        prefix = f"layers.0.{stage_idx}."
        block_ids = {
            int(k[len(prefix):].split(".", 1)[0])
            for k in state_dict
            if k.startswith(prefix) and k[len(prefix):].split(".", 1)[0].isdigit()
        }
        counts.append((max(block_ids) + 1) if block_ids else 2)

    if is_bottleneck:
        backbone_name = "resnet101" if counts[2] >= 20 else ("resnet152" if counts[2] >= 30 else "resnet50")
        block = Bottleneck
    else:
        backbone_name = "resnet34" if counts[2] >= 5 else "resnet18"
        block = BasicBlock

    resnet = ResNet(block, counts)
    encoder = nn.Sequential(
        resnet.conv1,    # layers.0.0 (H/2)
        resnet.bn1,      # layers.0.1
        resnet.relu,     # layers.0.2 -> skip for layers.7
        resnet.maxpool,  # layers.0.3
        resnet.layer1,   # layers.0.4 -> skip for layers.6
        resnet.layer2,   # layers.0.5 -> skip for layers.5
        resnet.layer3,   # layers.0.6 -> skip for layers.4
        resnet.layer4,   # layers.0.7
    )
    return encoder, backbone_name


class FastAIDynamicUNet(nn.Module):
    """Pure-PyTorch implementation of FastAI DynamicUnet (`layers.0`..`layers.11`)."""

    geoai_model_type = "unet"
    geoai_architecture = "FastAIDynamicUNet"

    def __init__(self, state_dict: Dict[str, torch.Tensor]) -> None:
        super().__init__()
        encoder, backbone_name = _infer_resnet_encoder(state_dict)
        self.backbone_name = backbone_name
        self.geoai_backbone = backbone_name

        c_enc = int(state_dict["layers.1.weight"].shape[0])
        mid1_w = state_dict["layers.3.0.0.weight"]
        mid2_w = state_dict["layers.3.1.0.weight"]

        unet_blocks = []
        for idx in (4, 5, 6, 7):
            shuf_w = state_dict[f"layers.{idx}.shuf.conv.0.weight"]
            bn_w = state_dict[f"layers.{idx}.bn.weight"]
            c1_w = state_dict[f"layers.{idx}.conv1.0.weight"]
            c2_w = state_dict[f"layers.{idx}.conv2.0.weight"]
            unet_blocks.append(
                _UnetBlock(
                    up_in=int(shuf_w.shape[1]),
                    up_out=int(shuf_w.shape[0] // 4),
                    skip_ch=int(bn_w.shape[0]),
                    conv1_in=int(c1_w.shape[1]),
                    conv1_out=int(c1_w.shape[0]),
                    conv2_in=int(c2_w.shape[1]),
                    conv2_out=int(c2_w.shape[0]),
                )
            )

        up_final_w = state_dict["layers.8.conv.0.weight"]
        res0_w = state_dict["layers.10.layers.0.0.weight"]
        res1_w = state_dict["layers.10.layers.1.0.weight"]
        head_w = state_dict["layers.11.0.weight"]
        self.num_classes = int(head_w.shape[0])

        self.layers = nn.ModuleDict(
            {
                "0": encoder,
                "1": nn.BatchNorm2d(c_enc),
                "2": nn.ReLU(inplace=True),
                "3": nn.Sequential(
                    _ConvLayer(int(mid1_w.shape[1]), int(mid1_w.shape[0]), ks=3),
                    _ConvLayer(int(mid2_w.shape[1]), int(mid2_w.shape[0]), ks=3),
                ),
                "4": unet_blocks[0],
                "5": unet_blocks[1],
                "6": unet_blocks[2],
                "7": unet_blocks[3],
                "8": _PixelShuffleICNR(int(up_final_w.shape[1]), int(up_final_w.shape[0] // 4), scale=2),
                "10": _ResBlock(int(res0_w.shape[1]), int(res0_w.shape[0]), int(res1_w.shape[0])),
                "11": nn.Sequential(nn.Conv2d(int(head_w.shape[1]), int(head_w.shape[0]), kernel_size=1)),
            }
        )

    @classmethod
    def from_state_dict(cls, state_dict: Dict[str, torch.Tensor]) -> "FastAIDynamicUNet":
        model = cls(state_dict)
        model.load_state_dict(state_dict, strict=True)
        return model

    def get_config(self) -> dict:
        return {
            "model_type": "unet",
            "architecture": "FastAIDynamicUNet",
            "backbone": self.backbone_name,
            "num_classes": self.num_classes,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        enc = self.layers["0"]
        x0 = enc[2](enc[1](enc[0](x)))  # H/2  (skip for layers.7)
        x1 = enc[4](enc[3](x0))         # H/4  (skip for layers.6)
        x2 = enc[5](x1)                 # H/8  (skip for layers.5)
        x3 = enc[6](x2)                 # H/16 (skip for layers.4)
        x4 = enc[7](x3)                 # H/32

        m = self.layers["3"](self.layers["2"](self.layers["1"](x4)))
        u4 = self.layers["4"](m, x3)
        u5 = self.layers["5"](u4, x2)
        u6 = self.layers["6"](u5, x1)
        u7 = self.layers["7"](u6, x0)
        u8 = self.layers["8"](u7)
        if u8.shape[-2:] != x.shape[-2:]:
            u8 = F.interpolate(u8, size=x.shape[-2:], mode="nearest")
        cat = torch.cat([u8, x], dim=1)
        return self.layers["11"](self.layers["10"](cat))
