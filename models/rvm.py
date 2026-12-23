# Copyright 2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo
#
# Architecture ported from RobustVideoMatting (GPL-3.0):
#   https://github.com/PeterL1n/RobustVideoMatting/tree/master/model

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .backbones import mobilenet_v3_large, resnet50

__all__ = ['RVM']

VARIANTS = ('mobilenetv3', 'resnet50')


class MobileNetV3LargeEncoder(nn.Module):
    """MobileNetV3-Large with a dilated last stage, returns 1/2, 1/4, 1/8 and 1/16 features."""

    def __init__(self) -> None:
        super().__init__()
        # Only the convolutional part, RVM has no use for the ImageNet classifier
        self.features = mobilenet_v3_large(dilated=True).features
        # ImageNet normalisation is part of the model, the input stays in [0, 1].
        # Non-persistent buffers follow .to() and .half() but stay out of the checkpoint
        self.register_buffer(
            'mean',
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            'std',
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
            persistent=False,
        )

    def forward(self, x: Tensor) -> list[Tensor]:
        x = (x - self.mean) / self.std

        # Outputs of the blocks at 1/2, 1/4, 1/8 and 1/16 of the input
        features = []
        for idx, layer in enumerate(self.features):
            x = layer(x)
            if idx in (1, 3, 6, 16):
                features.append(x)
        return features


class ResNet50Encoder(nn.Module):
    """ResNet50 with a dilated last stage, returns 1/2, 1/4, 1/8 and 1/16 features."""

    def __init__(self) -> None:
        super().__init__()
        resnet = resnet50(replace_stride_with_dilation=[False, False, True])
        # Stem and the four stages, RVM has no use for the ImageNet classifier
        self.conv1, self.bn1, self.relu, self.maxpool = (
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,
        )
        self.layer1, self.layer2, self.layer3, self.layer4 = (
            resnet.layer1,
            resnet.layer2,
            resnet.layer3,
            resnet.layer4,
        )

    def forward(self, x: Tensor) -> list[Tensor]:
        # The official ResNet50 variant was trained without input normalisation
        x = self.relu(self.bn1(self.conv1(x)))
        f1 = x
        x = self.layer1(self.maxpool(x))
        f2 = x
        x = self.layer2(x)
        f3 = x
        f4 = self.layer4(self.layer3(x))
        return [f1, f2, f3, f4]


class LRASPP(nn.Module):
    """Lite R-ASPP head: a 1x1 conv branch gated by a global-pooling branch."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.aspp1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.aspp2 = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.aspp1(x) * self.aspp2(x)


class ConvGRU(nn.Module):
    """Convolutional GRU cell, the recurrent memory of the decoder."""

    def __init__(self, channels: int, kernel_size: int = 3, padding: int = 1) -> None:
        super().__init__()
        self.channels = channels
        self.ih = nn.Sequential(
            nn.Conv2d(channels * 2, channels * 2, kernel_size, padding=padding),
            nn.Sigmoid(),
        )
        self.hh = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size, padding=padding),
            nn.Tanh(),
        )

    def forward(self, x: Tensor, h: Tensor | None) -> tuple[Tensor, Tensor]:
        if h is None:
            h = torch.zeros_like(x)
        else:
            # Lets a (1, 1, 1, 1) zero tensor act as the initial state, which is what the ONNX model takes
            h = h.expand_as(x)

        r, z = self.ih(torch.cat([x, h], dim=1)).split(self.channels, dim=1)
        c = self.hh(torch.cat([x, r * h], dim=1))
        h = (1 - z) * h + z * c
        return h, h


def crop_to_match(x: Tensor, ref: Tensor) -> Tensor:
    """Crop `x` to the spatial size of `ref` (upsampling overshoots on odd sizes)."""
    return x[:, :, : ref.size(2), : ref.size(3)]


def downsample(x: Tensor, ratio: float | Tensor) -> Tensor:
    """Use the supplied scale for sampling even when the output dimensions round down."""
    scale = float(ratio) if isinstance(ratio, Tensor) else ratio
    return F.interpolate(x, scale_factor=scale, mode='bilinear', align_corners=False, recompute_scale_factor=False)


class BottleneckBlock(nn.Module):
    """Runs a ConvGRU on half of the 1/16 features and passes the other half through."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels
        self.gru = ConvGRU(channels // 2)

    def forward(self, x: Tensor, r: Tensor | None) -> tuple[Tensor, Tensor]:
        a, b = x.split(self.channels // 2, dim=1)
        b, r = self.gru(b, r)
        x = torch.cat([a, b], dim=1)
        return x, r


class UpsamplingBlock(nn.Module):
    """Upsamples 2x, fuses the encoder skip and the downscaled source, then applies a half-channel ConvGRU."""

    def __init__(self, in_channels: int, skip_channels: int, src_channels: int, out_channels: int) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.conv = nn.Sequential(
            nn.Conv2d(
                in_channels + skip_channels + src_channels,
                out_channels,
                3,
                1,
                1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.gru = ConvGRU(out_channels // 2)

    def forward(self, x: Tensor, f: Tensor, s: Tensor, r: Tensor | None) -> tuple[Tensor, Tensor]:
        x = self.upsample(x)
        x = crop_to_match(x, s)
        x = torch.cat([x, f, s], dim=1)
        x = self.conv(x)
        a, b = x.split(self.out_channels // 2, dim=1)
        b, r = self.gru(b, r)
        x = torch.cat([a, b], dim=1)
        return x, r


class OutputBlock(nn.Module):
    """Upsamples 2x to the working resolution and fuses the source frame."""

    def __init__(self, in_channels: int, src_channels: int, out_channels: int) -> None:
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels + src_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: Tensor, s: Tensor) -> Tensor:
        x = self.upsample(x)
        x = crop_to_match(x, s)
        x = torch.cat([x, s], dim=1)
        return self.conv(x)


class RecurrentDecoder(nn.Module):
    """Decodes the encoder features back to the working resolution, carrying four recurrent states."""

    def __init__(self, feature_channels: list[int], decoder_channels: list[int]) -> None:
        super().__init__()
        self.avgpool = nn.AvgPool2d(2, 2, count_include_pad=False, ceil_mode=True)
        self.decode4 = BottleneckBlock(feature_channels[3])
        self.decode3 = UpsamplingBlock(feature_channels[3], feature_channels[2], 3, decoder_channels[0])
        self.decode2 = UpsamplingBlock(decoder_channels[0], feature_channels[1], 3, decoder_channels[1])
        self.decode1 = UpsamplingBlock(decoder_channels[1], feature_channels[0], 3, decoder_channels[2])
        self.decode0 = OutputBlock(decoder_channels[2], 3, decoder_channels[3])

    def forward(
        self,
        s0: Tensor,
        f1: Tensor,
        f2: Tensor,
        f3: Tensor,
        f4: Tensor,
        r1: Tensor | None,
        r2: Tensor | None,
        r3: Tensor | None,
        r4: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        s1 = self.avgpool(s0)
        s2 = self.avgpool(s1)
        s3 = self.avgpool(s2)
        x4, r4 = self.decode4(f4, r4)
        x3, r3 = self.decode3(x4, f3, s3, r3)
        x2, r2 = self.decode2(x3, f2, s2, r2)
        x1, r1 = self.decode1(x2, f1, s1, r1)
        x0 = self.decode0(x1, s0)
        return x0, r1, r2, r3, r4


class Projection(nn.Module):
    """1x1 conv output head (a module of its own so the checkpoint keys match)."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(x)


class DeepGuidedFilterRefiner(nn.Module):
    """Upsamples the low-resolution prediction to the source resolution.

    Adopted from https://github.com/wuhuikai/DeepGuidedFilter
    """

    def __init__(self, hid_channels: int = 16) -> None:
        super().__init__()
        self.box_filter = nn.Conv2d(4, 4, kernel_size=3, padding=1, bias=False, groups=4)
        nn.init.constant_(self.box_filter.weight, 1 / 9)
        self.conv = nn.Sequential(
            nn.Conv2d(4 * 2 + hid_channels, hid_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(hid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hid_channels, hid_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(hid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hid_channels, 4, kernel_size=1, bias=True),
        )

    def forward(
        self,
        fine_src: Tensor,
        base_src: Tensor,
        base_fgr: Tensor,
        base_pha: Tensor,
        base_hid: Tensor,
    ) -> tuple[Tensor, Tensor]:
        fine_x = torch.cat([fine_src, fine_src.mean(1, keepdim=True)], dim=1)
        base_x = torch.cat([base_src, base_src.mean(1, keepdim=True)], dim=1)
        base_y = torch.cat([base_fgr, base_pha], dim=1)

        mean_x = self.box_filter(base_x)
        mean_y = self.box_filter(base_y)
        cov_xy = self.box_filter(base_x * base_y) - mean_x * mean_y
        var_x = self.box_filter(base_x * base_x) - mean_x * mean_x

        A = self.conv(torch.cat([cov_xy, var_x, base_hid], dim=1))
        b = mean_y - A * mean_x

        size = fine_src.shape[2:]
        A = F.interpolate(A, size, mode='bilinear', align_corners=False)
        b = F.interpolate(b, size, mode='bilinear', align_corners=False)

        out = A * fine_x + b
        fgr, pha = out.split([3, 1], dim=1)
        return fgr, pha


class RVM(nn.Module):
    """Robust Video Matting network (single-frame forward with recurrent states).

    Args:
        variant: Backbone, `'mobilenetv3'` or `'resnet50'`.
    """

    def __init__(self, variant: str = 'mobilenetv3') -> None:
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant '{variant}', expected one of {VARIANTS}")
        self.variant = variant

        if variant == 'mobilenetv3':
            self.backbone = MobileNetV3LargeEncoder()
            self.aspp = LRASPP(960, 128)
            self.decoder = RecurrentDecoder([16, 24, 40, 128], [80, 40, 32, 16])
        else:
            self.backbone = ResNet50Encoder()
            self.aspp = LRASPP(2048, 256)
            self.decoder = RecurrentDecoder([64, 256, 512, 256], [128, 64, 32, 16])

        self.project_mat = Projection(16, 4)
        # Segmentation head is training-only, kept so the official checkpoints load strictly
        self.project_seg = Projection(16, 1)
        self.refiner = DeepGuidedFilterRefiner()

    def forward(
        self,
        src: Tensor,
        r1: Tensor | None = None,
        r2: Tensor | None = None,
        r3: Tensor | None = None,
        r4: Tensor | None = None,
        downsample_ratio: float | Tensor = 1.0,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Matte one frame.

        Args:
            src: RGB frame of shape `(B, 3, H, W)` in `[0, 1]`.
            r1, r2, r3, r4: Recurrent states from the previous frame, `None` on the first frame.
            downsample_ratio: Scale of the internal low-resolution pass, in `(0, 1]`.

        Returns:
            `(fgr, pha, r1, r2, r3, r4)` where `fgr` is `(B, 3, H, W)` and `pha` is
            `(B, 1, H, W)`, both in `[0, 1]`.
        """
        src_sm = downsample(src, downsample_ratio) if downsample_ratio != 1 else None
        return self.forward_core(src, src_sm, r1, r2, r3, r4)

    def forward_core(
        self,
        src: Tensor,
        src_sm: Tensor | None,
        r1: Tensor | None,
        r2: Tensor | None,
        r3: Tensor | None,
        r4: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Run on the working frame and refine against the original, or skip refinement when src_sm is None."""
        x = src if src_sm is None else src_sm
        f1, f2, f3, f4 = self.backbone(x)
        f4 = self.aspp(f4)
        hid, r1, r2, r3, r4 = self.decoder(x, f1, f2, f3, f4, r1, r2, r3, r4)

        fgr_residual, pha = self.project_mat(hid).split([3, 1], dim=1)
        if src_sm is not None:
            fgr_residual, pha = self.refiner(src, src_sm, fgr_residual, pha, hid)
        fgr = (fgr_residual + src).clamp(0.0, 1.0)
        pha = pha.clamp(0.0, 1.0)
        return fgr, pha, r1, r2, r3, r4
