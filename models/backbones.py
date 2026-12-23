# Copyright 2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

__all__ = ['MobileNetV3', 'ResNet', 'mobilenet_v3_large', 'resnet50']


def make_divisible(value: float, divisor: int = 8) -> int:
    """Round `value` to the nearest multiple of `divisor`, never more than 10% below it."""
    rounded = max(divisor, int(value + divisor / 2) // divisor * divisor)
    if rounded < 0.9 * value:
        rounded += divisor
    return rounded


class ConvBNActivation(nn.Sequential):
    """Conv2d, BatchNorm2d and an optional activation."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        groups: int = 1,
        dilation: int = 1,
        activation: type[nn.Module] | None = nn.Hardswish,
    ) -> None:
        padding = (kernel_size - 1) // 2 * dilation
        layers: list[nn.Module] = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride,
                padding,
                dilation=dilation,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels, eps=0.001, momentum=0.01),
        ]
        if activation is not None:
            layers.append(activation(inplace=True))
        super().__init__(*layers)


class SqueezeExcitation(nn.Module):
    """Channel attention: global pool, two 1x1 convs and a hard-sigmoid gate."""

    def __init__(self, channels: int, squeeze_channels: int) -> None:
        super().__init__()
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, squeeze_channels, 1)
        self.fc2 = nn.Conv2d(squeeze_channels, channels, 1)
        self.activation = nn.ReLU()
        self.scale_activation = nn.Hardsigmoid()

    def forward(self, x: Tensor) -> Tensor:
        scale = self.scale_activation(self.fc2(self.activation(self.fc1(self.avgpool(x)))))
        return scale * x


class InvertedResidual(nn.Module):
    """MobileNetV3 block: 1x1 expand, depthwise conv, optional squeeze-excitation, 1x1 project."""

    def __init__(
        self,
        in_channels: int,
        kernel_size: int,
        expanded_channels: int,
        out_channels: int,
        use_se: bool,
        activation: str,
        stride: int,
        dilation: int,
    ) -> None:
        super().__init__()
        act = nn.Hardswish if activation == 'HS' else nn.ReLU
        self.use_res_connect = stride == 1 and in_channels == out_channels

        layers: list[nn.Module] = []
        if expanded_channels != in_channels:
            layers.append(ConvBNActivation(in_channels, expanded_channels, 1, activation=act))
        # A dilated block keeps the resolution, its stride becomes dilation
        layers.append(
            ConvBNActivation(
                expanded_channels,
                expanded_channels,
                kernel_size,
                stride=1 if dilation > 1 else stride,
                groups=expanded_channels,
                dilation=dilation,
                activation=act,
            )
        )
        if use_se:
            layers.append(SqueezeExcitation(expanded_channels, make_divisible(expanded_channels // 4)))
        layers.append(ConvBNActivation(expanded_channels, out_channels, 1, activation=None))
        self.block = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        out = self.block(x)
        return x + out if self.use_res_connect else out


class MobileNetV3(nn.Module):
    """MobileNetV3 built from a list of block settings, with torchvision's layer names.

    Args:
        inverted_residual_setting: One tuple per block: `(in_channels, kernel_size, expanded_channels,
            out_channels, use_se, activation, stride, dilation)`, activation `"RE"` or `"HS"`.
        last_channel: Width of the hidden classifier layer.
        num_classes: Number of output classes.
        dropout: Dropout before the last classifier layer.
    """

    def __init__(
        self,
        inverted_residual_setting: list[tuple],
        last_channel: int,
        num_classes: int = 1000,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        first_channels = inverted_residual_setting[0][0]
        lastconv_in = inverted_residual_setting[-1][3]
        lastconv_out = 6 * lastconv_in

        layers: list[nn.Module] = [ConvBNActivation(3, first_channels, 3, stride=2)]
        layers += [InvertedResidual(*setting) for setting in inverted_residual_setting]
        layers.append(ConvBNActivation(lastconv_in, lastconv_out, 1))
        self.features = nn.Sequential(*layers)

        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Linear(lastconv_out, last_channel),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(last_channel, num_classes),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.features(x)
        x = torch.flatten(self.avgpool(x), 1)
        return self.classifier(x)


def mobilenet_v3_large(dilated: bool = False, **kwargs: Any) -> MobileNetV3:
    """MobileNetV3-Large.

    Args:
        dilated: Use dilation instead of stride in the last stage, so features stay at 1/16 of the input.
        **kwargs: Passed to `MobileNetV3`.
    """
    dilation = 2 if dilated else 1
    setting = [
        # in, kernel, expanded, out, use_se, activation, stride, dilation
        (16, 3, 16, 16, False, 'RE', 1, 1),
        (16, 3, 64, 24, False, 'RE', 2, 1),  # C1
        (24, 3, 72, 24, False, 'RE', 1, 1),
        (24, 5, 72, 40, True, 'RE', 2, 1),  # C2
        (40, 5, 120, 40, True, 'RE', 1, 1),
        (40, 5, 120, 40, True, 'RE', 1, 1),
        (40, 3, 240, 80, False, 'HS', 2, 1),  # C3
        (80, 3, 200, 80, False, 'HS', 1, 1),
        (80, 3, 184, 80, False, 'HS', 1, 1),
        (80, 3, 184, 80, False, 'HS', 1, 1),
        (80, 3, 480, 112, True, 'HS', 1, 1),
        (112, 3, 672, 112, True, 'HS', 1, 1),
        (112, 5, 672, 160, True, 'HS', 2, dilation),  # C4
        (160, 5, 960, 160, True, 'HS', 1, dilation),
        (160, 5, 960, 160, True, 'HS', 1, dilation),
    ]
    return MobileNetV3(setting, last_channel=1280, **kwargs)


class Bottleneck(nn.Module):
    """ResNet bottleneck block: 1x1 reduce, 3x3 conv, 1x1 expand by 4, plus the shortcut."""

    expansion = 4

    def __init__(
        self,
        in_channels: int,
        channels: int,
        stride: int = 1,
        downsample: nn.Module | None = None,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        out_channels = channels * self.expansion
        self.conv1 = nn.Conv2d(in_channels, channels, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(
            channels,
            channels,
            3,
            stride,
            padding=dilation,
            dilation=dilation,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(channels)
        self.conv3 = nn.Conv2d(channels, out_channels, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x: Tensor) -> Tensor:
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return self.relu(out + identity)


class ResNet(nn.Module):
    """ResNet with bottleneck blocks and torchvision's layer names.

    Args:
        layers: Number of blocks in each of the four stages.
        num_classes: Number of output classes.
        replace_stride_with_dilation: For stages 2 to 4, use dilation instead of stride.
    """

    def __init__(
        self,
        layers: list[int],
        num_classes: int = 1000,
        replace_stride_with_dilation: list[bool] | None = None,
    ) -> None:
        super().__init__()
        dilate = replace_stride_with_dilation or [False, False, False]
        self.in_channels = 64
        self.dilation = 1
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = self._make_layer(64, layers[0])
        self.layer2 = self._make_layer(128, layers[1], stride=2, dilate=dilate[0])
        self.layer3 = self._make_layer(256, layers[2], stride=2, dilate=dilate[1])
        self.layer4 = self._make_layer(512, layers[3], stride=2, dilate=dilate[2])
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512 * Bottleneck.expansion, num_classes)

    def _make_layer(self, channels: int, blocks: int, stride: int = 1, dilate: bool = False) -> nn.Sequential:
        previous_dilation = self.dilation
        if dilate:
            # Keep the resolution and widen the receptive field instead
            self.dilation *= stride
            stride = 1
        out_channels = channels * Bottleneck.expansion
        downsample = None
        if stride != 1 or self.in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        layers = [Bottleneck(self.in_channels, channels, stride, downsample, previous_dilation)]
        self.in_channels = out_channels
        layers += [Bottleneck(out_channels, channels, dilation=self.dilation) for _ in range(1, blocks)]
        return nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        x = torch.flatten(self.avgpool(x), 1)
        return self.fc(x)


def resnet50(**kwargs: Any) -> ResNet:
    """ResNet-50.

    Args:
        **kwargs: Passed to `ResNet`.
    """
    return ResNet([3, 4, 6, 3], **kwargs)
