# Copyright 2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

from __future__ import annotations

from typing import TYPE_CHECKING

from .rvm_onnx import RVMONNX, auto_downsample_ratio, postprocess, preprocess

if TYPE_CHECKING:
    from .rvm import RVM

__all__ = ['RVMONNX', 'auto_downsample_ratio', 'load_model', 'postprocess', 'preprocess']


def load_model(weights: str, device: str = 'cpu') -> RVM:
    """Build an `RVM` from the checkpoint at `weights`, picking the backbone from its keys.

    PyTorch is imported here, so the ONNX path above works without it.
    """
    import torch

    from .rvm import RVM

    state_dict = torch.load(weights, map_location=device, weights_only=True)
    variant = 'mobilenetv3' if 'backbone.features.0.0.weight' in state_dict else 'resnet50'
    model = RVM(variant)
    model.load_state_dict(state_dict)
    return model.to(device).eval()
