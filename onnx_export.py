# Copyright 2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

"""Export an RVM `.pt` checkpoint to ONNX with a runtime `downsample_ratio` and dynamic batch, height and width.

Examples:
    python onnx_export.py --weights weights/rvm_mobilenetv3.pt --simplify
    python onnx_export.py --weights weights/rvm_resnet50.pt --simplify
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
from torch import Tensor

from models import load_model
from models.rvm import RVM, downsample

_trace_downsample = torch.jit.script_if_tracing(downsample)


class _ONNXDownsample(torch.autograd.Function):
    """Keep the scale as a runtime input and match the official ONNX sampling grid."""

    @staticmethod
    def forward(ctx, x: Tensor, ratio: Tensor) -> Tensor:
        return _trace_downsample(x, ratio)

    @staticmethod
    def symbolic(g, x, ratio):
        prefix = g.op('Constant', value_t=torch.ones(2, dtype=torch.float32))
        scales = g.op('Concat', prefix, ratio, ratio, axis_i=0)
        # pytorch_half_pixel samples the first pixel when a scaled side has length one.
        return g.op(
            'Resize',
            x,
            g.op('Constant', value_t=torch.empty(0, dtype=torch.float32)),
            scales,
            mode_s='linear',
            coordinate_transformation_mode_s='pytorch_half_pixel',
        )


class _ExportWrapper(torch.nn.Module):
    """Keep the guided filter in the graph even when the runtime scale is one."""

    def __init__(self, model: RVM) -> None:
        super().__init__()
        self.model = model

    def forward(
        self, src: Tensor, r1: Tensor, r2: Tensor, r3: Tensor, r4: Tensor, downsample_ratio: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        src_sm = _ONNXDownsample.apply(src, downsample_ratio)
        return self.model.forward_core(src, src_sm, r1, r2, r3, r4)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Export RVM PyTorch checkpoint to ONNX')
    parser.add_argument('--weights', default='weights/rvm_mobilenetv3.pt', help='path to .pt checkpoint')
    parser.add_argument(
        '--output',
        default=None,
        help='output .onnx file (default: --weights with .onnx suffix)',
    )
    parser.add_argument('--opset', type=int, default=17, help='ONNX opset version')
    parser.add_argument('--simplify', action='store_true', help='run onnxsim on the exported file')
    return parser.parse_args()


def export(model: RVM, output: str, opset: int) -> None:
    """Write `model` to `output` with the official I/O names.

    Inputs are `src` (B, 3, H, W) in [0, 1], the recurrent states `r1i`..`r4i` (zeros of shape
    (1, 1, 1, 1) on the first frame) and `downsample_ratio` (1,). Outputs are `fgr`, `pha` and the
    updated states `r1o`..`r4o`.
    """
    src = torch.randn(1, 3, 288, 512)
    rec = (torch.zeros(1, 1, 1, 1),) * 4
    downsample_ratio = torch.tensor([0.5])

    spatial = {0: 'batch_size', 2: 'height', 3: 'width'}
    dynamic_axes = {'src': spatial, 'fgr': spatial, 'pha': spatial}
    for i in range(1, 5):
        # Each level has its own resolution. Initial states can be (1, 1, 1, 1) even for a larger batch.
        dynamic_axes[f'r{i}i'] = {0: 'state_batch', 1: f'r{i}i_channels', 2: f'r{i}i_height', 3: f'r{i}i_width'}
        dynamic_axes[f'r{i}o'] = {0: 'batch_size', 2: f'r{i}o_height', 3: f'r{i}o_width'}

    # The TorchScript exporter uses _ONNXDownsample.symbolic to keep the resize scale dynamic.
    torch.onnx.export(
        _ExportWrapper(model).eval(),
        (src, *rec, downsample_ratio),
        output,
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=['src', 'r1i', 'r2i', 'r3i', 'r4i', 'downsample_ratio'],
        output_names=['fgr', 'pha', 'r1o', 'r2o', 'r3o', 'r4o'],
        dynamic_axes=dynamic_axes,
        dynamo=False,
    )


def simplify(path: str) -> None:
    """Simplify the ONNX file at `path` in place with onnxsim."""
    import onnx
    import onnxsim

    model, ok = onnxsim.simplify(onnx.load(path))
    if not ok:
        raise RuntimeError(f'onnxsim failed for {path}')
    onnx.save(model, path)


def main() -> None:
    args = parse_args()
    output = args.output or str(Path(args.weights).with_suffix('.onnx'))
    os.makedirs(os.path.dirname(output) or '.', exist_ok=True)

    print(f'Loading PyTorch model: {args.weights}')
    model = load_model(args.weights)

    print(f'Exporting {model.variant} to ONNX (opset {args.opset}): {output}')
    export(model, output, args.opset)

    if args.simplify:
        print('Simplifying with onnxsim')
        simplify(output)

    size_mb = os.path.getsize(output) / (1024 * 1024)
    print(f'Done. {output} ({size_mb:.1f} MiB)')


if __name__ == '__main__':
    main()
