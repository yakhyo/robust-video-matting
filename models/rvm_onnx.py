# Copyright 2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

from __future__ import annotations

import cv2
import numpy as np
import onnxruntime as ort

__all__ = ['RVMONNX', 'auto_downsample_ratio', 'postprocess', 'preprocess']


def auto_downsample_ratio(height: int, width: int) -> float:
    """Ratio that brings the longer side of the frame to 512 px (never upsamples)."""
    return min(512 / max(height, width), 1.0)


def preprocess(image: np.ndarray) -> np.ndarray:
    """Convert a BGR uint8 `(H, W, 3)` frame to an RGB `(1, 3, H, W)` float32 tensor in `[0, 1]`.

    The frame is not resized, the model downsamples internally via `downsample_ratio`.
    """
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    x = rgb.astype(np.float32) / 255.0
    return np.ascontiguousarray(x.transpose(2, 0, 1)[np.newaxis])


def postprocess(fgr: np.ndarray, pha: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert the `(1, 3, H, W)` foreground and `(1, 1, H, W)` matte outputs.

    Returns:
        The BGR uint8 foreground of shape `(H, W, 3)` and the float32 matte of shape `(H, W)`.
    """
    fgr = (fgr[0].transpose(1, 2, 0).astype(np.float32) * 255).round().astype(np.uint8)
    return cv2.cvtColor(fgr, cv2.COLOR_RGB2BGR), pha[0, 0].astype(np.float32)


class RVMONNX:
    """Robust Video Matting with ONNX Runtime.

    The model is recurrent: every call to `predict` updates four hidden states that
    carry temporal context to the next frame. Call `reset` between unrelated videos.

    Args:
        model_path: Path to the `.onnx` file.
        downsample_ratio: Scale of the internal low-resolution pass, in `(0, 1]`. Defaults to
            a ratio that brings the longer side of the frame to 512 px.
        providers: ONNX Runtime execution providers. Defaults to CUDA when available, else CPU.
    """

    def __init__(
        self,
        model_path: str,
        downsample_ratio: float | None = None,
        providers: list[str] | None = None,
    ) -> None:
        if downsample_ratio is not None and not 0 < downsample_ratio <= 1:
            raise ValueError(f'downsample_ratio must be in (0, 1], got {downsample_ratio}')
        self.downsample_ratio = downsample_ratio

        if providers is None:
            # CoreML returns wrong mattes for this model, so it is left out of the default
            available = ort.get_available_providers()
            providers = [p for p in ('CUDAExecutionProvider', 'CPUExecutionProvider') if p in available]
        self.session = ort.InferenceSession(model_path, providers=providers)

        # FP16 models take FP16 frames and states, downsample_ratio is always FP32
        self.dtype = np.float16 if 'float16' in self.session.get_inputs()[0].type else np.float32
        self.reset()

    def reset(self) -> None:
        """Clear the recurrent states."""
        self.rec = [np.zeros((1, 1, 1, 1), dtype=self.dtype) for _ in range(4)]
        self.frame_shape = None

    def predict(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Matte the next BGR frame.

        Args:
            image: BGR uint8 frame of shape `(H, W, 3)`.

        Returns:
            The predicted BGR uint8 foreground of shape `(H, W, 3)` and the float32 matte of
            shape `(H, W)` in `[0, 1]`.
        """
        # States are tied to the resolution they were computed at
        if image.shape[:2] != self.frame_shape:
            self.reset()
            self.frame_shape = image.shape[:2]

        ratio = self.downsample_ratio or auto_downsample_ratio(*image.shape[:2])
        fgr, pha, *self.rec = self.session.run(
            None,
            {
                'src': preprocess(image).astype(self.dtype),
                'r1i': self.rec[0],
                'r2i': self.rec[1],
                'r3i': self.rec[2],
                'r4i': self.rec[3],
                'downsample_ratio': np.array([ratio], dtype=np.float32),
            },
        )
        return postprocess(fgr, pha)
