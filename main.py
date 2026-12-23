# Copyright 2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

"""RVM PyTorch inference (image, video, or webcam).

Examples:
    python main.py --source assets/inputs/walking.mp4
    python main.py --source video.mp4 --weights weights/rvm_resnet50.pt --background bg.jpg --output out.mp4
    python main.py --source 0
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import torch

from models import auto_downsample_ratio, load_model, postprocess, preprocess

IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
VIDEO_EXTS = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}
GREEN = (0, 177, 64)  # BGR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='RVM video matting with PyTorch (image, video, or webcam).',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--source', required=True, help='image path, video path, or camera index (e.g. 0)')
    parser.add_argument('--weights', default='weights/rvm_mobilenetv3.pt', help='path to .pt checkpoint')
    parser.add_argument('--background', default=None, help='background image for compositing (default: green)')
    parser.add_argument('--output', default=None, help='output directory (image) or video path (video/webcam)')
    parser.add_argument('--downsample-ratio', type=float, default=None, help='in (0, 1], default: longer side to 512')
    parser.add_argument('--warmup', type=int, default=2, help='extra passes over a still image')
    return parser.parse_args()


def compose(fgr: np.ndarray, matte: np.ndarray, background: np.ndarray | None) -> np.ndarray:
    """Composite the foreground over `background` (resized to fit) or plain green, weighted by the matte."""
    h, w = fgr.shape[:2]
    if background is None:
        bg = np.full_like(fgr, GREEN)
    else:
        bg = cv2.resize(background, (w, h), interpolation=cv2.INTER_AREA)
    a = matte[:, :, None]
    return (fgr * a + bg * (1 - a)).round().astype(np.uint8)


def run_image(args: argparse.Namespace, predict: Callable, background: np.ndarray | None) -> None:
    src = Path(args.source)
    image = cv2.imread(str(src))
    if image is None:
        raise SystemExit(f'Could not read image: {src}')

    # The model is recurrent, so a still image is fed several times: the first pass runs with
    # empty states and misses fine hair, later passes refine it
    t0 = time.perf_counter()
    for _ in range(1 + args.warmup):
        fgr, matte = predict(image)
    print(f'Inference: {(time.perf_counter() - t0) * 1000:.1f} ms ({1 + args.warmup} passes)')

    alpha = (matte * 255).round().astype(np.uint8)
    rgba = cv2.cvtColor(fgr, cv2.COLOR_BGR2BGRA)
    rgba[:, :, 3] = alpha
    outputs = {'matte': alpha, 'green': compose(fgr, matte, None), 'rgba': rgba}
    if background is not None:
        outputs['bg'] = compose(fgr, matte, background)

    out_dir = Path(args.output) if args.output else src.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, result in outputs.items():
        out = out_dir / f'{src.stem}_{name}.png'
        cv2.imwrite(str(out), result)
        print(f'Saved: {out}')


def run_stream(args: argparse.Namespace, predict: Callable, background: np.ndarray | None, *, live: bool) -> None:
    cap = cv2.VideoCapture(int(args.source) if live else args.source)
    if not cap.isOpened():
        raise SystemExit(f'Could not open source: {args.source}')

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    # Video files always produce an output, webcams only if --output is set
    writer = None
    if args.output or not live:
        src = Path(args.source)
        out_path = Path(args.output) if args.output else src.with_name(f'{src.stem}_out.mp4')
        out_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
        if not writer.isOpened():
            raise SystemExit(f'Could not write video: {out_path}')

    window = 'RVM (q to quit)'
    frames, elapsed = 0, 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.perf_counter()
            fgr, matte = predict(frame)
            elapsed += time.perf_counter() - t0
            frames += 1

            frame = compose(fgr, matte, background)
            if live:
                cv2.imshow(window, frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            if writer is not None:
                writer.write(frame)
    finally:
        cap.release()
        if frames:
            print(f'Processed {frames} frames, {elapsed / frames * 1000:.0f} ms/frame')
        if writer is not None:
            writer.release()
            print(f'Saved: {out_path}')
        if live:
            cv2.destroyAllWindows()


def main() -> None:
    args = parse_args()
    if args.downsample_ratio is not None and not 0 < args.downsample_ratio <= 1:
        raise SystemExit(f'--downsample-ratio must be in (0, 1], got {args.downsample_ratio}')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_model(args.weights, device)
    print(f'Model: {args.weights} ({model.variant}, {device})')

    background = None
    if args.background:
        background = cv2.imread(args.background)
        if background is None:
            raise SystemExit(f'Could not read background: {args.background}')

    # Recurrent states carry temporal context from frame to frame
    rec = [None] * 4

    def predict(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        nonlocal rec
        ratio = args.downsample_ratio or auto_downsample_ratio(*image.shape[:2])
        src = torch.from_numpy(preprocess(image)).to(device)
        with torch.inference_mode():
            fgr, pha, *rec = model(src, *rec, downsample_ratio=ratio)
        return postprocess(fgr.cpu().numpy(), pha.cpu().numpy())

    suffix = Path(args.source).suffix.lower()
    if args.source.isdigit():
        run_stream(args, predict, background, live=True)
    elif suffix in VIDEO_EXTS:
        run_stream(args, predict, background, live=False)
    elif suffix in IMAGE_EXTS:
        run_image(args, predict, background)
    else:
        raise SystemExit(f'Unrecognized source: {args.source}. Expected camera index, image, or video.')


if __name__ == '__main__':
    main()
