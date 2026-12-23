# RVM: Robust Video Matting in PyTorch and ONNX

[![Downloads](https://img.shields.io/github/downloads/yakhyo/robust-video-matting/total?label=Downloads)](https://github.com/yakhyo/robust-video-matting/releases)
[![GitHub Repo stars](https://img.shields.io/github/stars/yakhyo/robust-video-matting?label=Stars)](https://github.com/yakhyo/robust-video-matting/stargazers)
[![License](https://img.shields.io/badge/License-GPL%203.0-blue.svg)](LICENSE)

> [!TIP]
> The models and functionality in this repository are **integrated into [UniFace](https://github.com/yakhyo/uniface)**, a unified face analysis library for Python.<br>
> [![PyPI Version](https://img.shields.io/pypi/v/uniface.svg)](https://pypi.org/project/uniface/) [![GitHub Stars](https://img.shields.io/github/stars/yakhyo/uniface)](https://github.com/yakhyo/uniface/stargazers)

PyTorch and ONNX Runtime inference for [Robust High-Resolution Video Matting with Temporal Guidance](https://arxiv.org/abs/2108.11515) (WACV 2022). Works on videos, webcam feeds and images.

<p align="center">
  <img src="assets/demo.avif" width="100%" alt="Two input clips next to their RVM composites on a green background">
</p>

RVM uses the previous frames, so the matte stays stable over time. Clips from [Mixkit](https://mixkit.co).

### RVM vs MODNet

<p align="center">
  <img src="assets/compare.avif" width="100%" alt="MODNet and RVM composites of the same two clips">
</p>

RVM is steadier on video. For single photos, [MODNet](https://github.com/yakhyo/modnet) gives cleaner hair.

## Models

| Model           | Backbone          | Params | PyTorch                                                                                         | ONNX                                                                                                |
| --------------- | ----------------- | ------ | ----------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| RVM MobileNetV3 | MobileNetV3-Large | 3.7M   | [pt](https://github.com/yakhyo/robust-video-matting/releases/download/weights/rvm_mobilenetv3.pt) | [onnx](https://github.com/yakhyo/robust-video-matting/releases/download/weights/rvm_mobilenetv3.onnx) |
| RVM ResNet50    | ResNet50          | 26.9M  | [pt](https://github.com/yakhyo/robust-video-matting/releases/download/weights/rvm_resnet50.pt)    | [onnx](https://github.com/yakhyo/robust-video-matting/releases/download/weights/rvm_resnet50.onnx)    |

The weights are the [official](https://github.com/PeterL1n/RobustVideoMatting) checkpoints. MobileNetV3 is faster, ResNet50 is slightly more accurate.

## Installation

```bash
pip install -r requirements.txt
bash download.sh  # Download model weights
```

## Usage

### CLI

```bash
# PyTorch
python main.py --source assets/inputs/walking.mp4
python main.py --source video.mp4 --weights weights/rvm_resnet50.pt --background bg.jpg --output out.mp4
python main.py --source 0

# ONNX Runtime, no PyTorch needed
python onnx_inference.py --source assets/inputs/walking.mp4
python onnx_inference.py --source image.jpg --weights weights/rvm_resnet50.onnx --output results/
python onnx_inference.py --source 0
```

The background is green unless `--background` is set. Results are saved next to the input or to `--output`; a webcam feed is saved only with `--output`.

### Python API

```python
import cv2
from models import RVMONNX

model = RVMONNX('weights/rvm_mobilenetv3.onnx')
cap = cv2.VideoCapture('assets/inputs/walking.mp4')
while True:
    ok, frame = cap.read()
    if not ok:
        break
    fgr, alpha = model.predict(frame)  # BGR foreground, (H, W) float32 matte in [0, 1]

model.reset()  # before an unrelated video
```

## ONNX Export

```bash
python onnx_export.py --weights weights/rvm_mobilenetv3.pt --simplify
```

## Reference

- [RobustVideoMatting](https://github.com/PeterL1n/RobustVideoMatting), the original implementation and weights.

## License

[GPL-3.0](LICENSE)
