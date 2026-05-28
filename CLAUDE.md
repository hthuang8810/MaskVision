# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

MaskVision 智慧口罩检测系统 — a Streamlit web app for real-time face mask detection using YOLOv8/YOLOv11. The UI is entirely in Simplified Chinese.

## Commands

```bash
# Activate conda environment
conda activate MaskVision

# Install dependencies (use system pip, not conda pip)
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

No test suite, linter, or build step exists.

## Architecture

Single-file application (`app.py`, ~650 lines) with three Streamlit tabs:

1. **图片检测** — Upload image, run YOLO inference, display annotated results
2. **实时检测** — Webcam-based live detection
3. **统计** — Session-based detection analytics with Plotly charts

Sidebar exposes model selection (best.pt / last.pt), confidence/IOU thresholds, and display options. State is managed via `st.session_state`.

## Model

- Weights in `train/weights/` (best.pt, last.pt — YOLOv11 small, 19MB each)
- Two detection classes: `mask` (class 0, green) and `no_mask` (class 1, red)
- Trained at 640×640 resolution, 100 epochs, batch 16

## Environment

Conda 虚拟环境：`MaskVision`。

## Key Dependencies

- `streamlit` — UI framework
- `ultralytics` — YOLO model loading and inference
- `opencv-python` — image processing and annotation
- `plotly` — interactive charts
