# Multi-View Motion Magnification

This repository implements a PyTorch-based framework for image-based motion magnification, with support for both single-view and multi-view training.

The project is designed for research on structural vibration measurement, motion magnification, and future integration of multi-view geometric consistency.

---

## Overview

This project focuses on learning to magnify subtle motions from image pairs.

Given:
- a reference frame `A`
- a motion frame `B`
- a magnification factor `alpha`

the model predicts:
- a magnified output `Y_hat` that approximates the ground-truth amplified image `Y`

The repository supports:
- Single-view supervised training
- Multi-view supervised training as a stage-1 baseline
- Future extension to geometry-aware multi-view consistency

---

## Key Features

- FD4MM-style motion magnification backbone
- Support for both single-view and multi-view datasets
- Multi-view dataset with depth and camera parameters
- Modular structure for adding geometric constraints
- Debugging utilities for dataset and model verification
- Training, validation, checkpointing, and logging

---

## Repository Structure

```text
multiview_magnification/
├── configs/
│   └── config.py
├── datasets/
│   ├── multiview_dataset.py
│   └── singleview_dataset.py
├── geometry/
│   ├── camera.py
│   └── reprojection.py
├── losses/
│   └── multiview_losses.py
├── models/
│   ├── magnet_fd4mm.py
│   └── multiview_wrapper.py
├── trainers/
│   └── trainer_multiview.py
├── utils/
│   ├── avg_meter.py
│   ├── fd4mm_losses.py
│   ├── callbacks.py
│   ├── train_utils.py
│   ├── vis_utils.py
│   └── io_utils.py
├── main.py
├── main_multiview.py
├── test_dataloader.py
└── test_multiview_debug.py
