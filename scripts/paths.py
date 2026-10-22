#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Root paths of the fork, runs and datasets; each can be overridden by an environment variable."""

import os
from pathlib import Path

# Where the custom YOLOv11-RGBT fork is cloned (see README.md "External
# dependencies" for the exact commit and clone/setup instructions).
YOLO_REPO_ROOT = Path(os.environ.get("YOLO_REPO_ROOT", "/home/YOLOv11-RGBT"))

# Base directory for everything this project WRITES: training runs,
# checkpoints, run_summary.md files, eval/visualization outputs,
# dynamically generated configs (subfolders train/, pretrain/, anti_uav/).
DIPLOMA_ROOT = Path(os.environ.get("DIPLOMA_ROOT", "/home/src/diploma"))

# Base directory for the polygon (field) dataset.
POLYGON_DATA_ROOT = Path(
    os.environ.get("POLYGON_DATA_ROOT", "/mnt/datasets/Maria_preprocess/mine_dpl")
)

# Base directory for the Anti-UAV dataset (raw / synced). Used by
# scripts/data_preparation/anti_uav/ and scripts/visualization/plot_scene_shift.py.
ANTIUAV_DATA_ROOT = Path(
    os.environ.get("ANTIUAV_DATA_ROOT", "/mnt/datasets/IR_DATA/ANTI-UAV")
)

# Base directory for the LLVIP dataset (unpacked LLVIP.zip and the converted copy).
LLVIP_DATA_ROOT = Path(
    os.environ.get("LLVIP_DATA_ROOT", "/mnt/datasets/Maria_preprocess/llvip")
)
