from pathlib import Path
import json
from typing import Dict, Any, List, Optional

import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset


def load_rgb(path: Path, normalize_mode: str = "-11") -> torch.Tensor:
    img = np.array(Image.open(path).convert("RGB")).astype(np.float32)  # HWC

    if normalize_mode == "-11":
        img = img / 127.5 - 1.0
    elif normalize_mode == "01":
        img = img / 255.0
    elif normalize_mode == "none":
        pass
    else:
        raise ValueError(f"Unknown normalize_mode: {normalize_mode}")

    img = np.transpose(img, (2, 0, 1))  # CHW
    return torch.from_numpy(img)


def load_gray_mask(path: Path) -> torch.Tensor:
    arr = np.array(Image.open(path))
    if arr.ndim == 3:
        arr = arr[..., 0]
    arr = arr.astype(np.float32)[None, ...]  # 1,H,W
    return torch.from_numpy(arr)


def load_depth(path: Path) -> torch.Tensor:
    arr = np.load(path).astype(np.float32)
    if arr.ndim == 2:
        arr = arr[None, ...]  # 1,H,W
    elif arr.ndim == 3 and arr.shape[-1] == 1:
        arr = np.transpose(arr, (2, 0, 1))
    elif arr.ndim == 3 and arr.shape[0] == 1:
        pass
    else:
        raise ValueError(f"Unexpected depth shape: {path} -> {arr.shape}")
    return torch.from_numpy(arr)


def gl_to_cv_mat() -> torch.Tensor:
    return torch.tensor([
        [1,  0,  0, 0],
        [0, -1,  0, 0],
        [0,  0, -1, 0],
        [0,  0,  0, 1],
    ], dtype=torch.float32)


def parse_camera(camera_json_path: Path) -> Dict[str, torch.Tensor]:
    with open(camera_json_path, "r", encoding="utf-8") as f:
        cam = json.load(f)

    K = torch.tensor(cam["intrinsic_K"], dtype=torch.float32)
    T_w2c_gl = torch.tensor(cam["extrinsic_world_to_camera"], dtype=torch.float32)
    T_c2w_gl = torch.tensor(cam["extrinsic_camera_to_world"], dtype=torch.float32)

    # 按你的 inspect 脚本一致处理
    CV_FROM_GL = gl_to_cv_mat()
    T_c2w_cv = T_c2w_gl @ CV_FROM_GL
    T_w2c_cv = CV_FROM_GL @ T_w2c_gl

    out = {
        "K": K,
        "K_inv": torch.inverse(K),
        "T_w2c_gl": T_w2c_gl,
        "T_c2w_gl": T_c2w_gl,
        "T_w2c": T_w2c_cv,
        "T_c2w": T_c2w_cv,
    }

    if "camera_position" in cam:
        out["camera_position"] = torch.tensor(cam["camera_position"], dtype=torch.float32)

    if "baseline_to_anchor" in cam:
        out["baseline_to_anchor"] = torch.tensor(cam["baseline_to_anchor"], dtype=torch.float32)

    return out


class MultiViewVibrationDataset(Dataset):
    def __init__(
        self,
        root: str,
        normalize_mode: str = "-11",
        require_seg: bool = False,
        require_depth_B: bool = True,
        require_depth_Y: bool = True,
        expected_num_views: int = 2,
    ):
        self.root = Path(root)
        self.normalize_mode = normalize_mode
        self.require_seg = require_seg
        self.require_depth_B = require_depth_B
        self.require_depth_Y = require_depth_Y
        self.expected_num_views = expected_num_views

        if not self.root.exists():
            raise FileNotFoundError(f"Dataset root not found: {self.root}")

        self.scenes = self._discover_valid_scenes()
        print(f"[dataset] valid scenes = {len(self.scenes)}")

    def _required_files_for_view(self) -> List[str]:
        req = [
            "A.png",
            "B.png",
            "Y.png",
            "depth_A.npy",
            "camera.json",
        ]
        if self.require_depth_B:
            req.append("depth_B.npy")
        if self.require_depth_Y:
            req.append("depth_Y.npy")
        if self.require_seg:
            req.extend(["seg_A.png", "seg_B.png", "seg_Y.png"])
        return req

    def _is_valid_view(self, view_dir: Path) -> bool:
        if not view_dir.exists() or not view_dir.is_dir():
            return False

        for fname in self._required_files_for_view():
            if not (view_dir / fname).exists():
                return False
        return True

    def _discover_valid_scenes(self) -> List[Path]:
        scenes = []

        for scene_dir in sorted(self.root.iterdir()):
            if not scene_dir.is_dir():
                continue
            if scene_dir.name.startswith("_"):
                continue

            view_dirs = sorted([p for p in scene_dir.iterdir() if p.is_dir() and p.name.startswith("view_")])

            if len(view_dirs) < self.expected_num_views:
                continue

            view_dirs = view_dirs[:self.expected_num_views]

            ok = True
            for v in view_dirs:
                if not self._is_valid_view(v):
                    ok = False
                    break

            if ok:
                scenes.append(scene_dir)

        return scenes

    def __len__(self):
        return len(self.scenes)

    def _load_one_view(self, view_dir: Path) -> Dict[str, Any]:
        out = {
            "A": load_rgb(view_dir / "A.png", self.normalize_mode),
            "B": load_rgb(view_dir / "B.png", self.normalize_mode),
            "Y": load_rgb(view_dir / "Y.png", self.normalize_mode),
            "depth_A": load_depth(view_dir / "depth_A.npy"),
        }

        if (view_dir / "depth_B.npy").exists():
            out["depth_B"] = load_depth(view_dir / "depth_B.npy")
        if (view_dir / "depth_Y.npy").exists():
            out["depth_Y"] = load_depth(view_dir / "depth_Y.npy")

        if self.require_seg:
            out["seg_A"] = load_gray_mask(view_dir / "seg_A.png")
            out["seg_B"] = load_gray_mask(view_dir / "seg_B.png")
            out["seg_Y"] = load_gray_mask(view_dir / "seg_Y.png")

        cam = parse_camera(view_dir / "camera.json")
        out.update(cam)

        return out

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        scene_dir = self.scenes[idx]
        scene_id = scene_dir.name

        v0 = scene_dir / "view_000"
        v1 = scene_dir / "view_001"

        if not self._is_valid_view(v0) or not self._is_valid_view(v1):
            raise RuntimeError(f"Invalid scene at getitem: {scene_id}")

        d0 = self._load_one_view(v0)
        d1 = self._load_one_view(v1)

        out = {
            "scene_id": scene_id,

            "A0": d0["A"],
            "B0": d0["B"],
            "Y0": d0["Y"],
            "A1": d1["A"],
            "B1": d1["B"],
            "Y1": d1["Y"],

            "depth_A0": d0["depth_A"],
            "depth_A1": d1["depth_A"],

            "K0": d0["K"],
            "K1": d1["K"],
            "K_inv0": d0["K_inv"],
            "K_inv1": d1["K_inv"],

            "T_w2c0": d0["T_w2c"],
            "T_w2c1": d1["T_w2c"],
            "T_c2w0": d0["T_c2w"],
            "T_c2w1": d1["T_c2w"],
        }

        if "depth_B" in d0:
            out["depth_B0"] = d0["depth_B"]
        if "depth_B" in d1:
            out["depth_B1"] = d1["depth_B"]
        if "depth_Y" in d0:
            out["depth_Y0"] = d0["depth_Y"]
        if "depth_Y" in d1:
            out["depth_Y1"] = d1["depth_Y"]

        if self.require_seg:
            out["seg_A0"] = d0["seg_A"]
            out["seg_B0"] = d0["seg_B"]
            out["seg_Y0"] = d0["seg_Y"]
            out["seg_A1"] = d1["seg_A"]
            out["seg_B1"] = d1["seg_B"]
            out["seg_Y1"] = d1["seg_Y"]

        if "camera_position" in d0:
            out["camera_position0"] = d0["camera_position"]
        if "camera_position" in d1:
            out["camera_position1"] = d1["camera_position"]

        return out