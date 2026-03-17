import os
import argparse
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
import numpy as np

from datasets.multiview_dataset import MultiViewVibrationDataset
from main_multiview import MultiViewMagNet, tensor_to_img255, get_mag_factor_from_batch, move_batch_to_device


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_image(arr: np.ndarray, path: str):
    Image.fromarray(arr).save(path)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, required=True)
    ap.add_argument("--ckpt", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="./debug_test_multiview")
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--normalize_mode", type=str, default="-11")
    ap.add_argument("--default_alpha", type=float, default=10.0)
    ap.add_argument("--max_batches", type=int, default=2)
    args = ap.parse_args()

    ensure_dir(args.out_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] using {device}")

    ds = MultiViewVibrationDataset(
        root=args.data_root,
        normalize_mode=args.normalize_mode,
        require_seg=False,
        expected_num_views=2,
    )
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=False,
    )

    print("[Data] dataset size:", len(ds))
    first = ds[0]
    print("[Data] first sample keys:", sorted(first.keys()))
    for k, v in first.items():
        if isinstance(v, torch.Tensor):
            print(k, tuple(v.shape))

    model = MultiViewMagNet().to(device)

    if args.ckpt and os.path.isfile(args.ckpt):
        print(f"=> loading ckpt: {args.ckpt}")
        ckpt = torch.load(args.ckpt, map_location=device)

        state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        missing, unexpected = model.load_state_dict(state, strict=False)
        print("[CKPT] missing keys:", missing)
        print("[CKPT] unexpected keys:", unexpected)
    else:
        print("=> no checkpoint provided, using random initialized model")

    model.eval()

    for bi, batch in enumerate(loader):
        if bi >= args.max_batches:
            break

        print("=" * 80)
        print(f"[Batch {bi}]")
        print("keys:", sorted(batch.keys()))

        batch = move_batch_to_device(batch, device)

        A0 = batch["A0"]
        B0 = batch["B0"]
        Y0 = batch["Y0"]
        A1 = batch["A1"]
        B1 = batch["B1"]
        Y1 = batch["Y1"]

        mag_factor = get_mag_factor_from_batch(batch, device, args.default_alpha)

        out = model(A0, B0, A1, B1, mag_factor, mode="train")
        pred0 = out["pred0"]
        pred1 = out["pred1"]

        print("A0:", tuple(A0.shape))
        print("B0:", tuple(B0.shape))
        print("Y0:", tuple(Y0.shape))
        print("pred0:", tuple(pred0.shape))
        print("pred1:", tuple(pred1.shape))
        print("mag_factor:", tuple(mag_factor.shape), mag_factor.flatten()[:4])

        if torch.isnan(pred0).any():
            raise RuntimeError("pred0 has NaN")
        if torch.isnan(pred1).any():
            raise RuntimeError("pred1 has NaN")

        for b in range(min(A0.shape[0], 2)):
            a0 = tensor_to_img255(A0[b])
            y0 = tensor_to_img255(Y0[b])
            p0 = tensor_to_img255(pred0[b])

            a1 = tensor_to_img255(A1[b])
            y1 = tensor_to_img255(Y1[b])
            p1 = tensor_to_img255(pred1[b])

            trip0 = np.concatenate([a0, y0, p0], axis=1)
            trip1 = np.concatenate([a1, y1, p1], axis=1)

            save_image(trip0, os.path.join(args.out_dir, f"batch{bi:03d}_sample{b:02d}_view0_triplet.png"))
            save_image(trip1, os.path.join(args.out_dir, f"batch{bi:03d}_sample{b:02d}_view1_triplet.png"))

        print(f"[Saved] debug images for batch {bi} -> {args.out_dir}")

    print("[Done] test_multiview_debug finished.")


if __name__ == "__main__":
    main()