import os
import time
import math
import json
import random
import argparse
from pathlib import Path
from typing import Dict, Any, Tuple, Optional

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
import torch.backends.cudnn as cudnn

try:
    import wandb
except Exception:
    wandb = None

try:
    from tensorboardX import SummaryWriter
except Exception:
    SummaryWriter = None

try:
    from skimage.metrics import structural_similarity as skimage_ssim
except Exception:
    skimage_ssim = None

from datasets.multiview_dataset import MultiViewVibrationDataset
from models.magnet_fd4mm import MagNet
from utils.fd4mm_losses import CharbonnierLoss, EdgeLoss, ContrastLoss_Ori

# 如果你项目里是 utils.avg_meter.py，就改这里
# 如果是 utils.ave_meter.py，就保留下面这个
try:
    from utils.ave_meter import AverageMeter
except Exception:
    class AverageMeter:
        def __init__(self):
            self.reset()

        def reset(self):
            self.val = 0.0
            self.avg = 0.0
            self.sum = 0.0
            self.count = 0

        def update(self, val, n=1):
            self.val = float(val)
            self.sum += float(val) * n
            self.count += n
            self.avg = self.sum / max(self.count, 1)


# =========================================================
# Utils
# =========================================================

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_checkpoint(state_dict: Dict[str, Any], save_dir: str, filename: str):
    ensure_dir(save_dir)
    save_path = os.path.join(save_dir, filename)
    torch.save(state_dict, save_path)
    print(f"[Checkpoint] Saved: {save_path}")


def tensor_to_img255(x: torch.Tensor) -> np.ndarray:
    """
    Input tensor assumed in [-1, 1], shape [C,H,W] or [1,C,H,W].
    Output uint8 HWC.
    """
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().float()

    if x.ndim == 4:
        x = x[0]

    x = x.permute(1, 2, 0).numpy()
    x = (x + 1.0) / 2.0
    x = np.clip(x, 0.0, 1.0)
    x = (x * 255.0).round().astype(np.uint8)
    return x


def calc_psnr_np(pred: np.ndarray, gt: np.ndarray) -> float:
    pred = pred.astype(np.float32)
    gt = gt.astype(np.float32)
    mse = np.mean((pred - gt) ** 2)
    if mse <= 1e-12:
        return 99.0
    return 20.0 * math.log10(255.0 / math.sqrt(mse))


def calc_ssim_np(pred: np.ndarray, gt: np.ndarray) -> float:
    if skimage_ssim is None:
        return 0.0
    return float(skimage_ssim(pred, gt, channel_axis=2, data_range=255))


def check_tensor(name: str, x: torch.Tensor, fail_on_nan: bool = True):
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"{name} is not a torch.Tensor, got {type(x)}")

    if x.numel() == 0:
        raise ValueError(f"{name} is empty")

    if torch.isinf(x).any():
        raise ValueError(f"{name} contains inf")

    if fail_on_nan and torch.isnan(x).any():
        raise ValueError(f"{name} contains nan")


def describe_tensor(name: str, x: torch.Tensor):
    x_det = x.detach()
    print(
        f"[DEBUG] {name}: "
        f"shape={tuple(x_det.shape)}, "
        f"dtype={x_det.dtype}, "
        f"min={x_det.min().item():.6f}, "
        f"max={x_det.max().item():.6f}, "
        f"mean={x_det.mean().item():.6f}"
    )


def move_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


def get_mag_factor_from_batch(batch: Dict[str, Any], device: torch.device, default_alpha: float) -> torch.Tensor:
    """
    Original single-view code requires mag_factor.
    Your current dataset may not return it.
    So:
    1) if batch has mag_factor or alpha, use it
    2) else use constant default_alpha
    """
    bsz = batch["A0"].shape[0]

    candidate_keys = [
        "mag_factor", "alpha",
        "mag_factor0", "alpha0",
        "mag", "amp"
    ]

    value = None
    for k in candidate_keys:
        if k in batch:
            value = batch[k]
            break

    if value is None:
        mag_factor = torch.full((bsz,), float(default_alpha), dtype=torch.float32, device=device)
    else:
        if isinstance(value, torch.Tensor):
            mag_factor = value.float().to(device)
            if mag_factor.ndim == 0:
                mag_factor = mag_factor.repeat(bsz)
            elif mag_factor.ndim > 1:
                mag_factor = mag_factor.view(bsz)
        else:
            mag_factor = torch.full((bsz,), float(value), dtype=torch.float32, device=device)

    mag_factor = mag_factor.unsqueeze(1).unsqueeze(1).unsqueeze(1)  # [B,1,1,1]
    return mag_factor


def save_debug_triplet(a: torch.Tensor, y: torch.Tensor, pred: torch.Tensor, save_path: str):
    a_img = tensor_to_img255(a)
    y_img = tensor_to_img255(y)
    p_img = tensor_to_img255(pred)

    canvas = np.concatenate([a_img, y_img, p_img], axis=1)
    Image.fromarray(canvas).save(save_path)


# =========================================================
# Model wrapper
# =========================================================

class MultiViewMagNet(nn.Module):
    """
    Shared backbone.
    First-stage multi-view version:
    just run the same FD4MM backbone on two views independently.
    """
    def __init__(self):
        super().__init__()
        self.backbone = MagNet()

    def forward(
        self,
        A0: torch.Tensor,
        B0: torch.Tensor,
        A1: torch.Tensor,
        B1: torch.Tensor,
        mag_factor: torch.Tensor,
        mode: str = "train",
    ) -> Dict[str, torch.Tensor]:
        pred0 = self.backbone(A0, B0, mag_factor, mode)
        pred1 = self.backbone(A1, B1, mag_factor, mode)
        return {
            "pred0": pred0,
            "pred1": pred1,
        }


# =========================================================
# Loss
# =========================================================

def compute_single_view_loss(
    pred: torch.Tensor,
    gt: torch.Tensor,
    xb: torch.Tensor,
    criterion_char: nn.Module,
    criterion_edge: nn.Module,
    criterion_cr: nn.Module,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    loss_recon = criterion_char(pred, gt)
    loss_edge = criterion_edge(pred, gt)
    loss_cr = 0.5 * criterion_cr(pred, gt, xb)
    loss = loss_recon + loss_edge + loss_cr
    return loss, loss_recon, loss_edge, loss_cr


# =========================================================
# Validation
# =========================================================

@torch.no_grad()
def validate(
    loader,
    model,
    criterion_char,
    criterion_edge,
    criterion_cr,
    device,
    args,
    writer=None,
    epoch: Optional[int] = None,
    global_step: Optional[int] = None,
):
    batch_time = AverageMeter()

    losses = AverageMeter()
    losses_v0 = AverageMeter()
    losses_v1 = AverageMeter()

    losses_recon = AverageMeter()
    losses_edge = AverageMeter()
    losses_cr = AverageMeter()

    psnr_meter = AverageMeter()
    ssim_meter = AverageMeter()

    model.eval()
    end = time.time()

    for i, batch in enumerate(loader):
        batch = move_batch_to_device(batch, device)

        A0 = batch["A0"]
        B0 = batch["B0"]
        Y0 = batch["Y0"]
        A1 = batch["A1"]
        B1 = batch["B1"]
        Y1 = batch["Y1"]

        mag_factor = get_mag_factor_from_batch(batch, device, args.default_alpha)

        outputs = model(A0, B0, A1, B1, mag_factor, mode="train")
        pred0 = outputs["pred0"]
        pred1 = outputs["pred1"]

        check_tensor("pred0", pred0)
        check_tensor("pred1", pred1)

        loss0, loss0_recon, loss0_edge, loss0_cr = compute_single_view_loss(
            pred0, Y0, B0, criterion_char, criterion_edge, criterion_cr
        )
        loss1, loss1_recon, loss1_edge, loss1_cr = compute_single_view_loss(
            pred1, Y1, B1, criterion_char, criterion_edge, criterion_cr
        )

        loss = loss0 + loss1
        loss_recon = loss0_recon + loss1_recon
        loss_edge = loss0_edge + loss1_edge
        loss_cr = loss0_cr + loss1_cr

        bsz = Y0.size(0)

        losses.update(loss.item(), bsz)
        losses_v0.update(loss0.item(), bsz)
        losses_v1.update(loss1.item(), bsz)

        losses_recon.update(loss_recon.item(), bsz)
        losses_edge.update(loss_edge.item(), bsz)
        losses_cr.update(loss_cr.item(), bsz)

        for b in range(bsz):
            pred_img = tensor_to_img255(pred0[b])
            gt_img = tensor_to_img255(Y0[b])

            psnr_score = calc_psnr_np(pred_img, gt_img)
            ssim_score = calc_ssim_np(pred_img, gt_img)

            psnr_meter.update(float(psnr_score), 1)
            ssim_meter.update(float(ssim_score), 1)

        batch_time.update(time.time() - end)
        end = time.time()

    if writer is not None and epoch is not None:
        writer.add_scalar("val/loss", losses.avg, epoch)
        writer.add_scalar("val/loss_v0", losses_v0.avg, epoch)
        writer.add_scalar("val/loss_v1", losses_v1.avg, epoch)
        writer.add_scalar("val/loss_recon", losses_recon.avg, epoch)
        writer.add_scalar("val/loss_edge", losses_edge.avg, epoch)
        writer.add_scalar("val/loss_cr", losses_cr.avg, epoch)
        writer.add_scalar("val/psnr_view0", psnr_meter.avg, epoch)
        writer.add_scalar("val/ssim_view0", ssim_meter.avg, epoch)

    return {
        "loss": losses.avg,
        "loss_v0": losses_v0.avg,
        "loss_v1": losses_v1.avg,
        "loss_recon": losses_recon.avg,
        "loss_edge": losses_edge.avg,
        "loss_cr": losses_cr.avg,
        "psnr": psnr_meter.avg,
        "ssim": ssim_meter.avg,
    }


# =========================================================
# One-step debug
# =========================================================

@torch.no_grad()
def debug_first_batch(loader, model, device, args):
    print("=" * 90)
    print("[DEBUG] Running first-batch sanity check")
    print("=" * 90)

    batch = next(iter(loader))
    print("[DEBUG] batch keys:", sorted(batch.keys()))

    for k in ["A0", "B0", "Y0", "A1", "B1", "Y1", "depth_A0", "depth_A1", "K0", "K1", "T_w2c0", "T_w2c1"]:
        if k in batch:
            if isinstance(batch[k], torch.Tensor):
                describe_tensor(k, batch[k])
            else:
                print(f"[DEBUG] {k}: type={type(batch[k])}")

    batch = move_batch_to_device(batch, device)

    A0 = batch["A0"]
    B0 = batch["B0"]
    Y0 = batch["Y0"]
    A1 = batch["A1"]
    B1 = batch["B1"]
    Y1 = batch["Y1"]

    mag_factor = get_mag_factor_from_batch(batch, device, args.default_alpha)
    describe_tensor("mag_factor", mag_factor)

    outputs = model(A0, B0, A1, B1, mag_factor, mode="train")
    pred0 = outputs["pred0"]
    pred1 = outputs["pred1"]

    describe_tensor("pred0", pred0)
    describe_tensor("pred1", pred1)

    check_tensor("pred0", pred0)
    check_tensor("pred1", pred1)

    if pred0.shape != Y0.shape:
        raise RuntimeError(f"pred0 shape mismatch: pred0={pred0.shape}, Y0={Y0.shape}")
    if pred1.shape != Y1.shape:
        raise RuntimeError(f"pred1 shape mismatch: pred1={pred1.shape}, Y1={Y1.shape}")

    ensure_dir(args.debug_dir)
    save_debug_triplet(A0[0], Y0[0], pred0[0], os.path.join(args.debug_dir, "debug_view0_triplet.png"))
    save_debug_triplet(A1[0], Y1[0], pred1[0], os.path.join(args.debug_dir, "debug_view1_triplet.png"))

    print("[DEBUG] saved:")
    print(os.path.join(args.debug_dir, "debug_view0_triplet.png"))
    print(os.path.join(args.debug_dir, "debug_view1_triplet.png"))
    print("[DEBUG] first-batch sanity check passed")
    print("=" * 90)


# =========================================================
# Training
# =========================================================

def train_one_epoch(
    loader,
    val_loader,
    model,
    criterion_char,
    criterion_edge,
    criterion_cr,
    optimizer,
    scheduler,
    epoch,
    global_step,
    device,
    args,
    writer=None,
    best_state=None,
):
    batch_time = AverageMeter()
    data_time = AverageMeter()

    losses = AverageMeter()
    losses_v0 = AverageMeter()
    losses_v1 = AverageMeter()
    losses_recon = AverageMeter()
    losses_edge = AverageMeter()
    losses_cr = AverageMeter()

    model.train()
    end = time.time()

    print_freq = max(1, len(loader) // max(args.num_print_per_epoch, 1))

    for i, batch in enumerate(loader):
        data_time.update(time.time() - end)

        batch = move_batch_to_device(batch, device)

        required_keys = ["A0", "B0", "Y0", "A1", "B1", "Y1"]
        for k in required_keys:
            if k not in batch:
                raise KeyError(f"Missing key in batch: {k}")

        A0 = batch["A0"]
        B0 = batch["B0"]
        Y0 = batch["Y0"]
        A1 = batch["A1"]
        B1 = batch["B1"]
        Y1 = batch["Y1"]

        if epoch == 0 and i == 0 and args.print_batch_keys:
            print("[DEBUG] batch keys:", sorted(batch.keys()))

        if epoch == 0 and i == 0 and args.debug_shapes:
            describe_tensor("A0", A0)
            describe_tensor("B0", B0)
            describe_tensor("Y0", Y0)
            describe_tensor("A1", A1)
            describe_tensor("B1", B1)
            describe_tensor("Y1", Y1)

        check_tensor("A0", A0)
        check_tensor("B0", B0)
        check_tensor("Y0", Y0)
        check_tensor("A1", A1)
        check_tensor("B1", B1)
        check_tensor("Y1", Y1)

        mag_factor = get_mag_factor_from_batch(batch, device, args.default_alpha)

        outputs = model(A0, B0, A1, B1, mag_factor, mode="train")
        pred0 = outputs["pred0"]
        pred1 = outputs["pred1"]

        check_tensor("pred0", pred0)
        check_tensor("pred1", pred1)

        loss0, loss0_recon, loss0_edge, loss0_cr = compute_single_view_loss(
            pred0, Y0, B0, criterion_char, criterion_edge, criterion_cr
        )
        loss1, loss1_recon, loss1_edge, loss1_cr = compute_single_view_loss(
            pred1, Y1, B1, criterion_char, criterion_edge, criterion_cr
        )

        # 第一版：先不要加 multi-view geometry loss
        loss_mv = torch.tensor(0.0, device=device)

        loss = loss0 + loss1 + args.lambda_mv * loss_mv
        loss_recon = loss0_recon + loss1_recon
        loss_edge = loss0_edge + loss1_edge
        loss_cr = loss0_cr + loss1_cr

        if torch.isnan(loss):
            raise RuntimeError("loss is NaN")

        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        if args.grad_clip > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            if epoch == 0 and i == 0:
                print(f"[DEBUG] grad_norm(after clip) = {float(grad_norm):.6f}")

        optimizer.step()
        global_step += 1

        bsz = Y0.size(0)

        losses.update(loss.item(), bsz)
        losses_v0.update(loss0.item(), bsz)
        losses_v1.update(loss1.item(), bsz)
        losses_recon.update(loss_recon.item(), bsz)
        losses_edge.update(loss_edge.item(), bsz)
        losses_cr.update(loss_cr.item(), bsz)

        if writer is not None and (global_step % args.log_iter_every == 0):
            writer.add_scalar("train/loss_iter", loss.item(), global_step)
            writer.add_scalar("train/loss_v0_iter", loss0.item(), global_step)
            writer.add_scalar("train/loss_v1_iter", loss1.item(), global_step)
            writer.add_scalar("train/loss_recon_iter", loss_recon.item(), global_step)
            writer.add_scalar("train/loss_edge_iter", loss_edge.item(), global_step)
            writer.add_scalar("train/loss_cr_iter", loss_cr.item(), global_step)

        if wandb is not None and args.use_wandb and (global_step % args.log_iter_every == 0):
            wandb.log({
                "train/loss_iter": loss.item(),
                "train/loss_v0_iter": loss0.item(),
                "train/loss_v1_iter": loss1.item(),
                "train/loss_recon_iter": loss_recon.item(),
                "train/loss_edge_iter": loss_edge.item(),
                "train/loss_cr_iter": loss_cr.item(),
                "lr": optimizer.param_groups[0]["lr"],
                "epoch": epoch,
                "global_step": global_step,
            })

        # step-based validation, aligned with original main.py
        if args.val_every_steps > 0 and (global_step % args.val_every_steps == 0):
            print(f"\n[VAL Trigger] step={global_step}")
            val_stats = validate(
                loader=val_loader,
                model=model,
                criterion_char=criterion_char,
                criterion_edge=criterion_edge,
                criterion_cr=criterion_cr,
                device=device,
                args=args,
                writer=writer,
                epoch=epoch,
                global_step=global_step,
            )

            print(
                f"[VAL] step={global_step} "
                f"loss={val_stats['loss']:.6f} "
                f"loss_v0={val_stats['loss_v0']:.6f} "
                f"loss_v1={val_stats['loss_v1']:.6f} "
                f"loss_recon={val_stats['loss_recon']:.6f} "
                f"loss_edge={val_stats['loss_edge']:.6f} "
                f"loss_cr={val_stats['loss_cr']:.6f} "
                f"psnr={val_stats['psnr']:.4f} "
                f"ssim={val_stats['ssim']:.6f}"
            )

            improved = False
            if args.save_best_by == "loss":
                if val_stats["loss"] < best_state["best_val_loss"]:
                    improved = True
            else:
                if val_stats["psnr"] > best_state["best_val_psnr"]:
                    improved = True

            if improved:
                best_state["best_val_loss"] = val_stats["loss"]
                best_state["best_val_psnr"] = val_stats["psnr"]
                best_state["best_val_ssim"] = val_stats["ssim"]
                best_state["best_epoch"] = epoch

                state_dict_to_save = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
                best_ckpt = {
                    "epoch": epoch,
                    "global_step": global_step,
                    "model_state_dict": state_dict_to_save,
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_val_loss": best_state["best_val_loss"],
                    "best_val_psnr": best_state["best_val_psnr"],
                    "best_val_ssim": best_state["best_val_ssim"],
                    "best_epoch": best_state["best_epoch"],
                    "args": vars(args),
                }
                save_checkpoint(best_ckpt, args.save_dir, "best_psnr.pth")
                print(
                    f"[Best] updated: epoch={epoch}, step={global_step}, "
                    f"val_loss={best_state['best_val_loss']:.6f}, "
                    f"val_psnr={best_state['best_val_psnr']:.4f}, "
                    f"val_ssim={best_state['best_val_ssim']:.6f}"
                )

            model.train()

        batch_time.update(time.time() - end)
        end = time.time()

        if i % print_freq == 0:
            print(
                "Epoch: [{0}][{1}/{2}]  "
                "Time {batch_time.val:.3f} ({batch_time.avg:.3f})  "
                "Data {data_time.val:.3f} ({data_time.avg:.3f})  "
                "Loss {loss.val:.4f} ({loss.avg:.4f})  "
                "LossV0 {loss_v0.val:.4f} ({loss_v0.avg:.4f})  "
                "LossV1 {loss_v1.val:.4f} ({loss_v1.avg:.4f})  "
                "Recon {loss_recon.val:.4f} ({loss_recon.avg:.4f})  "
                "Edge {loss_edge.val:.4f} ({loss_edge.avg:.4f})  "
                "CR {loss_cr.val:.4f} ({loss_cr.avg:.4f})".format(
                    epoch, i, len(loader),
                    batch_time=batch_time,
                    data_time=data_time,
                    loss=losses,
                    loss_v0=losses_v0,
                    loss_v1=losses_v1,
                    loss_recon=losses_recon,
                    loss_edge=losses_edge,
                    loss_cr=losses_cr,
                )
            )

        if args.overfit_one_batch:
            # 只跑一个 batch，方便排错
            break

    return {
        "global_step": global_step,
        "train_loss": losses.avg,
        "train_loss_v0": losses_v0.avg,
        "train_loss_v1": losses_v1.avg,
        "train_loss_recon": losses_recon.avg,
        "train_loss_edge": losses_edge.avg,
        "train_loss_cr": losses_cr.avg,
        "best_state": best_state,
    }


# =========================================================
# Main
# =========================================================

def build_argparser():
    ap = argparse.ArgumentParser()

    # data
    ap.add_argument("--train_root", type=str, required=True)
    ap.add_argument("--val_root", type=str, required=True)

    # save / log
    ap.add_argument("--save_dir", type=str, default="./checkpoints_multiview")
    ap.add_argument("--debug_dir", type=str, default="./debug_multiview")
    ap.add_argument("--log_dir", type=str, default="./logs_multiview")

    # training
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--test_batch_size", type=int, default=2)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--test_workers", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--beta2", type=float, default=0.999)
    ap.add_argument("--grad_clip", type=float, default=0.0)

    # dataset
    ap.add_argument("--normalize_mode", type=str, default="-11", choices=["-11", "01", "none"])
    ap.add_argument("--require_seg", action="store_true")
    ap.add_argument("--expected_num_views", type=int, default=2)

    # magnification
    ap.add_argument("--default_alpha", type=float, default=10.0,
                    help="Used if dataset does not provide alpha/mag_factor")

    # future mv loss
    ap.add_argument("--lambda_mv", type=float, default=0.0,
                    help="Keep 0.0 for first-stage supervised two-view training")

    # checkpoint / validation
    ap.add_argument("--save_every_epoch", type=int, default=1)
    ap.add_argument("--save_best_by", type=str, default="loss", choices=["loss", "psnr"])
    ap.add_argument("--val_every_steps", type=int, default=1000)

    # logging
    ap.add_argument("--num_print_per_epoch", type=int, default=20)
    ap.add_argument("--log_iter_every", type=int, default=10)
    ap.add_argument("--use_wandb", action="store_true")
    ap.add_argument("--wandb_project", type=str, default="multiview_magnification")
    ap.add_argument("--wandb_entity", type=str, default=None)
    ap.add_argument("--wandb_run_name", type=str, default="mv_supervised_stage1")

    # resume
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--pretrained", type=str, default="")

    # debug
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sanity_only", action="store_true")
    ap.add_argument("--overfit_one_batch", action="store_true")
    ap.add_argument("--print_batch_keys", action="store_true")
    ap.add_argument("--debug_shapes", action="store_true")

    return ap


def main():
    args = build_argparser().parse_args()

    ensure_dir(args.save_dir)
    ensure_dir(args.debug_dir)
    ensure_dir(args.log_dir)

    set_seed(args.seed)
    cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] using {device}")

    writer = None
    if SummaryWriter is not None:
        writer = SummaryWriter(log_dir=args.log_dir)

    if wandb is not None and args.use_wandb:
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.wandb_run_name,
            config=vars(args)
        )

    # -----------------------------
    # Data
    # -----------------------------
    dataset_train = MultiViewVibrationDataset(
        root=args.train_root,
        normalize_mode=args.normalize_mode,
        require_seg=args.require_seg,
        expected_num_views=args.expected_num_views,
    )
    dataset_val = MultiViewVibrationDataset(
        root=args.val_root,
        normalize_mode=args.normalize_mode,
        require_seg=args.require_seg,
        expected_num_views=args.expected_num_views,
    )

    train_loader = data.DataLoader(
        dataset_train,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=False,
    )
    val_loader = data.DataLoader(
        dataset_val,
        batch_size=args.test_batch_size,
        shuffle=False,
        num_workers=args.test_workers,
        pin_memory=True,
        drop_last=False,
    )

    print("[Data] train size:", len(dataset_train))
    print("[Data] val size  :", len(dataset_val))
    print("[Data] train iters/epoch:", len(train_loader))
    print("[Data] val iters       :", len(val_loader))

    # -----------------------------
    # Model
    # -----------------------------
    model = MultiViewMagNet()

    if torch.cuda.device_count() > 1:
        print(f"[Device] DataParallel with {torch.cuda.device_count()} GPUs")
        model = nn.DataParallel(model)

    model = model.to(device)

    criterion_char = CharbonnierLoss().to(device)
    criterion_edge = EdgeLoss().to(device)
    criterion_cr = ContrastLoss_Ori().to(device)

    optimizer = optim.Adam(
        model.parameters(),
        lr=args.lr,
        betas=(args.beta1, args.beta2),
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=1e-6
    )

    start_epoch = 0
    global_step = 0
    best_state = {
        "best_val_loss": float("inf"),
        "best_val_psnr": -float("inf"),
        "best_val_ssim": -float("inf"),
        "best_epoch": -1,
    }
    train_history = []

    # -----------------------------
    # Resume / pretrained
    # -----------------------------
    ckpt_path = args.resume.strip()
    if ckpt_path and os.path.isfile(ckpt_path):
        print(f"=> resuming from checkpoint '{ckpt_path}'")
        ckpt = torch.load(ckpt_path, map_location=device)

        model_to_load = model.module if isinstance(model, nn.DataParallel) else model
        model_to_load.load_state_dict(ckpt["model_state_dict"], strict=True)

        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])

        start_epoch = ckpt.get("epoch", -1) + 1
        global_step = ckpt.get("global_step", 0)

        best_state["best_val_loss"] = ckpt.get("best_val_loss", float("inf"))
        best_state["best_val_psnr"] = ckpt.get("best_val_psnr", -float("inf"))
        best_state["best_val_ssim"] = ckpt.get("best_val_ssim", -float("inf"))
        best_state["best_epoch"] = ckpt.get("best_epoch", -1)

        print(f"=> resumed from epoch={start_epoch}, global_step={global_step}")

    elif args.pretrained and os.path.isfile(args.pretrained):
        print(f"=> loading pretrained model '{args.pretrained}'")
        ckpt = torch.load(args.pretrained, map_location=device)
        model_to_load = model.module if isinstance(model, nn.DataParallel) else model

        if "model_state_dict" in ckpt:
            model_to_load.load_state_dict(ckpt["model_state_dict"], strict=False)
        else:
            model_to_load.load_state_dict(ckpt, strict=False)

    else:
        print("=> training from scratch")

    print("=" * 90)
    print("PyTorch Version:", torch.__version__)
    print("Network parameters:", sum(p.numel() for p in model.parameters()))
    print("Trainable parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))
    print("=" * 90)

    # -----------------------------
    # First-batch debug
    # -----------------------------
    debug_first_batch(train_loader, model, device, args)

    if args.sanity_only:
        print("[Sanity] sanity_only=True, exit after first-batch debug.")
        return

    # -----------------------------
    # Training loop
    # -----------------------------
    for epoch in range(start_epoch, args.epochs):
        stats = train_one_epoch(
            loader=train_loader,
            val_loader=val_loader,
            model=model,
            criterion_char=criterion_char,
            criterion_edge=criterion_edge,
            criterion_cr=criterion_cr,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            global_step=global_step,
            device=device,
            args=args,
            writer=writer,
            best_state=best_state,
        )

        global_step = stats["global_step"]
        best_state = stats["best_state"]

        current_lr = optimizer.param_groups[0]["lr"]
        print(f"[Train] Epoch {epoch}: lr={current_lr:.8f}")

        epoch_row = {
            "epoch": epoch,
            "lr": current_lr,
            "train_loss": stats["train_loss"],
            "train_loss_v0": stats["train_loss_v0"],
            "train_loss_v1": stats["train_loss_v1"],
            "train_loss_recon": stats["train_loss_recon"],
            "train_loss_edge": stats["train_loss_edge"],
            "train_loss_cr": stats["train_loss_cr"],
        }
        train_history.append(epoch_row)

        if writer is not None:
            writer.add_scalar("train/loss_epoch", stats["train_loss"], epoch)
            writer.add_scalar("train/loss_v0_epoch", stats["train_loss_v0"], epoch)
            writer.add_scalar("train/loss_v1_epoch", stats["train_loss_v1"], epoch)
            writer.add_scalar("train/loss_recon_epoch", stats["train_loss_recon"], epoch)
            writer.add_scalar("train/loss_edge_epoch", stats["train_loss_edge"], epoch)
            writer.add_scalar("train/loss_cr_epoch", stats["train_loss_cr"], epoch)
            writer.add_scalar("train/lr", current_lr, epoch)

        if wandb is not None and args.use_wandb:
            wandb.log(epoch_row)

        # save latest
        state_dict_to_save = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
        latest_ckpt = {
            "epoch": epoch,
            "global_step": global_step,
            "model_state_dict": state_dict_to_save,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_loss": best_state["best_val_loss"],
            "best_val_psnr": best_state["best_val_psnr"],
            "best_val_ssim": best_state["best_val_ssim"],
            "best_epoch": best_state["best_epoch"],
            "history": train_history,
            "args": vars(args),
        }
        save_checkpoint(latest_ckpt, args.save_dir, "latest.pth")

        if (epoch + 1) % args.save_every_epoch == 0:
            save_checkpoint(latest_ckpt, args.save_dir, f"epoch_{epoch:04d}.pth")

        scheduler.step()

        # optional: per-epoch validation
        if args.val_every_steps <= 0:
            val_stats = validate(
                loader=val_loader,
                model=model,
                criterion_char=criterion_char,
                criterion_edge=criterion_edge,
                criterion_cr=criterion_cr,
                device=device,
                args=args,
                writer=writer,
                epoch=epoch,
            )
            print(
                f"[VAL][epoch={epoch}] "
                f"loss={val_stats['loss']:.6f} "
                f"psnr={val_stats['psnr']:.4f} "
                f"ssim={val_stats['ssim']:.6f}"
            )

        if args.overfit_one_batch:
            print("[Debug] overfit_one_batch=True, stop after one epoch.")
            break

    print("=" * 90)
    print(
        f"[Done] best_epoch={best_state['best_epoch']}, "
        f"best_val_loss={best_state['best_val_loss']:.6f}, "
        f"best_val_psnr={best_state['best_val_psnr']:.4f}, "
        f"best_val_ssim={best_state['best_val_ssim']:.6f}"
    )
    print("=" * 90)

    history_path = os.path.join(args.save_dir, "train_history.json")
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(train_history, f, indent=2)
    print(f"[Saved] history -> {history_path}")

    if writer is not None:
        writer.close()
    if wandb is not None and args.use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()