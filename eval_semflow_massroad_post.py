import os
import argparse
import numpy as np
import torch
from tqdm import tqdm
from omegaconf import OmegaConf
from PIL import Image
import scipy.ndimage as ndi

from diffusers import AutoencoderKL, UNet2DConditionModel
from safetensors.torch import load_file

from module.data.load_dataset import pr_val_dataloader
from module.data.prepare_text import sd_null_condition
from module.pipe.pipe import pipeline_rf


def load_unet_checkpoint(unet, ckpt_path):
    state = load_file(ckpt_path)

    new_state = {}
    for k, v in state.items():
        nk = k
        if nk.startswith("module."):
            nk = nk[len("module."):]
        if nk.startswith("unet."):
            nk = nk[len("unet."):]
        new_state[nk] = v

    missing, unexpected = unet.load_state_dict(new_state, strict=False)

    print(f"Loaded checkpoint: {ckpt_path}")
    print(f"Missing keys: {len(missing)}")
    print(f"Unexpected keys: {len(unexpected)}")

    if len(missing) > 20:
        print("[WARN] Too many missing keys. The checkpoint may not match the UNet.")
    if len(unexpected) > 20:
        print("[WARN] Too many unexpected keys. The checkpoint may not match the UNet.")


def compute_stats(pred, gt):
    pred = pred.bool()
    gt = gt.bool()

    tp = torch.logical_and(pred, gt).sum().item()
    fp = torch.logical_and(pred, ~gt).sum().item()
    fn = torch.logical_and(~pred, gt).sum().item()
    tn = torch.logical_and(~pred, ~gt).sum().item()

    return tp, fp, fn, tn


def compute_metrics(tp, fp, fn, tn):
    eps = 1e-8

    road_iou = tp / (tp + fp + fn + eps)
    bg_iou = tn / (tn + fp + fn + eps)
    miou = (road_iou + bg_iou) / 2.0

    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * tp / (2 * tp + fp + fn + eps)
    acc = (tp + tn) / (tp + tn + fp + fn + eps)

    return road_iou, bg_iou, miou, f1, precision, recall, acc


def postprocess_mask(mask, min_area=64, close_iter=1, open_iter=0):
    """
    mask: torch bool tensor, [H, W]
    return: torch bool tensor, [H, W]
    """
    device = mask.device
    m = mask.detach().cpu().numpy().astype(bool)

    if close_iter > 0:
        m = ndi.binary_closing(m, iterations=close_iter)

    if open_iter > 0:
        m = ndi.binary_opening(m, iterations=open_iter)

    labeled, num = ndi.label(m)

    if num > 0 and min_area > 0:
        counts = ndi.sum(m, labeled, index=range(1, num + 1))
        keep = [i + 1 for i, c in enumerate(counts) if c >= min_area]
        if len(keep) > 0:
            m = np.isin(labeled, keep)
        else:
            m = np.zeros_like(m, dtype=bool)

    return torch.from_numpy(m).to(device=device)


def save_debug_images(image, pred, gt, save_dir, idx):
    os.makedirs(save_dir, exist_ok=True)

    img = image.detach().cpu()
    img = (img * 0.5 + 0.5).clamp(0, 1)
    img = img.permute(1, 2, 0).numpy()
    img = (img * 255).astype(np.uint8)

    pred_np = pred.detach().cpu().numpy().astype(np.uint8) * 255
    gt_np = gt.detach().cpu().numpy().astype(np.uint8) * 255

    Image.fromarray(img).save(os.path.join(save_dir, f"{idx:05d}_image.png"))
    Image.fromarray(pred_np).save(os.path.join(save_dir, f"{idx:05d}_pred.png"))
    Image.fromarray(gt_np).save(os.path.join(save_dir, f"{idx:05d}_gt.png"))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--config", type=str, default="configs/massroad.yaml")
    parser.add_argument("--ckpt", type=str, default="work_dirs/semflow_massroad/checkpoint-22140/model.safetensors")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--valstep", type=int, default=25)
    parser.add_argument("--rgb_thresh", type=float, default=0.5)
    parser.add_argument("--postprocess", action="store_true")
    parser.add_argument("--min_area", type=int, default=64)
    parser.add_argument("--close_iter", type=int, default=1)
    parser.add_argument("--open_iter", type=int, default=0)
    parser.add_argument("--save_vis", action="store_true")
    parser.add_argument("--vis_dir", type=str, default="work_dirs/semflow_massroad/eval_vis")
    parser.add_argument("--max_batches", type=int, default=-1)

    args_cli = parser.parse_args()

    args = OmegaConf.load(args_cli.config)

    args.transformation.size = args.env.size
    args.pretrain_model = "dataset/pretrain/stable-diffusion-v1-5"
    args.vae_path = "dataset/pretrain/stable-diffusion-v1-5/vae"

    device = torch.device(args_cli.device if torch.cuda.is_available() else "cpu")
    weight_dtype = torch.float32

    print("========== SemFlow MassRoad Evaluation ==========")
    print(f"Config     : {args_cli.config}")
    print(f"Checkpoint : {args_cli.ckpt}")
    print(f"Device     : {device}")
    print(f"Val steps  : {args_cli.valstep}")
    print(f"RGB thresh : {args_cli.rgb_thresh}")
    print("Only loading val dataloader.")
    print("=================================================")

    val_loader = pr_val_dataloader(args)

    vae = AutoencoderKL.from_pretrained(args.vae_path, revision=None)
    unet = UNet2DConditionModel.from_pretrained(args.pretrain_model, subfolder="unet", revision=None)

    load_unet_checkpoint(unet, args_cli.ckpt)

    vae.requires_grad_(False)
    unet.requires_grad_(False)

    vae.to(device=device, dtype=weight_dtype)
    unet.to(device=device, dtype=weight_dtype)

    vae.eval()
    unet.eval()

    null_condition = sd_null_condition(args.pretrain_model)
    null_condition = null_condition.to(device=device, dtype=weight_dtype)

    timesteps = torch.arange(1, 1000, 1000 // args_cli.valstep).to(device=device).long()
    timesteps = timesteps.reshape(len(timesteps), -1).flip([0, 1]).squeeze(1)

    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_tn = 0

    sample_idx = 0

    for batch_idx, data in enumerate(tqdm(val_loader, desc="Evaluating val")):
        if args_cli.max_batches > 0 and batch_idx >= args_cli.max_batches:
            break

        images = data["image"].to(device=device, dtype=weight_dtype)

        gt = data["gt_semseg"]
        if isinstance(gt, list):
            gt = torch.stack(gt, dim=0)
        gt = gt.to(device=device)

        if gt.dim() == 4:
            gt = gt.squeeze(1)

        gt_road = gt > 0

        rgb_latents = vae.encode(images).latent_dist.mode() * vae.scaling_factor

        bsz = rgb_latents.shape[0]
        prompt_embeds = null_condition.repeat(bsz, 1, 1)

        pred_latents, _ = pipeline_rf(
            timesteps=timesteps,
            unet=unet,
            z0=rgb_latents,
            encoder_hidden_states=prompt_embeds,
            blank_feat=null_condition,
            guidance_scale=1.0,
            unet_added_conditions=None,
        )

        decoded = vae.decode(pred_latents.to(weight_dtype)).sample

        decoded_01 = (decoded * 0.5 + 0.5).clamp(0, 1)

        # Your MassRoad semantic image is:
        # background = black, road = white.
        # Therefore road can be obtained by thresholding brightness.
        brightness = decoded_01.mean(dim=1)
        pred_road = brightness > args_cli.rgb_thresh
        if args_cli.postprocess:
            processed = []
            for i in range(pred_road.shape[0]):
                processed.append(
                    postprocess_mask(
                        pred_road[i],
                        min_area=args_cli.min_area,
                        close_iter=args_cli.close_iter,
                        open_iter=args_cli.open_iter,
                    )
                )
            pred_road = torch.stack(processed, dim=0)
        tp, fp, fn, tn = compute_stats(pred_road, gt_road)

        total_tp += tp
        total_fp += fp
        total_fn += fn
        total_tn += tn

        if args_cli.save_vis:
            for i in range(images.shape[0]):
                save_debug_images(
                    image=images[i],
                    pred=pred_road[i],
                    gt=gt_road[i],
                    save_dir=args_cli.vis_dir,
                    idx=sample_idx,
                )
                sample_idx += 1

    road_iou, bg_iou, miou, f1, precision, recall, acc = compute_metrics(
        total_tp, total_fp, total_fn, total_tn
    )

    print("\n========== SemFlow MassRoad Val Evaluation ==========")
    print(f"Checkpoint      : {args_cli.ckpt}")
    print(f"Val samples     : {len(val_loader.dataset)}")
    print(f"Val steps       : {args_cli.valstep}")
    print(f"RGB threshold   : {args_cli.rgb_thresh}")
    print("-----------------------------------------------------")
    print(f"Road IoU        : {road_iou:.6f}")
    print(f"Background IoU  : {bg_iou:.6f}")
    print(f"mIoU            : {miou:.6f}")
    print(f"F1 / Dice       : {f1:.6f}")
    print(f"Precision       : {precision:.6f}")
    print(f"Recall          : {recall:.6f}")
    print(f"Accuracy        : {acc:.6f}")
    print("-----------------------------------------------------")
    print(f"TP={total_tp}, FP={total_fp}, FN={total_fn}, TN={total_tn}")
    print("=====================================================")


if __name__ == "__main__":
    main()