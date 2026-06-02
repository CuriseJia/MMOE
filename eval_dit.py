"""
Evaluate FID for a SiT/DiT checkpoint using pytorch-fid.

Generates samples with DDP, saves to disk, then computes FID via
pytorch-fid's Inception V3 (TF-ported) — the academic standard.

Usage (single GPU):
    python eval_dit.py \
        --ckpt results/my_exp/checkpoints/0100000.pt \
        --ref-path /path/to/real_images_or_stats.npz

Usage (multi-GPU):
    torchrun --nproc_per_node=8 eval_dit.py \
        --ckpt results/my_exp/checkpoints/0100000.pt \
        --ref-path /path/to/real_images_or_stats.npz

Preparing reference stats (one-time):
    python -m pytorch_fid --save-stats /path/to/imagenet256_images ref_stats.npz
"""
import argparse
import math
import os
import shutil
import time

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from tqdm import tqdm

from diffusers.models import AutoencoderKL
from models.sit import SiT_models
from samplers import euler_sampler, euler_maruyama_sampler


def setup_distributed():
    if "RANK" in os.environ:
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
    else:
        rank = 0
        world_size = 1
    return rank, world_size


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


def _rank_done_file(sample_dir, rank):
    return os.path.join(sample_dir, f".rank_done_{rank}")


@torch.no_grad()
def main(args):
    torch.backends.cuda.matmul.allow_tf32 = args.tf32

    rank, world_size = setup_distributed()
    device = torch.device(f"cuda:{rank % torch.cuda.device_count()}"
                          if torch.cuda.is_available() else "cpu")
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed * world_size + rank)

    if rank == 0:
        print(f"World size: {world_size}, Device: {device}")
        print(f"Loading checkpoint: {args.ckpt}")

    # Load checkpoint
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    ckpt_args = ckpt.get("args", None)
    train_step = ckpt.get("steps", "unknown")

    # Resolve model config
    model_name = args.model or (getattr(ckpt_args, "model", None) if ckpt_args else None) or "SiT-XL/2"
    resolution = args.resolution or (getattr(ckpt_args, "resolution", None) if ckpt_args else None) or 256
    num_classes = args.num_classes or (getattr(ckpt_args, "num_classes", None) if ckpt_args else None) or 1000
    fused_attn = getattr(ckpt_args, "fused_attn", True) if ckpt_args else True
    qk_norm = getattr(ckpt_args, "qk_norm", False) if ckpt_args else False
    path_type = args.path_type or (getattr(ckpt_args, "path_type", None) if ckpt_args else None) or "linear"

    latent_size = resolution // 8

    if rank == 0:
        print(f"Checkpoint trained for {train_step} steps")
        print(f"Model: {model_name}, Resolution: {resolution}, Classes: {num_classes}")
        print(f"Path type: {path_type}, Sampler: {args.mode}, Steps: {args.num_steps}")
        print(f"CFG scale: {args.cfg_scale}, Num samples: {args.num_fid_samples}")

    # Extract state_dict (prefer EMA)
    if args.use_ema and "ema" in ckpt:
        state_dict = ckpt["ema"]
        weight_source = "EMA"
    elif "model" in ckpt:
        state_dict = ckpt["model"]
        weight_source = "model (no EMA)"
    else:
        state_dict = ckpt
        weight_source = "raw state_dict"

    in_channels = args.in_channels
    if in_channels is None:
        if ckpt_args and hasattr(ckpt_args, "in_channels"):
            in_channels = ckpt_args.in_channels
        elif "x_embedder.proj.weight" in state_dict:
            in_channels = state_dict["x_embedder.proj.weight"].shape[1]
        else:
            in_channels = 4

    learn_sigma = args.learn_sigma
    if learn_sigma is None:
        if ckpt_args and hasattr(ckpt_args, "learn_sigma"):
            learn_sigma = ckpt_args.learn_sigma
        elif "final_layer.linear.weight" in state_dict:
            final_out = state_dict["final_layer.linear.weight"].shape[0]
            patch_size = 2
            learn_sigma = (final_out == patch_size * patch_size * in_channels * 2)
        else:
            learn_sigma = True

    if rank == 0:
        print(f"Using in_channels={in_channels}, learn_sigma={learn_sigma}")

    block_kwargs = {"fused_attn": fused_attn, "qk_norm": qk_norm}
    model = SiT_models[model_name](
        input_size=latent_size,
        in_channels=in_channels,
        num_classes=num_classes,
        use_cfg=True,
        learn_sigma=learn_sigma,
        z_dims=[],
        encoder_depth=0,
        **block_kwargs,
    ).to(device)

    model.load_state_dict(state_dict)
    if rank == 0:
        print(f"Loaded {weight_source} weights")
    model.eval()

    if rank == 0:
        total_params = sum(p.numel() for p in model.parameters())
        print(f"Model parameters: {total_params:,}")

    # Load VAE
    if args.vae_path:
        vae = AutoencoderKL.from_pretrained(args.vae_path).to(device)
    else:
        vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(device)
    vae.eval()

    latents_scale = torch.tensor([0.18215] * 4).view(1, 4, 1, 1).to(device)
    latents_bias = torch.tensor([0.0] * 4).view(1, 4, 1, 1).to(device)

    # Create output folder for generated images
    sample_dir = args.sample_dir
    if rank == 0:
        os.makedirs(sample_dir, exist_ok=True)
        for r in range(world_size):
            done_file = _rank_done_file(sample_dir, r)
            if os.path.exists(done_file):
                os.remove(done_file)
        print(f"Saving generated images to {sample_dir}")
    if world_size > 1:
        dist.barrier()

    # Determine per-GPU workload
    n = args.batch_size
    global_batch_size = n * world_size
    total_samples = int(math.ceil(args.num_fid_samples / global_batch_size) * global_batch_size)
    samples_needed_this_gpu = total_samples // world_size
    iterations = samples_needed_this_gpu // n

    if rank == 0:
        print(f"Total images to generate: {total_samples}")
        print(f"Per GPU: {samples_needed_this_gpu} samples, {iterations} iterations of batch {n}")

    pbar = tqdm(range(iterations), desc="Generating", disable=(rank != 0))
    total = 0
    for _ in pbar:
        z = torch.randn(n, 4, latent_size, latent_size, device=device)
        y = torch.randint(0, num_classes, (n,), device=device)

        sampling_kwargs = dict(
            model=model,
            latents=z,
            y=y,
            num_steps=args.num_steps,
            heun=args.heun,
            cfg_scale=args.cfg_scale,
            guidance_low=args.guidance_low,
            guidance_high=args.guidance_high,
            path_type=path_type,
            reverse=args.reverse_time,
        )

        if args.mode == "sde":
            samples = euler_maruyama_sampler(**sampling_kwargs).to(torch.float32)
        else:
            samples = euler_sampler(**sampling_kwargs).to(torch.float32)

        samples = vae.decode((samples - latents_bias) / latents_scale).sample
        samples = torch.clamp(255. * (samples + 1) / 2., 0, 255)
        samples = samples.permute(0, 2, 3, 1).to("cpu", dtype=torch.uint8).numpy()

        for i, sample in enumerate(samples):
            index = i * world_size + rank + total
            Image.fromarray(sample).save(f"{sample_dir}/{index:06d}.png")
        total += global_batch_size

    # Use file-based rendezvous instead of another NCCL barrier.
    # This avoids collective timeout when one rank lags or fails near teardown.
    done_file = _rank_done_file(sample_dir, rank)
    with open(done_file, "w", encoding="utf-8") as f:
        f.write("done\n")

    if world_size > 1:
        if rank == 0:
            wait_start = time.time()
            while True:
                all_done = all(os.path.exists(_rank_done_file(sample_dir, r)) for r in range(world_size))
                if all_done:
                    break
                if time.time() - wait_start > args.sync_timeout:
                    missing = [str(r) for r in range(world_size)
                               if not os.path.exists(_rank_done_file(sample_dir, r))]
                    raise RuntimeError(
                        f"Timeout waiting ranks to finish generation. Missing done files from ranks: {', '.join(missing)}"
                    )
                time.sleep(2)
        # Ensure all ranks tear down NCCL before FID computation.
        cleanup_distributed()
        if rank != 0:
            return

    # Compute FID on rank 0 using pytorch-fid
    if rank == 0:
        from pytorch_fid.fid_score import calculate_fid_given_paths

        print(f"\nComputing FID using pytorch-fid...")
        print(f"  Generated: {sample_dir}")
        print(f"  Reference: {args.ref_path}")

        fid_score = calculate_fid_given_paths(
            paths=[sample_dir, args.ref_path],
            batch_size=args.fid_batch_size,
            device=device,
            dims=2048,
            num_workers=args.num_workers,
        )

        print("=" * 50)
        print(f"Checkpoint:   {args.ckpt}")
        print(f"Train step:   {train_step}")
        print(f"Model:        {model_name}")
        print(f"Sampler:      {args.mode}, {args.num_steps} steps")
        print(f"CFG scale:    {args.cfg_scale}")
        print(f"Num samples:  {args.num_fid_samples}")
        print(f"FID:          {fid_score:.4f}")
        print("=" * 50)

    torch.cuda.empty_cache()
    cleanup_distributed()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate FID for DiT/SiT checkpoints")

    # checkpoint
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--use-ema", action=argparse.BooleanOptionalAction, default=True)

    # reference (folder of real images, or .npz from: python -m pytorch_fid --save-stats)
    parser.add_argument("--ref_path", type=str, default='/data_yanhao/ImageNet/VIRTUAL_imagenet256_labeled.npz',
                        help="Real image folder or .npz stats file (computed by pytorch-fid)")

    # model
    parser.add_argument("--model", type=str, default='', choices=list(SiT_models.keys()))
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--resolution", type=int, choices=[256, 512], default=256)
    parser.add_argument("--in-channels", type=int, default=4)
    parser.add_argument("--learn-sigma", action=argparse.BooleanOptionalAction, default=None)

    # VAE
    parser.add_argument("--vae_path", type=str, default='/data_yanhao/hf_models/stabilityai/sd-vae-ft-mse')

    # sampling
    parser.add_argument("--mode", type=str, default="ode", choices=["ode", "sde"])
    parser.add_argument("--num_steps", type=int, default=50)
    parser.add_argument("--cfg_scale", type=float, default=1.5)
    parser.add_argument("--heun", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--guidance_low", type=float, default=0.0)
    parser.add_argument("--guidance_high", type=float, default=1.0)
    parser.add_argument("--path_type", type=str, default=None, choices=["linear", "cosine"])

    # evaluation
    parser.add_argument("--num_fid_samples", type=int, default=50000)
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Batch size for image generation")
    parser.add_argument("--fid_batch_size", type=int, default=64,
                        help="Batch size for Inception feature extraction")
    parser.add_argument("--num_workers", type=int, default=16)
    parser.add_argument("--sample_dir", type=str, default="fid_samples_tmp",
                        help="Directory to save generated images")
    parser.add_argument("--sync_timeout", type=int, default=3600,
                        help="Timeout (seconds) waiting all ranks to finish image generation")

    # time convention
    parser.add_argument("--reverse_time", action=argparse.BooleanOptionalAction, default=False,
                        help="Use original SiT time convention (t=0 noise, t=1 data). "
                             "Required for checkpoints from github.com/willisma/SiT")

    # misc
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tf32", action=argparse.BooleanOptionalAction, default=True)

    args = parser.parse_args()
    main(args)
