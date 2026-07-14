import argparse
import copy
from copy import deepcopy
import logging
import os
from pathlib import Path
from collections import OrderedDict
import json
import math
import traceback

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from tqdm.auto import tqdm
from torch.utils.data import DataLoader
from torchvision.utils import make_grid

from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed

from torch.profiler import profile, record_function, ProfilerActivity, schedule, tensorboard_trace_handler

from models.sit import SiT_models
from loss_dit import DenoisingLoss
from dataset import LatentDataset
from diffusers.models import AutoencoderKL
from samplers import euler_sampler

logger = get_logger(__name__)


def array2grid(x):
    nrow = round(math.sqrt(x.size(0)))
    x = make_grid(x.clamp(0, 1), nrow=nrow, value_range=(0, 1))
    x = x.mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to('cpu', torch.uint8).numpy()
    return x


@torch.no_grad()
def sample_posterior(moments, latents_scale=1., latents_bias=0.):
    mean, std = torch.chunk(moments, 2, dim=1)
    z = mean + std * torch.randn_like(mean)
    z = z * latents_scale + latents_bias
    return z


@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(model.named_parameters())
    for name, param in model_params.items():
        name = name.replace("module.", "")
        ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)


def create_logger(logging_dir):
    logging.basicConfig(
        level=logging.INFO,
        format='[\033[34m%(asctime)s\033[0m] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[logging.StreamHandler(), logging.FileHandler(f"{logging_dir}/log.txt")]
    )
    return logging.getLogger(__name__)


def requires_grad(model, flag=True):
    for p in model.parameters():
        p.requires_grad = flag


#################################################################################
#                                  Training Loop                                #
#################################################################################

def main(args):
    logging_dir = Path(args.output_dir, args.logging_dir)
    accelerator_project_config = ProjectConfiguration(
        project_dir=args.output_dir, logging_dir=logging_dir
    )

    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=accelerator_project_config,
        kwargs_handlers=[ddp_kwargs],
    )

    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)
        save_dir = os.path.join(args.output_dir, args.exp_name)
        os.makedirs(save_dir, exist_ok=True)
        args_dict = vars(args)
        json_dir = os.path.join(save_dir, "args.json")
        with open(json_dir, 'w') as f:
            json.dump(args_dict, f, indent=4)
        checkpoint_dir = f"{save_dir}/checkpoints"
        os.makedirs(checkpoint_dir, exist_ok=True)
        logger = create_logger(save_dir)
        logger.info(f"Experiment directory created at {save_dir}")

        # Log all training parameters
        logger.info("=" * 60)
        logger.info("Training Configuration (DiT-only, no REPA):")
        for key, value in sorted(args_dict.items()):
            logger.info(f"  {key}: {value}")
        logger.info("=" * 60)

    device = accelerator.device
    if torch.backends.mps.is_available():
        accelerator.native_amp = False
    if args.seed is not None:
        set_seed(args.seed + accelerator.process_index)

    # Create model (no projectors)
    assert args.resolution % 8 == 0, "Image size must be divisible by 8 (for the VAE encoder)."
    latent_size = args.resolution // 8

    block_kwargs = {"fused_attn": args.fused_attn, "qk_norm": args.qk_norm}
    model = SiT_models[args.model](
        input_size=latent_size,
        num_classes=args.num_classes,
        use_cfg=(args.cfg_prob > 0),
        learn_sigma=args.learn_sigma,
        z_dims=[],
        encoder_depth=0,
        gradient_checkpointing=args.gradient_checkpointing,
        **block_kwargs
    )

    model = model.to(device)
    ema = deepcopy(model).to(device)
    if args.vae_path:
        vae = AutoencoderKL.from_pretrained(args.vae_path).to(device)
    else:
        vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(device)
    requires_grad(ema, False)

    latents_scale = torch.tensor(
        [0.18215, 0.18215, 0.18215, 0.18215]
    ).view(1, 4, 1, 1).to(device)
    latents_bias = torch.tensor(
        [0., 0., 0., 0.]
    ).view(1, 4, 1, 1).to(device)

    # Create loss function (denoising only)
    loss_fn = DenoisingLoss(
        prediction=args.prediction,
        path_type=args.path_type,
        weighting=args.weighting,
    )

    if accelerator.is_main_process:
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(f"SiT Total Parameters: {total_params:,}")
        logger.info(f"SiT Trainable Parameters: {trainable_params:,}")
        logger.info(f"Number of processes: {accelerator.num_processes}")
        logger.info(f"Mixed precision: {args.mixed_precision}")
        logger.info(f"Gradient accumulation steps: {args.gradient_accumulation_steps}")
        logger.info(f"Effective batch size: {args.batch_size * args.gradient_accumulation_steps}")

    # Setup optimizer
    if args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )

    # Setup data
    train_dataset = LatentDataset(args)
    local_batch_size = int(args.batch_size // accelerator.num_processes)
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=local_batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )
    if accelerator.is_main_process:
        logger.info(f"Dataset contains {len(train_dataset):,} images ({args.data_dir})")

    # Prepare models for training
    update_ema(ema, model, decay=0)
    model.train()
    ema.eval()

    # Resume
    global_step = 0
    resume_path = None
    if args.resume_ckpt:
        resume_path = args.resume_ckpt
    elif args.resume_step > 0:
        ckpt_name = str(args.resume_step).zfill(7) + '.pt'
        resume_path = f'{os.path.join(args.output_dir, args.exp_name)}/checkpoints/{ckpt_name}'

    if resume_path is not None:
        ckpt = torch.load(resume_path, map_location='cpu', weights_only=False)
        model.load_state_dict(ckpt['model'])
        ema.load_state_dict(ckpt['ema'])
        optimizer.load_state_dict(ckpt['opt'])
        global_step = ckpt['steps']
        if accelerator.is_main_process:
            logger.info(f"Resumed from checkpoint: {resume_path} (step {global_step})")

    model, optimizer, train_dataloader = accelerator.prepare(
        model, optimizer, train_dataloader
    )

    # Initialize TensorBoard tracker
    tb_writer = None
    if accelerator.is_main_process:
        tracker_config = vars(copy.deepcopy(args))
        accelerator.init_trackers(
            project_name=args.exp_name,
            config=tracker_config,
        )
        if args.report_to == "tensorboard":
            tb_tracker = accelerator.get_tracker("tensorboard")
            tb_writer = tb_tracker.writer

    progress_bar = tqdm(
        range(0, args.max_train_steps),
        initial=global_step,
        desc="Steps",
        disable=not accelerator.is_local_main_process,
    )

    # Prepare visual sampling inputs
    sample_batch_size = 64 // accelerator.num_processes
    gt_xs, _ = next(iter(train_dataloader))
    gt_xs = gt_xs[:sample_batch_size]
    gt_xs = sample_posterior(
        gt_xs.to(device), latents_scale=latents_scale, latents_bias=latents_bias
    )
    ys = torch.randint(1000, size=(sample_batch_size,), device=device)
    n = ys.size(0)
    xT = torch.randn((n, 4, latent_size, latent_size), device=device)

    # Training loop
    grad_norm = torch.tensor(0.0, device=device)
    try:
        for epoch in range(args.epochs):
            model.train()
            for x, y in train_dataloader:
                x = x.squeeze(dim=1).to(device)
                y = y.to(device)

                if args.legacy:
                    drop_ids = torch.rand(y.shape[0], device=y.device) < args.cfg_prob
                    labels = torch.where(drop_ids, args.num_classes, y)
                else:
                    labels = y

                with torch.no_grad():
                    x = sample_posterior(x, latents_scale=latents_scale, latents_bias=latents_bias)

                with accelerator.accumulate(model):
                    model_kwargs = dict(y=labels)
                    denoising_loss = loss_fn(model, x, model_kwargs)
                    loss = denoising_loss.mean()

                    # MoE auxiliary load balancing loss
                    raw_model = model.module if hasattr(model, 'module') else model
                    if hasattr(raw_model, 'aux_loss') and raw_model.aux_loss is not None:
                        loss = loss + args.aux_loss_coeff * raw_model.aux_loss

                    accelerator.backward(loss)
                    if accelerator.sync_gradients:
                        params_to_clip = model.parameters()
                        grad_norm = accelerator.clip_grad_norm_(params_to_clip, args.max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                    if accelerator.sync_gradients:
                        update_ema(ema, model)

                if accelerator.sync_gradients:
                    progress_bar.update(1)
                    global_step += 1

                    # Checkpoint saving
                    if global_step % args.checkpointing_steps == 0 and global_step > 0:
                        if accelerator.is_main_process:
                            checkpoint = {
                                "model": model.module.state_dict(),
                                "ema": ema.state_dict(),
                                "opt": optimizer.state_dict(),
                                "args": args,
                                "steps": global_step,
                            }
                            checkpoint_path = f"{checkpoint_dir}/{global_step:07d}.pt"
                            torch.save(checkpoint, checkpoint_path)
                            logger.info(f"Saved checkpoint to {checkpoint_path}")

                    # Visual sampling
                    if global_step == 1 or (global_step % args.sampling_steps == 0 and global_step > 0):
                        with torch.no_grad():
                            samples = euler_sampler(
                                model, xT, ys,
                                num_steps=50, cfg_scale=4.0,
                                guidance_low=0., guidance_high=1.,
                                path_type=args.path_type, heun=False,
                            ).to(torch.float32)
                            samples = vae.decode((samples - latents_bias) / latents_scale).sample
                            gt_samples = vae.decode((gt_xs - latents_bias) / latents_scale).sample
                            samples = (samples + 1) / 2.
                            gt_samples = (gt_samples + 1) / 2.
                        out_samples = accelerator.gather(samples.to(torch.float32))
                        gt_samples = accelerator.gather(gt_samples.to(torch.float32))
                        if accelerator.is_main_process:
                            sample_grid = make_grid(out_samples.clamp(0, 1), nrow=8)
                            gt_grid = make_grid(gt_samples.clamp(0, 1), nrow=8)
                            if tb_writer is not None:
                                tb_writer.add_image("samples", sample_grid, global_step=global_step)
                                tb_writer.add_image("gt_samples", gt_grid, global_step=global_step)
                            else:
                                accelerator.log({
                                    "samples": sample_grid,
                                    "gt_samples": gt_grid,
                                }, step=global_step)
                        logging.info("Generating EMA samples done.")

                # Log metrics
                loss_val = accelerator.gather(loss.detach()).mean().item()
                grad_norm_val = accelerator.gather(grad_norm).mean().item()
                logs = {
                    "loss": loss_val,
                    "grad_norm": grad_norm_val,
                }
                if hasattr(raw_model, 'aux_loss') and raw_model.aux_loss is not None:
                    logs["aux_loss"] = raw_model.aux_loss.item()
                progress_bar.set_postfix(**logs)
                accelerator.log(logs, step=global_step)

                if global_step % 100 == 0 and accelerator.is_main_process:
                    logger.info(f"Step {global_step}: loss={loss_val:.6f}, "
                                f"grad_norm={grad_norm_val:.4f}")

                if global_step >= args.max_train_steps:
                    break
            if global_step >= args.max_train_steps:
                break

    except Exception as e:
        if accelerator.is_main_process:
            logger.error(f"Training failed at step {global_step}: {e}")
            logger.error(traceback.format_exc())
        raise

    model.eval()
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        logger.info("Done!")
    accelerator.end_training()


def parse_args(input_args=None):
    parser = argparse.ArgumentParser(description="DiT/SiT Training (no REPA)")

    # logging
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--exp_name", type=str, required=True)
    parser.add_argument("--logging_dir", type=str, default="logs")
    parser.add_argument("--report_to", type=str, default="tensorboard")
    parser.add_argument("--sampling_steps", type=int, default=50000)
    parser.add_argument("--resume_step", type=int, default=0)
    parser.add_argument("--resume_ckpt", type=str, default='',
                        help="Path to a .pt checkpoint file to resume training from")

    # model
    parser.add_argument("--model", type=str, default="SiT-XL/2", choices=SiT_models.keys())
    parser.add_argument("--num_classes", type=int, default=1000)
    parser.add_argument("--fused_attn", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--qk_norm", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--learn_sigma", action=argparse.BooleanOptionalAction, default=True,
                        help="Predict sigma (doubles out_channels, matches original SiT)")
    parser.add_argument("--vae_path", type=str, default='/data_yanhao/hf_models/stabilityai/sd-vae-ft-mse',
                        help="Local path to a pretrained VAE (default: download stabilityai/sd-vae-ft-mse)")

    # dataset
    parser.add_argument("--data_dir", type=str, default="/data_yanhao/ImageNet/")
    parser.add_argument("--resolution", type=int, choices=[256, 512], default=256)
    parser.add_argument("--batch_size", type=int, default=256)

    # precision
    parser.add_argument("--allow_tf32", action="store_true")
    parser.add_argument("--mixed_precision", type=str, default="fp16", choices=["no", "fp16", "bf16"])

    # optimization
    parser.add_argument("--epochs", type=int, default=1400)
    parser.add_argument("--max_train_steps", type=int, default=400000)
    parser.add_argument("--checkpointing_steps", type=int, default=50000)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--adam_beta1", type=float, default=0.9)
    parser.add_argument("--adam_beta2", type=float, default=0.999)
    parser.add_argument("--adam_weight_decay", type=float, default=0.)
    parser.add_argument("--adam_epsilon", type=float, default=1e-08)
    parser.add_argument("--max_grad_norm", default=1.0, type=float)

    # seed
    parser.add_argument("--seed", type=int, default=0)

    # cpu
    parser.add_argument("--num_workers", type=int, default=16)

    # loss
    parser.add_argument("--path_type", type=str, default="linear", choices=["linear", "cosine"])
    parser.add_argument("--prediction", type=str, default="v", choices=["v"])
    parser.add_argument("--cfg_prob", type=float, default=0.1)
    parser.add_argument("--weighting", default="uniform", type=str)
    parser.add_argument("--legacy", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--aux_loss_coeff", type=float, default=0.01,
                        help="Weight for MoE load balancing auxiliary loss (only used with MoE models)")
    parser.add_argument("--gradient_checkpointing", action="store_true",
                        help="Enable gradient checkpointing to reduce memory (trades ~30% more compute for ~5x less memory)")

    if input_args is not None:
        args = parser.parse_args(input_args)
    else:
        args = parser.parse_args()

    return args


if __name__ == "__main__":
    args = parse_args()
    main(args)

# MOE-XL/2
# 200k 9.33 300k  5.89 400k

# SMOE-XL/2
# 200k 

# SiT-XL/2
# 200k 9.2 300k 6.2 400k 