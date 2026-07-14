"""
MoE Expert Routing Visualization for SiT-MoE models.

Analyzes expert routing behavior during diffusion inference:
  1. Single-input routing consistency across denoising steps
  2. Class-dependent expert bias
  3. Aggregate expert activation statistics over many images

Usage:
    python visualization.py --ckpt path/to/checkpoint.pt --run all
    python visualization.py --ckpt path/to/checkpoint.pt --run 1
    python visualization.py --ckpt path/to/checkpoint.pt --run 3 --num-samples 10000
"""

import argparse
import math
import os

import numpy as np
import torch
from tqdm import tqdm

from models.sit import SiT_models


# ─── ImageNet class names ────────────────────────────────────────────────────

def load_imagenet_class_names():
    """Load ImageNet class descriptions via timm."""
    try:
        from timm.data import ImageNetInfo
        info = ImageNetInfo()
        return [info.index_to_description(i) for i in range(info.num_classes())]
    except Exception:
        return [f"class_{i}" for i in range(1000)]


# ─── Routing Logger ──────────────────────────────────────────────────────────

class MoERoutingLogger:
    """Captures expert routing decisions via forward hooks on MoE gates."""

    def __init__(self, model):
        self.hooks = []
        self.step_routing = {}   # step_idx -> {block_idx -> LongTensor(n_images, T, top_k)}
        self.num_experts = None
        self.top_k = None
        self._register_hooks(model)

    def _register_hooks(self, model):
        for i, block in enumerate(model.blocks):
            if not hasattr(block, 'mlp') or not hasattr(block.mlp, 'gate'):
                continue
            gate = block.mlp.gate
            if self.num_experts is None:
                self.num_experts = gate.num_experts
                self.top_k = gate.top_k
            hook = gate.register_forward_hook(self._make_hook(i))
            self.hooks.append(hook)

    def _make_hook(self, block_idx):
        def hook_fn(module, input, output):
            # output = (topk_scores, topk_indices, aux_loss)
            topk_indices = output[1].detach().cpu()
            self._current[block_idx] = topk_indices
        return hook_fn

    def begin_step(self, batch_size=None):
        self._current = {}
        self._batch_size = batch_size

    def end_step(self, step_idx, n_cond=None):
        """Store routing for this step. Reshape to (B, T, top_k)."""
        block_data = {}
        for block_idx, indices in self._current.items():
            # indices: (B*T, top_k) -> reshape to (B, T, top_k)
            if indices.dim() == 2 and self._batch_size is not None:
                top_k = indices.shape[1]
                T = indices.shape[0] // self._batch_size
                indices = indices[:self._batch_size * T].view(self._batch_size, T, top_k)
            if n_cond is not None and indices.shape[0] > n_cond:
                indices = indices[:n_cond]
            block_data[block_idx] = indices
        self.step_routing[step_idx] = block_data

    def remove(self):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()

    def get_routing_tensor(self, step_idx, block_idx):
        """Returns tensor of shape (n_images, T, top_k)."""
        return self.step_routing.get(step_idx, {}).get(block_idx)


# ─── Model Loading ───────────────────────────────────────────────────────────

def load_model(ckpt_path, model_name=None, device="cuda"):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt_args = ckpt.get("args", None)
    train_step = ckpt.get("steps", "unknown")

    resolved_name = model_name or (getattr(ckpt_args, "model", None) if ckpt_args else None) or "SiT-XL/2"
    resolution = getattr(ckpt_args, "resolution", 256) if ckpt_args else 256
    num_classes = getattr(ckpt_args, "num_classes", 1000) if ckpt_args else 1000
    fused_attn = getattr(ckpt_args, "fused_attn", True) if ckpt_args else True
    qk_norm = getattr(ckpt_args, "qk_norm", False) if ckpt_args else False

    # Weight source: prefer EMA
    if "ema" in ckpt:
        state_dict = ckpt["ema"]
    elif "model" in ckpt:
        state_dict = ckpt["model"]
    else:
        state_dict = ckpt

    # Infer in_channels / learn_sigma from state dict
    in_channels = 4
    if "x_embedder.proj.weight" in state_dict:
        in_channels = state_dict["x_embedder.proj.weight"].shape[1]
    learn_sigma = True
    if "final_layer.linear.weight" in state_dict:
        final_out = state_dict["final_layer.linear.weight"].shape[0]
        learn_sigma = (final_out == 2 * 2 * in_channels * 2)

    latent_size = resolution // 8
    block_kwargs = {"fused_attn": fused_attn, "qk_norm": qk_norm}
    model = SiT_models[resolved_name](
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
    model.eval()

    info = {
        "name": resolved_name,
        "train_step": train_step,
        "resolution": resolution,
        "num_classes": num_classes,
        "latent_size": latent_size,
        "num_blocks": len(model.blocks),
        "num_experts": getattr(model, '_num_experts', None),
        "top_k": getattr(model, '_top_k', None),
    }
    return model, info


# ─── Denoising with Routing Capture ──────────────────────────────────────────

@torch.no_grad()
def denoise_with_logging(model, z, y, num_steps, logger):
    """Run Euler denoising and log routing at every step.

    Args:
        z: (B, C, H, W) initial noise
        y: (B,) class labels
    Returns:
        x: (B, C, H, W) denoised latent
    """
    device = z.device
    dtype = next(model.parameters()).dtype
    t_steps = torch.linspace(1, 0, num_steps + 1, dtype=torch.float64, device=device)
    x = z.to(torch.float64)

    for step_idx in range(num_steps):
        t_cur = t_steps[step_idx]
        t_next = t_steps[step_idx + 1]

        logger.begin_step(batch_size=x.size(0))

        t_input = torch.full((x.size(0),), t_cur, device=device, dtype=torch.float64)
        d = model(x.to(dtype), t_input.to(dtype), y=y)[0].to(torch.float64)

        logger.end_step(step_idx, n_cond=y.size(0))

        x = x + (t_next - t_cur) * d

    return x


# ─── Analysis 1: Single Input Routing Consistency ────────────────────────────

def analysis1_single_input(model, info, logger_factory, num_steps, device, output_dir):
    print("\n" + "=" * 60)
    print("Analysis 1: Single Input Routing Consistency")
    print("=" * 60)

    latent_size = info["latent_size"]
    num_blocks = info["num_blocks"]
    num_experts = info["num_experts"]
    top_k = info["top_k"]

    # Generate one sample
    z = torch.randn(1, 4, latent_size, latent_size, device=device)
    y = torch.tensor([0], device=device)  # class 0 = tench

    logger = logger_factory(model)
    denoise_with_logging(model, z, y, num_steps, logger)
    logger.remove()

    # Analyze routing stability per block
    lines = []
    lines.append(f"Model: {info['name']}, Steps: {num_steps}, Experts: {num_experts}, TopK: {top_k}")
    lines.append(f"Class: 0 (tench)\n")

    # For each block, show expert assignments at key steps
    sample_steps = list(range(0, num_steps, max(1, num_steps // 10)))
    if (num_steps - 1) not in sample_steps:
        sample_steps.append(num_steps - 1)

    for block_idx in range(num_blocks):
        # Collect expert assignment per step: for top_k experts, take the primary (first) one
        assignments = []
        for step_idx in range(num_steps):
            routing = logger.get_routing_tensor(step_idx, block_idx)
            if routing is not None:
                # routing: (1, T, top_k) -> take mode over T tokens for primary expert
                primary = routing[0, :, 0]  # (T,) primary expert per token
                assignments.append(primary)

        if not assignments:
            continue

        # Count how many tokens change primary expert between consecutive steps
        stable_count = 0
        for i in range(1, len(assignments)):
            if torch.equal(assignments[i], assignments[i - 1]):
                stable_count += 1
        stability = stable_count / max(len(assignments) - 1, 1)

        # Show expert distribution at selected steps
        step_strs = []
        for s in sample_steps:
            counts = torch.bincount(assignments[s], minlength=num_experts).tolist()
            dist_str = " ".join(f"E{e}:{c}" for e, c in enumerate(counts))
            step_strs.append(f"t={s:>3d}: [{dist_str}]")

        lines.append(f"Block {block_idx:2d} | stability={stability:.2f}")
        for ss in step_strs:
            lines.append(f"  {ss}")
        lines.append("")

    result = "\n".join(lines)
    print(result)

    out_path = os.path.join(output_dir, "analysis1_routing_detail.txt")
    with open(out_path, "w") as f:
        f.write(result)
    print(f"\nSaved to {out_path}")


# ─── Analysis 2: Class Bias ──────────────────────────────────────────────────

def analysis2_class_bias(model, info, logger_factory, num_steps, device, output_dir):
    print("\n" + "=" * 60)
    print("Analysis 2: Class-Dependent Expert Bias")
    print("=" * 60)

    latent_size = info["latent_size"]
    num_blocks = info["num_blocks"]
    num_experts = info["num_experts"]
    top_k = info["top_k"]

    class_names = load_imagenet_class_names()

    # Pick representative classes spread across ImageNet
    selected_classes = [0, 1, 7, 12, 45, 99, 150, 200, 281, 340, 404, 500, 600, 700, 800, 900, 950, 999]
    selected_classes = [c for c in selected_classes if c < info["num_classes"]]

    # Per-class, per-block, per-expert token count
    # class_expert_counts[class_id][block_idx][expert_idx] = total tokens
    class_expert_counts = {}

    for cls_id in tqdm(selected_classes, desc="Classes"):
        z = torch.randn(1, 4, latent_size, latent_size, device=device)
        y = torch.tensor([cls_id], device=device)

        logger = logger_factory(model)
        denoise_with_logging(model, z, y, num_steps, logger)
        logger.remove()

        block_counts = {}
        for block_idx in range(num_blocks):
            expert_counts = np.zeros(num_experts, dtype=np.int64)
            for step_idx in range(num_steps):
                routing = logger.get_routing_tensor(step_idx, block_idx)
                if routing is not None:
                    indices = routing[0]  # (T, top_k)
                    for k in range(top_k):
                        counts = torch.bincount(indices[:, k], minlength=num_experts).numpy()
                        expert_counts += counts
            block_counts[block_idx] = expert_counts
        class_expert_counts[cls_id] = block_counts

    # Output
    lines = []
    lines.append(f"Model: {info['name']}, Steps: {num_steps}, Experts: {num_experts}, TopK: {top_k}")
    lines.append(f"Classes tested: {len(selected_classes)}\n")

    # Summary: average normalized activation per class across all blocks
    lines.append("Per-class expert activation (averaged over all blocks, normalized):")
    lines.append(f"{'Class':<6s} {'Name':<30s} " + " ".join(f"{'E'+str(e):>8s}" for e in range(num_experts)))
    lines.append("-" * (38 + 9 * num_experts))

    for cls_id in selected_classes:
        # Aggregate across blocks
        total = np.zeros(num_experts, dtype=np.float64)
        for block_idx in range(num_blocks):
            counts = class_expert_counts[cls_id][block_idx].astype(np.float64)
            s = counts.sum()
            if s > 0:
                total += counts / s
        total /= num_blocks
        name = class_names[cls_id] if cls_id < len(class_names) else f"class_{cls_id}"
        name = name[:28]
        lines.append(f"{cls_id:<6d} {name:<30s} " + " ".join(f"{v:>8.4f}" for v in total))

    # Per-block detail for a few blocks
    lines.append("")
    sample_blocks = list(range(0, num_blocks, max(1, num_blocks // 4)))
    for block_idx in sample_blocks:
        lines.append(f"\nBlock {block_idx} expert activation:")
        lines.append(f"{'Class':<6s} {'Name':<30s} " + " ".join(f"{'E'+str(e):>8s}" for e in range(num_experts)))
        for cls_id in selected_classes:
            counts = class_expert_counts[cls_id][block_idx].astype(np.float64)
            s = counts.sum()
            normed = counts / s if s > 0 else counts
            name = class_names[cls_id] if cls_id < len(class_names) else f"class_{cls_id}"
            name = name[:28]
            lines.append(f"{cls_id:<6d} {name:<30s} " + " ".join(f"{v:>8.4f}" for v in normed))

    result = "\n".join(lines)
    print(result)

    out_path = os.path.join(output_dir, "analysis2_class_bias.txt")
    with open(out_path, "w") as f:
        f.write(result)
    print(f"\nSaved to {out_path}")


# ─── Analysis 3: Aggregate Statistics ────────────────────────────────────────

def analysis3_aggregate(model, info, logger_factory, num_steps, num_samples,
                        batch_size, device, output_dir, seed):
    print("\n" + "=" * 60)
    print(f"Analysis 3: Aggregate Expert Statistics ({num_samples} images)")
    print("=" * 60)

    latent_size = info["latent_size"]
    num_blocks = info["num_blocks"]
    num_experts = info["num_experts"]
    top_k = info["top_k"]
    num_classes = info["num_classes"]

    torch.manual_seed(seed)

    # Total token counts: [step][block][expert]
    total_counts = np.zeros((num_steps, num_blocks, num_experts), dtype=np.int64)
    # Per-class token counts: [class][block][expert] — for classes seen
    class_counts = {}  # class_id -> np.ndarray(num_blocks, num_experts)
    class_sample_count = {}  # class_id -> int

    n_batches = math.ceil(num_samples / batch_size)

    for batch_idx in tqdm(range(n_batches), desc="Processing"):
        start = batch_idx * batch_size
        end = min(start + batch_size, num_samples)
        bs = end - start

        z = torch.randn(bs, 4, latent_size, latent_size, device=device)
        y = torch.randint(0, num_classes, (bs,), device=device)

        logger = logger_factory(model)
        denoise_with_logging(model, z, y, num_steps, logger)
        logger.remove()

        for step_idx in range(num_steps):
            for block_idx in range(num_blocks):
                routing = logger.get_routing_tensor(step_idx, block_idx)
                if routing is None:
                    continue
                # routing: (bs, T, top_k)
                for k in range(top_k):
                    for e in range(num_experts):
                        total_counts[step_idx, block_idx, e] += (routing[:, :, k] == e).sum().item()

        # Per-class aggregation
        for i in range(bs):
            cls_id = y[i].item()
            if cls_id not in class_counts:
                class_counts[cls_id] = np.zeros((num_blocks, num_experts), dtype=np.int64)
                class_sample_count[cls_id] = 0
            class_sample_count[cls_id] += 1

            for step_idx in range(num_steps):
                for block_idx in range(num_blocks):
                    routing = logger.get_routing_tensor(step_idx, block_idx)
                    if routing is None:
                        continue
                    for k in range(top_k):
                        for e in range(num_experts):
                            class_counts[cls_id][block_idx, e] += (routing[i, :, k] == e).sum().item()

    # ─── Write output ─────────────────────────────────────────────────────
    class_names = load_imagenet_class_names()

    lines = []
    lines.append("# MoE Expert Routing Statistics")
    lines.append(f"# Model: {info['name']}, Train step: {info['train_step']}")
    lines.append(f"# Steps: {num_steps}, Samples: {num_samples}, Seed: {seed}")
    lines.append(f"# Blocks: {num_blocks}, Experts: {num_experts}, TopK: {top_k}")
    lines.append(f"# CFG: 1.0 (no CFG)")
    lines.append("")
    lines.append("# ─── Per-step, per-block expert token counts ───")
    lines.append(f"# Format: step  block  " + "  ".join(f"expert_{e}_count" for e in range(num_experts)))
    for step_idx in range(num_steps):
        for block_idx in range(num_blocks):
            counts_str = "  ".join(f"{total_counts[step_idx, block_idx, e]:>12d}" for e in range(num_experts))
            lines.append(f"{step_idx:>4d}  {block_idx:>5d}  {counts_str}")

    lines.append("")
    lines.append("# ─── Per-step expert count sum (all blocks) ───")
    lines.append(f"# Format: step  " + "  ".join(f"expert_{e}_count" for e in range(num_experts)))
    for step_idx in range(num_steps):
        sums = total_counts[step_idx].sum(axis=0)
        lines.append(f"{step_idx:>4d}  " + "  ".join(f"{sums[e]:>12d}" for e in range(num_experts)))

    # Per-class summary
    lines.append("")
    lines.append("# ─── Per-class expert activation (sum over all steps & blocks, normalized) ───")
    lines.append(f"# Format: class_id  class_name  " + "  ".join(f"expert_{e}_frac" for e in range(num_experts)))
    for cls_id in sorted(class_counts.keys()):
        counts = class_counts[cls_id].astype(np.float64)
        s = counts.sum()
        if s == 0:
            continue
        normed = counts.sum(axis=0) / s
        name = class_names[cls_id] if cls_id < len(class_names) else f"class_{cls_id}"
        name = name[:40]
        lines.append(f"{cls_id:>5d}  {name:<42s}  " + "  ".join(f"{v:>10.6f}" for v in normed))

    result = "\n".join(lines)
    print(result[:3000])
    if len(result) > 3000:
        print(f"\n... (truncated, full output saved to file)")

    out_path = os.path.join(output_dir, "analysis3_expert_stats.txt")
    with open(out_path, "w") as f:
        f.write(result)
    print(f"\nSaved to {out_path}")


# ─── Main ────────────────────────────────────────────────────────────────────

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    print(f"Loading checkpoint: {args.ckpt}")
    model, info = load_model(args.ckpt, model_name=args.model, device=device)
    print(f"Model: {info['name']}, Blocks: {info['num_blocks']}, "
          f"Experts: {info['num_experts']}, TopK: {info['top_k']}")

    if info["num_experts"] is None:
        print("ERROR: This model does not have MoE layers. Use a SiT-MoE or SiT-SMoE checkpoint.")
        return

    os.makedirs(args.output_dir, exist_ok=True)

    def logger_factory(m):
        return MoERoutingLogger(m)

    which = args.run
    if which in ("1", "all"):
        analysis1_single_input(model, info, logger_factory, args.num_steps, device, args.output_dir)
    if which in ("2", "all"):
        analysis2_class_bias(model, info, logger_factory, args.num_steps, device, args.output_dir)
    if which in ("3", "all"):
        analysis3_aggregate(model, info, logger_factory, args.num_steps,
                            args.num_samples, args.batch_size, device, args.output_dir, args.seed)

    print("\nDone.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MoE Expert Routing Visualization")

    parser.add_argument("--ckpt", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--model", type=str, default=None, help="Model name override")
    parser.add_argument("--output-dir", type=str, default="moe_vis_results")
    parser.add_argument("--num-steps", type=int, default=50, help="Number of denoising steps")
    parser.add_argument("--num-samples", type=int, default=10000, help="Number of images for analysis 3")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size for analysis 3")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run", type=str, default="all", choices=["1", "2", "3", "all"],
                        help="Which analysis to run")

    args = parser.parse_args()
    main(args)
