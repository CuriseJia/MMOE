"""
Compute quantitative MoE routing statistics for SiT MoE/MMOE checkpoints.

The script reports the table-ready metrics used in the routing analysis:
  - expert-load Gini coefficient
  - normalized load entropy
  - lightweight expert dispatch fraction
  - token-level step-to-step routing switch rates

It supports the older SiT-MoE/SiT-SMoE gates and the MoE++/MMOE router used by
SiT-MoE++ and SiT-ASMOE.
"""

import argparse
import csv
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from models.sit import SiT_models


def _clean_state_dict(state_dict):
    if not any(k.startswith("module.") for k in state_dict):
        return state_dict
    return {k.removeprefix("module."): v for k, v in state_dict.items()}


def _infer_num_experts(state_dict, model_name):
    for key, value in state_dict.items():
        if key.endswith("mlp.moe.gate.gate_map.weight") and value.ndim == 2:
            return int(value.shape[0])
    for key, value in state_dict.items():
        if key.endswith("mlp.gate.gate.weight") and value.ndim == 2:
            return int(value.shape[0])
    if "ASMOE" in model_name or "MoE++" in model_name:
        return 8
    if "SMoE" in model_name:
        return 3
    if "MoE" in model_name or "AMOE" in model_name:
        return 4
    return None


def _infer_learn_sigma(state_dict, in_channels):
    weight = state_dict.get("final_layer.linear.weight")
    if weight is None:
        return True
    # For patch_size=2, final output dim is 4 * out_channels.
    return int(weight.shape[0]) == 4 * 2 * in_channels


def _get_ckpt_arg(args_obj, name, default):
    if args_obj is None:
        return default
    return getattr(args_obj, name, default)


def load_model(ckpt_path, model_name=None, device="cuda"):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt_args = ckpt.get("args", None)
    train_step = ckpt.get("steps", "unknown")

    if "ema" in ckpt:
        state_dict = ckpt["ema"]
        weight_source = "ema"
    elif "model" in ckpt:
        state_dict = ckpt["model"]
        weight_source = "model"
    else:
        state_dict = ckpt
        weight_source = "raw"
    state_dict = _clean_state_dict(state_dict)

    resolved_name = (
        model_name
        or _get_ckpt_arg(ckpt_args, "model", None)
        or "SiT-XL/2"
    )
    if resolved_name not in SiT_models:
        raise ValueError(f"Unknown model {resolved_name!r}. Available: {sorted(SiT_models)}")

    resolution = _get_ckpt_arg(ckpt_args, "resolution", 256)
    num_classes = _get_ckpt_arg(ckpt_args, "num_classes", 1000)
    fused_attn = _get_ckpt_arg(ckpt_args, "fused_attn", True)
    qk_norm = _get_ckpt_arg(ckpt_args, "qk_norm", False)

    in_channels = 4
    if "x_embedder.proj.weight" in state_dict:
        in_channels = int(state_dict["x_embedder.proj.weight"].shape[1])
    learn_sigma = _get_ckpt_arg(ckpt_args, "learn_sigma", None)
    if learn_sigma is None:
        learn_sigma = _infer_learn_sigma(state_dict, in_channels)

    model_kwargs = {
        "input_size": resolution // 8,
        "in_channels": in_channels,
        "num_classes": num_classes,
        "use_cfg": True,
        "learn_sigma": learn_sigma,
        "z_dims": [],
        "encoder_depth": 0,
        "fused_attn": fused_attn,
        "qk_norm": qk_norm,
    }

    num_experts = _infer_num_experts(state_dict, resolved_name)
    if num_experts is not None and any(s in resolved_name for s in ("MoE", "SMoE", "AMOE", "ASMOE")):
        model_kwargs["num_experts"] = num_experts

    # These args are absent from older checkpoints, so defaults in model classes
    # are used unless the checkpoint explicitly stored them.
    for name in (
        "top_k",
        "moe_use_mixtral_gating",
        "moe_2layer_gate",
        "moe_use_logits_norm",
        "moe_gate_norm_std",
        "moe_feature_no_mul_topk",
        "block_size",
        "gradient_checkpointing",
    ):
        if ckpt_args is not None and hasattr(ckpt_args, name):
            model_kwargs[name] = getattr(ckpt_args, name)

    model = SiT_models[resolved_name](**model_kwargs).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    info = {
        "name": resolved_name,
        "train_step": train_step,
        "weight_source": weight_source,
        "resolution": resolution,
        "num_classes": num_classes,
        "latent_size": resolution // 8,
        "num_blocks": len(model.blocks),
        "num_experts": getattr(model, "_num_experts", num_experts),
        "top_k": getattr(model, "_top_k", None),
    }
    return model, info


class RoutingHookLogger:
    """Forward-hook logger that normalizes all supported routers to top-k ids."""

    def __init__(self, model, top_k_override=None):
        self.hooks = []
        self.current = {}
        self.num_experts = None
        self.top_k = top_k_override
        self.router_kinds = {}
        self.lightweight_names = {}
        self._register_hooks(model)

    def _register_hooks(self, model):
        for block_idx, block in enumerate(model.blocks):
            if not hasattr(block, "mlp"):
                continue

            if hasattr(block.mlp, "gate"):
                gate = block.mlp.gate
                self._set_shape(gate.num_experts, gate.top_k)
                self.router_kinds[block_idx] = "standard"
                self.hooks.append(gate.register_forward_hook(self._make_standard_hook(block_idx)))
                continue

            if hasattr(block.mlp, "moe") and hasattr(block.mlp.moe, "gate"):
                router = block.mlp.moe.gate
                num_experts = int(router.gate_map.weight.shape[0])
                self._set_shape(num_experts, self.top_k or 2)
                self.router_kinds[block_idx] = "moepp"
                self._record_lightweight_experts(block_idx, block)
                self.hooks.append(router.register_forward_hook(self._make_moepp_hook(block_idx)))

    def _set_shape(self, num_experts, top_k):
        if self.num_experts is None:
            self.num_experts = int(num_experts)
        elif self.num_experts != int(num_experts):
            raise ValueError("This script expects the same number of experts in every routed block.")

        if self.top_k is None:
            self.top_k = int(top_k)
        elif self.top_k != int(top_k):
            raise ValueError("This script expects the same top-k in every routed block.")

    def _record_lightweight_experts(self, block_idx, block):
        experts = getattr(getattr(block.mlp.moe, "experts", None), "experts", None)
        if experts is None:
            return
        for expert_idx, expert in enumerate(experts):
            class_name = expert.__class__.__name__
            if class_name in {"ConstantExpert", "CopyExpert", "ZeroExpert"}:
                self.lightweight_names[expert_idx] = class_name.replace("Expert", "").lower()

    def _make_standard_hook(self, block_idx):
        def hook_fn(module, inputs, output):
            # MoEGate returns (topk_scores, topk_indices, aux_loss).
            indices = output[1].detach().cpu().long()
            if indices.dim() == 1:
                indices = indices.unsqueeze(-1)
            self.current[block_idx] = indices

        return hook_fn

    def _make_moepp_hook(self, block_idx):
        def hook_fn(module, inputs, output):
            # Router returns (expert_info, logits). Recompute top-k ids from logits.
            logits = output[1].detach()
            k = min(int(self.top_k), int(logits.shape[-1]))
            indices = torch.topk(logits, k=k, dim=-1).indices.cpu().long()
            self.current[block_idx] = indices

        return hook_fn

    def begin_step(self):
        self.current = {}

    def end_step(self, batch_size):
        routed = {}
        for block_idx, indices in self.current.items():
            if indices.dim() != 2:
                raise ValueError(f"Unexpected routing tensor shape in block {block_idx}: {tuple(indices.shape)}")
            tokens = indices.shape[0] // batch_size
            routed[block_idx] = indices[: batch_size * tokens].view(batch_size, tokens, indices.shape[-1])
        return routed

    def remove(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()


def gini(counts):
    counts = np.asarray(counts, dtype=np.float64)
    total = counts.sum()
    if total <= 0:
        return np.nan
    return np.abs(counts[:, None] - counts[None, :]).sum() / (2 * len(counts) * total)


def normalized_entropy(counts):
    counts = np.asarray(counts, dtype=np.float64)
    total = counts.sum()
    if total <= 0:
        return np.nan
    p = counts / total
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / math.log(len(counts)))


def group_slices(num_blocks):
    third = num_blocks // 3
    return {
        "Early": list(range(0, third)),
        "Middle": list(range(third, num_blocks - third)),
        "Late": list(range(num_blocks - third, num_blocks)),
    }


class RoutingStats:
    def __init__(self, num_steps, num_blocks, num_experts, lightweight_ids, collect_class_stats=False, num_classes=1000):
        self.num_steps = num_steps
        self.num_blocks = num_blocks
        self.num_experts = num_experts
        self.lightweight_ids = set(lightweight_ids)
        self.collect_class_stats = collect_class_stats

        self.step_block_counts = np.zeros((num_steps, num_blocks, num_experts), dtype=np.int64)
        self.route_slots = np.zeros(num_blocks, dtype=np.int64)
        self.token_slots = np.zeros(num_blocks, dtype=np.int64)
        self.light_route_slots = np.zeros(num_blocks, dtype=np.int64)
        self.light_tokens = np.zeros(num_blocks, dtype=np.int64)

        self.primary_switch = np.zeros(num_blocks, dtype=np.int64)
        self.primary_switch_total = np.zeros(num_blocks, dtype=np.int64)
        self.topk_set_switch = np.zeros(num_blocks, dtype=np.int64)
        self.topk_set_switch_total = np.zeros(num_blocks, dtype=np.int64)

        self.class_counts = None
        self.class_sample_counts = None
        if collect_class_stats:
            self.class_counts = np.zeros((num_classes, num_blocks, num_experts), dtype=np.int64)
            self.class_sample_counts = np.zeros(num_classes, dtype=np.int64)

    def update(self, step_idx, routed, prev_routed, labels):
        labels = labels.cpu().tolist()
        light_ids = sorted(self.lightweight_ids)

        for block_idx, routes in routed.items():
            flat = routes.reshape(-1)
            counts = torch.bincount(flat, minlength=self.num_experts)[: self.num_experts].numpy()
            self.step_block_counts[step_idx, block_idx] += counts

            self.route_slots[block_idx] += int(routes.numel())
            self.token_slots[block_idx] += int(routes.shape[0] * routes.shape[1])

            if light_ids:
                light_mask = torch.zeros(routes.shape, dtype=torch.bool)
                for expert_id in light_ids:
                    light_mask |= routes == expert_id
                self.light_route_slots[block_idx] += int(light_mask.sum().item())
                self.light_tokens[block_idx] += int(light_mask.any(dim=-1).sum().item())

            prev = prev_routed.get(block_idx)
            if prev is not None and prev.shape == routes.shape:
                token_total = int(routes.shape[0] * routes.shape[1])
                self.primary_switch[block_idx] += int((routes[:, :, 0] != prev[:, :, 0]).sum().item())
                self.primary_switch_total[block_idx] += token_total

                cur_set = torch.sort(routes, dim=-1).values
                prev_set = torch.sort(prev, dim=-1).values
                self.topk_set_switch[block_idx] += int((cur_set != prev_set).any(dim=-1).sum().item())
                self.topk_set_switch_total[block_idx] += token_total

            if self.collect_class_stats:
                for sample_idx, class_id in enumerate(labels):
                    sample_counts = torch.bincount(
                        routes[sample_idx].reshape(-1),
                        minlength=self.num_experts,
                    )[: self.num_experts].numpy()
                    self.class_counts[class_id, block_idx] += sample_counts

    def update_class_sample_counts(self, labels):
        if not self.collect_class_stats:
            return
        for class_id in labels.cpu().tolist():
            self.class_sample_counts[class_id] += 1

    def per_block_rows(self):
        rows = []
        for block_idx in range(self.num_blocks):
            counts = self.step_block_counts[:, block_idx].sum(axis=0)
            total = counts.sum()
            fractions = counts / total if total > 0 else np.full(self.num_experts, np.nan)
            route_den = self.route_slots[block_idx]
            token_den = self.token_slots[block_idx]
            primary_den = self.primary_switch_total[block_idx]
            set_den = self.topk_set_switch_total[block_idx]
            rows.append(
                {
                    "block": block_idx,
                    "expert_fracs": fractions,
                    "load_gini": gini(counts),
                    "load_entropy_norm": normalized_entropy(counts),
                    "lightweight_route_frac": (
                        self.light_route_slots[block_idx] / route_den if route_den > 0 else np.nan
                    ),
                    "lightweight_token_frac": (
                        self.light_tokens[block_idx] / token_den if token_den > 0 else np.nan
                    ),
                    "primary_switch_rate": (
                        self.primary_switch[block_idx] / primary_den if primary_den > 0 else np.nan
                    ),
                    "topk_set_switch_rate": (
                        self.topk_set_switch[block_idx] / set_den if set_den > 0 else np.nan
                    ),
                    "dominant_expert": int(np.nanargmax(fractions)) if total > 0 else -1,
                    "max_load_frac": float(np.nanmax(fractions)) if total > 0 else np.nan,
                    "total_dispatches": int(total),
                }
            )
        return rows


@torch.no_grad()
def analyze_batch(model, z, labels, num_steps, logger, stats):
    device = z.device
    dtype = next(model.parameters()).dtype
    t_steps = torch.linspace(1, 0, num_steps + 1, dtype=torch.float64, device=device)
    x = z.to(torch.float64)
    prev_routed = {}

    stats.update_class_sample_counts(labels)

    for step_idx in range(num_steps):
        t_cur = t_steps[step_idx]
        t_next = t_steps[step_idx + 1]

        logger.begin_step()
        t_input = torch.full((x.size(0),), t_cur, device=device, dtype=torch.float64)
        velocity = model(x.to(dtype), t_input.to(dtype), y=labels)[0].to(torch.float64)
        routed = logger.end_step(batch_size=x.size(0))
        stats.update(step_idx, routed, prev_routed, labels)

        prev_routed = routed
        x = x + (t_next - t_cur) * velocity


def format_float(value, digits=4):
    if value is None or not np.isfinite(value):
        return "N/A"
    return f"{value:.{digits}f}"


def write_outputs(output_dir, info, args, logger, stats):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = stats.per_block_rows()

    csv_path = output_dir / "routing_stats_per_block.csv"
    with csv_path.open("w", newline="") as f:
        fieldnames = (
            ["block"]
            + [f"expert_{i}_frac" for i in range(stats.num_experts)]
            + [
                "load_gini",
                "load_entropy_norm",
                "lightweight_route_frac",
                "lightweight_token_frac",
                "primary_switch_rate",
                "topk_set_switch_rate",
                "dominant_expert",
                "max_load_frac",
                "total_dispatches",
            ]
        )
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            out = {k: v for k, v in row.items() if k != "expert_fracs"}
            out.update({f"expert_{i}_frac": row["expert_fracs"][i] for i in range(stats.num_experts)})
            writer.writerow(out)

    raw_path = output_dir / "routing_stats_step_block_counts.csv"
    with raw_path.open("w", newline="") as f:
        fieldnames = ["step", "block"] + [f"expert_{i}_count" for i in range(stats.num_experts)]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for step_idx in range(stats.num_steps):
            for block_idx in range(stats.num_blocks):
                row = {"step": step_idx, "block": block_idx}
                row.update(
                    {
                        f"expert_{i}_count": int(stats.step_block_counts[step_idx, block_idx, i])
                        for i in range(stats.num_experts)
                    }
                )
                writer.writerow(row)

    group_rows = []
    for group_name, block_ids in group_slices(stats.num_blocks).items():
        selected = [rows[i] for i in block_ids]
        group_rows.append(
            {
                "group": group_name,
                "blocks": f"{block_ids[0]}-{block_ids[-1]}",
                "load_gini_mean": float(np.nanmean([r["load_gini"] for r in selected])),
                "load_gini_std": float(np.nanstd([r["load_gini"] for r in selected])),
                "entropy_mean": float(np.nanmean([r["load_entropy_norm"] for r in selected])),
                "entropy_std": float(np.nanstd([r["load_entropy_norm"] for r in selected])),
                "light_route_mean": float(np.nanmean([r["lightweight_route_frac"] for r in selected])),
                "light_token_mean": float(np.nanmean([r["lightweight_token_frac"] for r in selected])),
                "primary_switch_mean": float(np.nanmean([r["primary_switch_rate"] for r in selected])),
                "set_switch_mean": float(np.nanmean([r["topk_set_switch_rate"] for r in selected])),
            }
        )

    txt_path = output_dir / "routing_stats_summary.txt"
    with txt_path.open("w") as f:
        f.write("# MMOE Routing Statistics\n")
        f.write(f"# Model: {info['name']}, train step: {info['train_step']}, weights: {info['weight_source']}\n")
        f.write(f"# Samples: {args.num_samples}, steps: {args.num_steps}, seed: {args.seed}\n")
        f.write(f"# Blocks: {stats.num_blocks}, experts: {stats.num_experts}, top_k: {logger.top_k}\n")
        f.write(f"# Lightweight experts: {dict(sorted(logger.lightweight_names.items())) or 'none'}\n")
        f.write("# Switch rates are token-level adjacent-step rates.\n\n")

        f.write("Group summary:\n")
        f.write(
            "Group    Blocks    Gini            Entropy         LightRoute  LightToken  "
            "PrimarySwitch  TopKSetSwitch\n"
        )
        for row in group_rows:
            f.write(
                f"{row['group']:<8s} {row['blocks']:<8s} "
                f"{format_float(row['load_gini_mean'])}±{format_float(row['load_gini_std'])}  "
                f"{format_float(row['entropy_mean'])}±{format_float(row['entropy_std'])}  "
                f"{format_float(row['light_route_mean'])}      "
                f"{format_float(row['light_token_mean'])}      "
                f"{format_float(row['primary_switch_mean'])}          "
                f"{format_float(row['set_switch_mean'])}\n"
            )

        f.write("\nPer-block summary:\n")
        f.write(
            "Block  Gini    Entropy  LightRoute  LightToken  PrimarySwitch  "
            "TopKSetSwitch  MaxLoad  DomExpert\n"
        )
        for row in rows:
            f.write(
                f"{row['block']:>2d}     {format_float(row['load_gini'])}  "
                f"{format_float(row['load_entropy_norm'])}   "
                f"{format_float(row['lightweight_route_frac'])}       "
                f"{format_float(row['lightweight_token_frac'])}       "
                f"{format_float(row['primary_switch_rate'])}          "
                f"{format_float(row['topk_set_switch_rate'])}          "
                f"{format_float(row['max_load_frac'])}   E{row['dominant_expert']}\n"
            )

    tex_path = output_dir / "routing_stats_table.tex"
    with tex_path.open("w") as f:
        f.write("\\begin{tabular}{lcccc}\n")
        f.write("\\toprule\n")
        f.write("Block group & Load Gini & Load entropy & Lightweight route frac. & Top-$k$ set switch rate \\\\\n")
        f.write("\\midrule\n")
        for row in group_rows:
            f.write(
                f"{row['group']} ({row['blocks']}) & "
                f"{format_float(row['load_gini_mean'])} & "
                f"{format_float(row['entropy_mean'])} & "
                f"{format_float(row['light_route_mean'])} & "
                f"{format_float(row['set_switch_mean'])} \\\\\n"
            )
        f.write("\\bottomrule\n")
        f.write("\\end{tabular}\n")

    meta_path = output_dir / "routing_stats_meta.json"
    with meta_path.open("w") as f:
        json.dump(
            {
                "model": info,
                "num_samples": args.num_samples,
                "num_steps": args.num_steps,
                "batch_size": args.batch_size,
                "seed": args.seed,
                "num_experts": stats.num_experts,
                "top_k": logger.top_k,
                "lightweight_experts": logger.lightweight_names,
                "outputs": {
                    "per_block_csv": str(csv_path),
                    "step_block_counts_csv": str(raw_path),
                    "summary_txt": str(txt_path),
                    "table_tex": str(tex_path),
                },
            },
            f,
            indent=2,
        )

    if stats.collect_class_stats:
        class_path = output_dir / "routing_stats_per_class.csv"
        with class_path.open("w", newline="") as f:
            fieldnames = ["class_id", "num_samples"] + [f"expert_{i}_frac" for i in range(stats.num_experts)]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for class_id in np.nonzero(stats.class_sample_counts)[0]:
                counts = stats.class_counts[class_id].sum(axis=0)
                total = counts.sum()
                if total <= 0:
                    continue
                row = {"class_id": int(class_id), "num_samples": int(stats.class_sample_counts[class_id])}
                row.update({f"expert_{i}_frac": float(counts[i] / total) for i in range(stats.num_experts)})
                writer.writerow(row)

    return txt_path, csv_path, tex_path


def parse_args():
    parser = argparse.ArgumentParser(description="Compute table-ready routing statistics for SiT MoE/MMOE checkpoints.")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to checkpoint .pt file.")
    parser.add_argument("--model", type=str, default=None, choices=list(SiT_models.keys()),
                        help="Override model name if it is not stored in the checkpoint.")
    parser.add_argument("--output-dir", type=str, default="moe_vis_results/mmoe_routing_stats")
    parser.add_argument("--num-samples", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--top-k", type=int, default=None,
                        help="Override top-k for MoE++/MMOE routers. Defaults to model gate top-k or 2.")
    parser.add_argument("--class-stats", action="store_true",
                        help="Also write class-level expert usage over sampled random labels.")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    print(f"Loading checkpoint: {args.ckpt}")
    model, info = load_model(args.ckpt, model_name=args.model, device=device)
    logger = RoutingHookLogger(model, top_k_override=args.top_k)
    if not logger.hooks:
        raise RuntimeError("No routed MoE blocks were found in this model.")

    if info["num_experts"] is None:
        info["num_experts"] = logger.num_experts
    info["top_k"] = logger.top_k

    stats = RoutingStats(
        num_steps=args.num_steps,
        num_blocks=info["num_blocks"],
        num_experts=logger.num_experts,
        lightweight_ids=logger.lightweight_names.keys(),
        collect_class_stats=args.class_stats,
        num_classes=info["num_classes"],
    )

    print(
        f"Model: {info['name']} | blocks={info['num_blocks']} | "
        f"experts={logger.num_experts} | top_k={logger.top_k}"
    )
    print(f"Lightweight experts: {dict(sorted(logger.lightweight_names.items())) or 'none'}")

    latent_size = info["latent_size"]
    num_batches = math.ceil(args.num_samples / args.batch_size)
    try:
        for batch_idx in tqdm(range(num_batches), desc="Routing stats"):
            start = batch_idx * args.batch_size
            end = min(start + args.batch_size, args.num_samples)
            batch_size = end - start
            z = torch.randn(batch_size, 4, latent_size, latent_size, device=device)
            labels = torch.randint(0, info["num_classes"], (batch_size,), device=device)
            analyze_batch(model, z, labels, args.num_steps, logger, stats)
            if device.type == "cuda":
                torch.cuda.empty_cache()
    finally:
        logger.remove()

    txt_path, csv_path, tex_path = write_outputs(args.output_dir, info, args, logger, stats)
    print(f"Saved summary: {txt_path}")
    print(f"Saved per-block CSV: {csv_path}")
    print(f"Saved LaTeX table: {tex_path}")


if __name__ == "__main__":
    main()
