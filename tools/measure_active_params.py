"""
Measure token-averaged activated parameters for SiT MoE/MMOE checkpoints.

The metric reported here is per denoiser forward, averaged over the actual
expert routes taken during sampling. It does not multiply by the number of
sampling steps or by CFG compute; use FLOPs for that accounting.

Example:
    python measure_active_params.py \
        --ckpt results/my_exp/checkpoints/0400000.pt \
        --num-samples 128 \
        --batch-size 16 \
        --num-steps 50 \
        --cfg-scale 1.5
"""

import argparse
import json
import os

import numpy as np
import torch

from models.sit import SiT_models
from samplers import euler_maruyama_sampler, euler_sampler


def count_params(module):
    return sum(p.numel() for p in module.parameters())


def module_type_name(module):
    return type(module).__name__


def is_lightweight_expert(module):
    return module_type_name(module) in {"CopyExpert", "ZeroExpert", "ConstantExpert"}


def get_attr(obj, name, default=None):
    return getattr(obj, name, default) if obj is not None else default


def resolve_arg(cli_value, ckpt_args, name, default):
    if cli_value is not None:
        return cli_value
    return get_attr(ckpt_args, name, default)


def infer_in_channels_and_sigma(state_dict, cli_in_channels, cli_learn_sigma):
    in_channels = cli_in_channels
    if in_channels is None:
        if "x_embedder.proj.weight" in state_dict:
            in_channels = state_dict["x_embedder.proj.weight"].shape[1]
        else:
            in_channels = 4

    learn_sigma = cli_learn_sigma
    if learn_sigma is None:
        if "final_layer.linear.weight" in state_dict:
            final_out = state_dict["final_layer.linear.weight"].shape[0]
            learn_sigma = (final_out == 2 * 2 * in_channels * 2)
        else:
            learn_sigma = True

    return in_channels, learn_sigma


def build_model_kwargs(args, ckpt_args, model_name, latent_size, in_channels, learn_sigma):
    fused_attn = resolve_arg(args.fused_attn, ckpt_args, "fused_attn", True)
    qk_norm = resolve_arg(args.qk_norm, ckpt_args, "qk_norm", False)

    kwargs = {
        "input_size": latent_size,
        "in_channels": in_channels,
        "num_classes": resolve_arg(args.num_classes, ckpt_args, "num_classes", 1000),
        "use_cfg": True,
        "learn_sigma": learn_sigma,
        "z_dims": [],
        "encoder_depth": 0,
        "fused_attn": fused_attn,
        "qk_norm": qk_norm,
    }

    if model_name.startswith("SiT-MoE++") or model_name.startswith("SiT-ASMOE"):
        kwargs.update({
            "num_experts": resolve_arg(args.num_experts, ckpt_args, "num_experts", 8),
            "moe_use_mixtral_gating": resolve_arg(
                args.moe_use_mixtral_gating, ckpt_args, "moe_use_mixtral_gating", False
            ),
            "moe_2layer_gate": resolve_arg(args.moe_2layer_gate, ckpt_args, "moe_2layer_gate", True),
            "moe_use_logits_norm": resolve_arg(
                args.moe_use_logits_norm, ckpt_args, "moe_use_logits_norm", False
            ),
            "moe_gate_norm_std": resolve_arg(args.moe_gate_norm_std, ckpt_args, "moe_gate_norm_std", 1.0),
            "moe_feature_no_mul_topk": resolve_arg(
                args.moe_feature_no_mul_topk, ckpt_args, "moe_feature_no_mul_topk", False
            ),
        })
        if model_name.startswith("SiT-ASMOE"):
            kwargs["block_size"] = resolve_arg(args.block_size, ckpt_args, "block_size", 8)
    elif model_name.startswith("SiT-AMOE"):
        if args.num_experts is not None or get_attr(ckpt_args, "num_experts", None) is not None:
            kwargs["num_experts"] = resolve_arg(args.num_experts, ckpt_args, "num_experts", 4)
        if args.top_k is not None or get_attr(ckpt_args, "top_k", None) is not None:
            kwargs["top_k"] = resolve_arg(args.top_k, ckpt_args, "top_k", 2)
        kwargs["block_size"] = resolve_arg(args.block_size, ckpt_args, "block_size", 8)
        kwargs["gradient_checkpointing"] = False
    elif model_name.startswith("SiT-MoE") or model_name.startswith("SiT-SMoE"):
        if args.num_experts is not None or get_attr(ckpt_args, "num_experts", None) is not None:
            kwargs["num_experts"] = resolve_arg(args.num_experts, ckpt_args, "num_experts", None)
        if args.top_k is not None or get_attr(ckpt_args, "top_k", None) is not None:
            kwargs["top_k"] = resolve_arg(args.top_k, ckpt_args, "top_k", None)

    return {k: v for k, v in kwargs.items() if v is not None}


def load_model(args, device):
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    ckpt_args = ckpt.get("args", None)
    train_step = ckpt.get("steps", "unknown")

    if args.use_ema and "ema" in ckpt:
        state_dict = ckpt["ema"]
        weight_source = "ema"
    elif "model" in ckpt:
        state_dict = ckpt["model"]
        weight_source = "model"
    else:
        state_dict = ckpt
        weight_source = "raw"

    model_name = resolve_arg(args.model, ckpt_args, "model", None)
    if model_name is None:
        raise ValueError("--model is required when it cannot be read from the checkpoint args")

    resolution = resolve_arg(args.resolution, ckpt_args, "resolution", 256)
    latent_size = resolution // 8
    in_channels, learn_sigma = infer_in_channels_and_sigma(
        state_dict, args.in_channels, args.learn_sigma
    )

    model_kwargs = build_model_kwargs(
        args, ckpt_args, model_name, latent_size, in_channels, learn_sigma
    )
    model = SiT_models[model_name](**model_kwargs)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    info = {
        "model": model_name,
        "train_step": train_step,
        "weight_source": weight_source,
        "resolution": resolution,
        "latent_size": latent_size,
        "in_channels": in_channels,
        "learn_sigma": learn_sigma,
        "num_classes": model_kwargs["num_classes"],
        "model_kwargs": model_kwargs,
    }
    return model, info


class ActiveParamLogger:
    def __init__(self, model):
        self.model = model
        self.hooks = []
        self.layers = {}
        self._register_hooks()

    def _register_hooks(self):
        for block_idx, block in enumerate(self.model.blocks):
            if not hasattr(block, "mlp"):
                continue

            mlp = block.mlp
            router = None
            experts = None
            router_kind = None

            if hasattr(mlp, "gate") and hasattr(mlp, "experts"):
                router = mlp.gate
                experts = list(mlp.experts)
                router_kind = "standard"
            elif hasattr(mlp, "moe") and hasattr(mlp.moe, "gate") and hasattr(mlp.moe, "experts"):
                router = mlp.moe.gate
                experts = list(mlp.moe.experts.experts)
                router_kind = "moepp"

            if router is None or experts is None:
                continue

            expert_params = np.array([count_params(expert) for expert in experts], dtype=np.float64)
            expert_types = [module_type_name(expert) for expert in experts]
            lightweight = np.array([is_lightweight_expert(expert) for expert in experts], dtype=bool)

            self.layers[block_idx] = {
                "router_kind": router_kind,
                "expert_params": expert_params,
                "expert_types": expert_types,
                "lightweight": lightweight,
                "counts": np.zeros(len(experts), dtype=np.int64),
                "tokens": 0,
                "calls": 0,
            }
            self.hooks.append(router.register_forward_hook(self._make_hook(block_idx)))

    def _make_hook(self, block_idx):
        def hook_fn(module, inputs, output):
            layer = self.layers[block_idx]
            num_experts = len(layer["counts"])

            if layer["router_kind"] == "standard":
                # MoEGate output: (topk_scores, topk_indices, aux_loss)
                topk_indices = output[1].detach().reshape(-1).cpu()
                counts = torch.bincount(topk_indices, minlength=num_experts).numpy()[:num_experts]
                layer["counts"] += counts
                layer["tokens"] += int(output[1].shape[0])
                layer["calls"] += 1
                return

            # MoE++ Router output: (expert_info, logits)
            expert_info, logits = output
            layer["tokens"] += int(logits.shape[0])
            layer["calls"] += 1
            for expert_id, token_indices_and_gates in expert_info.items():
                token_indices = token_indices_and_gates[0]
                layer["counts"][int(expert_id)] += int(token_indices.numel())

        return hook_fn

    def remove(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()

    def routed_expert_param_total(self):
        return sum(layer["expert_params"].sum() for layer in self.layers.values())

    def summarize(self):
        total_active_expert_params = 0.0
        total_tokens = 0
        total_assignments = 0
        total_lightweight_assignments = 0
        layer_summaries = []

        for block_idx in sorted(self.layers):
            layer = self.layers[block_idx]
            tokens = layer["tokens"]
            counts = layer["counts"]
            if tokens == 0:
                continue

            activation_per_token = counts.astype(np.float64) / float(tokens)
            active_params = float((activation_per_token * layer["expert_params"]).sum())
            assignments = int(counts.sum())
            lightweight_assignments = int(counts[layer["lightweight"]].sum())

            total_active_expert_params += active_params
            total_tokens += tokens
            total_assignments += assignments
            total_lightweight_assignments += lightweight_assignments

            layer_summaries.append({
                "block": block_idx,
                "router_kind": layer["router_kind"],
                "calls": layer["calls"],
                "tokens": tokens,
                "avg_routes_per_token": assignments / max(tokens, 1),
                "active_expert_params": active_params,
                "lightweight_route_fraction": lightweight_assignments / max(assignments, 1),
                "experts": [
                    {
                        "id": expert_id,
                        "type": layer["expert_types"][expert_id],
                        "params": int(layer["expert_params"][expert_id]),
                        "route_count": int(counts[expert_id]),
                        "routes_per_token": float(activation_per_token[expert_id]),
                    }
                    for expert_id in range(len(counts))
                ],
            })

        return {
            "active_expert_params": total_active_expert_params,
            "total_tokens": total_tokens,
            "total_assignments": total_assignments,
            "avg_routes_per_token": total_assignments / max(total_tokens, 1),
            "lightweight_route_fraction": total_lightweight_assignments / max(total_assignments, 1),
            "layers": layer_summaries,
        }


@torch.no_grad()
def run_sampling(model, info, args, device):
    dtype = next(model.parameters()).dtype
    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed)

    remaining = args.num_samples
    pbar = range((args.num_samples + args.batch_size - 1) // args.batch_size)
    try:
        from tqdm import tqdm
        pbar = tqdm(pbar, desc="Sampling")
    except Exception:
        pass

    for _ in pbar:
        batch_size = min(args.batch_size, remaining)
        remaining -= batch_size
        z = torch.randn(
            batch_size,
            info["in_channels"],
            info["latent_size"],
            info["latent_size"],
            generator=generator,
            device=device,
            dtype=dtype,
        )
        y = torch.randint(
            0,
            info["num_classes"],
            (batch_size,),
            generator=generator,
            device=device,
        )

        sampler_kwargs = {
            "model": model,
            "latents": z,
            "y": y,
            "num_steps": args.num_steps,
            "heun": args.heun,
            "cfg_scale": args.cfg_scale,
            "guidance_low": args.guidance_low,
            "guidance_high": args.guidance_high,
            "path_type": args.path_type,
            "reverse": args.reverse_time,
        }

        if args.mode == "sde":
            euler_maruyama_sampler(**sampler_kwargs)
        else:
            euler_sampler(**sampler_kwargs)


def fmt_millions(value):
    return f"{value / 1e6:.2f}M"


def main(args):
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = args.tf32

    model, info = load_model(args, device)
    logger = ActiveParamLogger(model)
    if not logger.layers:
        raise RuntimeError(
            "No routed MoE layers were found. Use a SiT-MoE, SiT-SMoE, SiT-MoE++, SiT-AMOE, or SiT-ASMOE checkpoint."
        )

    total_params = count_params(model)
    routed_expert_params = logger.routed_expert_param_total()
    always_active_params = total_params - routed_expert_params

    print("=" * 72)
    print("Model")
    print("=" * 72)
    print(f"Checkpoint:        {args.ckpt}")
    print(f"Model:             {info['model']}")
    print(f"Train step:        {info['train_step']}")
    print(f"Weight source:     {info['weight_source']}")
    print(f"Resolution:        {info['resolution']}  latent={info['latent_size']}")
    print(f"Sampling:          {args.mode}, steps={args.num_steps}, cfg={args.cfg_scale}, samples={args.num_samples}")
    print(f"MoE layers found:  {len(logger.layers)}")
    print()
    print(f"Total params:              {fmt_millions(total_params)}")
    print(f"Routed expert params:      {fmt_millions(routed_expert_params)}")
    print(f"Always-active params:      {fmt_millions(always_active_params)}")
    print()

    try:
        run_sampling(model, info, args, device)
    finally:
        logger.remove()

    routing_summary = logger.summarize()
    active_expert_params = routing_summary["active_expert_params"]
    active_params = always_active_params + active_expert_params

    result = {
        "checkpoint": args.ckpt,
        "model": info,
        "sampling": {
            "num_samples": args.num_samples,
            "batch_size": args.batch_size,
            "num_steps": args.num_steps,
            "mode": args.mode,
            "heun": args.heun,
            "cfg_scale": args.cfg_scale,
            "guidance_low": args.guidance_low,
            "guidance_high": args.guidance_high,
            "path_type": args.path_type,
            "reverse_time": args.reverse_time,
            "seed": args.seed,
        },
        "params": {
            "total": int(total_params),
            "routed_expert_total": int(routed_expert_params),
            "always_active": int(always_active_params),
            "active_expert_token_average": float(active_expert_params),
            "active_total_token_average": float(active_params),
            "active_total_fraction_of_total": float(active_params / total_params),
        },
        "routing": routing_summary,
    }

    print("=" * 72)
    print("Activated Parameters")
    print("=" * 72)
    print(f"Active expert params:      {fmt_millions(active_expert_params)}")
    print(f"Active total params:       {fmt_millions(active_params)}")
    print(f"Active / total:            {100 * active_params / total_params:.2f}%")
    print(f"Avg routes per token:      {routing_summary['avg_routes_per_token']:.3f}")
    print(f"Lightweight route frac:    {100 * routing_summary['lightweight_route_fraction']:.2f}%")
    print()
    print("Per-layer summary:")
    for layer in routing_summary["layers"]:
        print(
            f"  block {layer['block']:02d}: "
            f"active_expert={fmt_millions(layer['active_expert_params'])}, "
            f"routes/token={layer['avg_routes_per_token']:.2f}, "
            f"light={100 * layer['lightweight_route_fraction']:.1f}%"
        )

    if args.output:
        output_dir = os.path.dirname(args.output)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"\nSaved JSON to {args.output}")


def parse_args():
    parser = argparse.ArgumentParser(description="Measure real routed active parameters for SiT MoE/MMOE models")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--model", type=str, default=None, choices=list(SiT_models.keys()))
    parser.add_argument("--use-ema", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resolution", type=int, choices=[256, 512], default=None)
    parser.add_argument("--num-classes", type=int, default=None)
    parser.add_argument("--in-channels", type=int, default=None)
    parser.add_argument("--learn-sigma", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--fused-attn", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--qk-norm", action=argparse.BooleanOptionalAction, default=None)

    parser.add_argument("--num-experts", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--block-size", type=int, default=None)
    parser.add_argument("--moe-use-mixtral-gating", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--moe-2layer-gate", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--moe-use-logits-norm", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--moe-gate-norm-std", type=float, default=None)
    parser.add_argument("--moe-feature-no-mul-topk", action=argparse.BooleanOptionalAction, default=None)

    parser.add_argument("--num-samples", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-steps", type=int, default=50)
    parser.add_argument("--mode", type=str, default="ode", choices=["ode", "sde"])
    parser.add_argument("--heun", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--cfg-scale", type=float, default=1.5)
    parser.add_argument("--guidance-low", type=float, default=0.0)
    parser.add_argument("--guidance-high", type=float, default=1.0)
    parser.add_argument("--path-type", type=str, default="linear", choices=["linear", "cosine"])
    parser.add_argument("--reverse-time", action=argparse.BooleanOptionalAction, default=False)

    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--tf32", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output", type=str, default="")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
