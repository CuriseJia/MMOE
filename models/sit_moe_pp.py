import copy
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.vision_transformer import Attention, Mlp

from .sit import SiT, modulate


MOE_TOP_K = 2
CONSTANT_EXPERTS = 2


class CopyExpert(nn.Module):
    def __init__(self, expert):
        super().__init__()

    def forward(self, inputs):
        return inputs


class ZeroExpert(nn.Module):
    def __init__(self, expert):
        super().__init__()

    def forward(self, inputs):
        return torch.zeros_like(inputs)


class ConstantExpert(nn.Module):
    def __init__(self, expert):
        super().__init__()
        self.constant = nn.Parameter(torch.empty((expert.hidden_size,)))
        nn.init.normal_(self.constant)

        self.wg = nn.Linear(expert.hidden_size, 2, bias=False)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, inputs):
        weight = self.softmax(self.wg(inputs))
        return (
            torch.einsum("b,bd->bd", weight[:, 0].type_as(inputs), inputs)
            + torch.einsum("b,d->bd", weight[:, 1].type_as(inputs), self.constant.type_as(inputs))
        )


def moe_gating(logits, moe_use_mixtral_gating=False, moe_use_logits_norm=False, moe_gate_norm_std=1.0):
    num_experts = logits.size(1)

    if moe_use_mixtral_gating:
        if moe_use_logits_norm:
            logits_std = logits.std(dim=1, keepdim=True).clamp_min(1e-6)
            logits = logits / (logits_std / moe_gate_norm_std)
        gates, indices = torch.topk(logits, k=MOE_TOP_K, dim=1)
        gates = F.softmax(gates, dim=1)
    else:
        if moe_use_logits_norm:
            logits_std = logits.std(dim=1, keepdim=True).clamp_min(1e-6)
            probs = F.softmax(logits / (logits_std / moe_gate_norm_std), dim=1)
        else:
            probs = F.softmax(logits, dim=1)
        gates, indices = torch.topk(probs, k=MOE_TOP_K, dim=1)
        gates = torch.where(indices == (num_experts - 1), torch.zeros_like(gates), gates)
        gates = gates / gates.sum(dim=1, keepdim=True).clamp_min(1e-6)

    expert_info = defaultdict(list)
    for expert_id in range(num_experts):
        token_ids, score_ids = torch.nonzero(indices == expert_id, as_tuple=True)
        expert_info[expert_id] = [token_ids, gates[token_ids, score_ids]]
    return expert_info


class Router(nn.Module):
    def __init__(
        self,
        model_dim,
        num_experts,
        moe_use_mixtral_gating,
        moe_2layer_gate,
        moe_use_logits_norm,
        moe_gate_norm_std,
    ):
        super().__init__()
        if moe_2layer_gate:
            self.wg = nn.Sequential(
                nn.Linear(model_dim, num_experts * 8, bias=False).float(),
                nn.Tanh(),
                nn.Linear(num_experts * 8, num_experts, bias=False).float(),
            ).float()
        else:
            self.wg = nn.Linear(model_dim, num_experts, bias=False).float()

        self.gate_map = nn.Linear(num_experts, num_experts, bias=False)
        self.moe_use_mixtral_gating = moe_use_mixtral_gating
        self.moe_use_logits_norm = moe_use_logits_norm
        self.moe_gate_norm_std = moe_gate_norm_std

    def forward(self, x, gate_residual=None):
        if isinstance(self.wg, nn.Linear):
            if self.wg.weight.dtype != torch.float32:
                self.wg = self.wg.float()
        else:
            if self.wg[0].weight.dtype != torch.float32:
                self.wg = self.wg.float()

        logits = self.wg(x.float())
        if gate_residual is not None:
            gate_residual = self.gate_map(gate_residual.to(self.gate_map.weight.dtype))
            logits = logits + gate_residual

        gate_output = moe_gating(
            logits,
            moe_use_mixtral_gating=self.moe_use_mixtral_gating,
            moe_use_logits_norm=self.moe_use_logits_norm,
            moe_gate_norm_std=self.moe_gate_norm_std,
        )
        return gate_output, logits


class Experts(nn.Module):
    def __init__(self, expert, num_local_experts=1):
        super().__init__()
        normal_experts = max(0, num_local_experts - 2 - CONSTANT_EXPERTS)
        self.experts = nn.ModuleList(
            [copy.deepcopy(expert) for _ in range(normal_experts)]
            + [ConstantExpert(expert) for _ in range(CONSTANT_EXPERTS)]
            + [CopyExpert(expert), ZeroExpert(expert)]
        )


class MOELayer(nn.Module):
    def __init__(
        self,
        gate,
        experts,
        num_local_experts,
        moe_use_mixtral_gating,
        moe_feature_no_mul_topk,
    ):
        super().__init__()
        self.gate = gate
        self.experts = experts
        self.num_local_experts = num_local_experts
        self.moe_use_mixtral_gating = moe_use_mixtral_gating
        self.moe_feature_no_mul_topk = moe_feature_no_mul_topk

    def forward(self, x, gate_residual=None):
        d_model = x.shape[-1]
        reshaped_input = x.reshape(-1, d_model)
        output = torch.zeros_like(reshaped_input)
        expert_info, gate_residual = self.gate(reshaped_input, gate_residual)

        if not (self.moe_use_mixtral_gating or self.moe_feature_no_mul_topk):
            reshaped_input = reshaped_input * MOE_TOP_K

        for expert_id, token_indices_and_gates in expert_info.items():
            indices, gating = token_indices_and_gates
            if indices.numel() == 0:
                continue
            gating = gating.unsqueeze(-1)
            tokens = reshaped_input.index_select(dim=0, index=indices)
            expert_output = self.experts.experts[expert_id](tokens)
            expert_output = expert_output * gating
            output.index_add_(dim=0, index=indices, source=expert_output)

        output = output.reshape(x.shape)
        return output, gate_residual


class MoEPlusPlusExpert(nn.Module):
    def __init__(self, hidden_size, mlp_ratio=4.0):
        super().__init__()
        self.hidden_size = hidden_size
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(
            in_features=hidden_size,
            hidden_features=mlp_hidden_dim,
            act_layer=approx_gelu,
            drop=0,
        )

    def forward(self, x):
        return self.mlp(x)


class MoEPlusPlusMLP(nn.Module):
    def __init__(
        self,
        hidden_size,
        mlp_ratio=4.0,
        num_experts=8,
        moe_use_mixtral_gating=False,
        moe_2layer_gate=True,
        moe_use_logits_norm=False,
        moe_gate_norm_std=1.0,
        moe_feature_no_mul_topk=False,
    ):
        super().__init__()
        if num_experts < (CONSTANT_EXPERTS + 2):
            raise ValueError(f"MoE++ requires num_experts >= {CONSTANT_EXPERTS + 2}, got {num_experts}.")

        expert = MoEPlusPlusExpert(hidden_size=hidden_size, mlp_ratio=mlp_ratio)
        experts = Experts(expert, num_local_experts=num_experts)
        router = Router(
            hidden_size,
            num_experts,
            moe_use_mixtral_gating=moe_use_mixtral_gating,
            moe_2layer_gate=moe_2layer_gate,
            moe_use_logits_norm=moe_use_logits_norm,
            moe_gate_norm_std=moe_gate_norm_std,
        )
        self.moe = MOELayer(
            gate=router,
            experts=experts,
            num_local_experts=num_experts,
            moe_use_mixtral_gating=moe_use_mixtral_gating,
            moe_feature_no_mul_topk=moe_feature_no_mul_topk,
        )

    def forward(self, hidden_states, gate_residual=None):
        return self.moe(hidden_states, gate_residual=gate_residual)


class SiTMoEPPBlock(nn.Module):
    def __init__(
        self,
        hidden_size,
        num_heads,
        mlp_ratio=4.0,
        num_experts=8,
        moe_use_mixtral_gating=False,
        moe_2layer_gate=True,
        moe_use_logits_norm=False,
        moe_gate_norm_std=1.0,
        moe_feature_no_mul_topk=False,
        **block_kwargs,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(
            hidden_size,
            num_heads=num_heads,
            qkv_bias=True,
            qk_norm=block_kwargs.get("qk_norm", False),
        )
        if "fused_attn" in block_kwargs:
            self.attn.fused_attn = block_kwargs["fused_attn"]

        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.mlp = MoEPlusPlusMLP(
            hidden_size=hidden_size,
            mlp_ratio=mlp_ratio,
            num_experts=num_experts,
            moe_use_mixtral_gating=moe_use_mixtral_gating,
            moe_2layer_gate=moe_2layer_gate,
            moe_use_logits_norm=moe_use_logits_norm,
            moe_gate_norm_std=moe_gate_norm_std,
            moe_feature_no_mul_topk=moe_feature_no_mul_topk,
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True),
        )

    def forward(self, x, c, gate_residual=None):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=-1)
        )
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        mlp_out, gate_residual = self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp), gate_residual=gate_residual)
        x = x + gate_mlp.unsqueeze(1) * mlp_out
        return x, gate_residual


class SiTMoEPP(SiT):
    def __init__(
        self,
        num_experts=8,
        moe_use_mixtral_gating=False,
        moe_2layer_gate=True,
        moe_use_logits_norm=False,
        moe_gate_norm_std=1.0,
        moe_feature_no_mul_topk=False,
        **kwargs,
    ):
        self._num_experts = num_experts
        self._moe_use_mixtral_gating = moe_use_mixtral_gating
        self._moe_2layer_gate = moe_2layer_gate
        self._moe_use_logits_norm = moe_use_logits_norm
        self._moe_gate_norm_std = moe_gate_norm_std
        self._moe_feature_no_mul_topk = moe_feature_no_mul_topk
        super().__init__(**kwargs)

    def _build_blocks(self, depth, hidden_size, num_heads, mlp_ratio, block_kwargs):
        return nn.ModuleList([
            SiTMoEPPBlock(
                hidden_size=hidden_size,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                num_experts=self._num_experts,
                moe_use_mixtral_gating=self._moe_use_mixtral_gating,
                moe_2layer_gate=self._moe_2layer_gate,
                moe_use_logits_norm=self._moe_use_logits_norm,
                moe_gate_norm_std=self._moe_gate_norm_std,
                moe_feature_no_mul_topk=self._moe_feature_no_mul_topk,
                **block_kwargs,
            )
            for _ in range(depth)
        ])

    def forward(self, x, t, y, return_logvar=False):
        x = self.x_embedder(x) + self.pos_embed
        n, tokens, dim = x.shape

        t_embed = self.t_embedder(t)
        y = self.y_embedder(y, self.training)
        c = t_embed + y

        gate_residual = None
        zs = []
        for i, block in enumerate(self.blocks):
            x, gate_residual = block(x, c, gate_residual=gate_residual)
            if self.projectors and (i + 1) == self.encoder_depth:
                zs = [projector(x.reshape(-1, dim)).reshape(n, tokens, -1) for projector in self.projectors]

        self.aux_loss = None

        x = self.final_layer(x, c)
        x = self.unpatchify(x)
        if self.learn_sigma:
            x, _ = x.chunk(2, dim=1)
        return x, zs


def SiTMoEPP_XL_2(**kwargs):
    return SiTMoEPP(depth=28, hidden_size=1152, decoder_hidden_size=1152, patch_size=2, num_heads=16, **kwargs)


def SiTMoEPP_L_2(**kwargs):
    return SiTMoEPP(depth=24, hidden_size=1024, decoder_hidden_size=1024, patch_size=2, num_heads=16, **kwargs)


def SiTMoEPP_B_2(**kwargs):
    return SiTMoEPP(depth=12, hidden_size=768, decoder_hidden_size=768, patch_size=2, num_heads=12, **kwargs)


def SiTMoEPP_S_2(**kwargs):
    return SiTMoEPP(depth=12, hidden_size=384, patch_size=2, num_heads=6, **kwargs)


SiTMoEPP_models = {
    "SiT-MoE++-XL/2": SiTMoEPP_XL_2,
    "SiT-MoE++-L/2": SiTMoEPP_L_2,
    "SiT-MoE++-B/2": SiTMoEPP_B_2,
    "SiT-MoE++-S/2": SiTMoEPP_S_2,
}
