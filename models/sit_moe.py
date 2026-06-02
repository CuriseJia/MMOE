import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from timm.models.vision_transformer import PatchEmbed, Attention, Mlp


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


# ─── MoE components ──────────────────────────────────────────────────────────

class MoEGate(nn.Module):
    def __init__(self, hidden_size, num_experts, top_k):
        super().__init__()
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)
        self.top_k = top_k
        self.num_experts = num_experts

    def forward(self, x):
        logits = self.gate(x)
        scores = F.softmax(logits, dim=-1)
        topk_scores, topk_indices = torch.topk(scores, self.top_k, dim=-1)
        topk_scores = topk_scores / topk_scores.sum(dim=-1, keepdim=True)

        mask = F.one_hot(topk_indices, num_classes=self.num_experts).float().sum(dim=-2)
        f = mask.mean(dim=0)
        P = scores.mean(dim=0)
        aux_loss = self.num_experts * (f * P).sum()

        return topk_scores, topk_indices, aux_loss


class MoEMlp(nn.Module):
    """Standard MoE: num_experts experts, top_k activated per token."""

    def __init__(self, hidden_size, mlp_ratio=4.0, num_experts=4, top_k=2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.experts = nn.ModuleList([
            Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim,
                act_layer=approx_gelu, drop=0)
            for _ in range(num_experts)
        ])
        self.gate = MoEGate(hidden_size, num_experts, top_k)

    def forward(self, x):
        orig_shape = x.shape
        if x.dim() == 3:
            x = x.reshape(-1, x.shape[-1])

        topk_scores, topk_indices, aux_loss = self.gate(x)

        output = torch.zeros_like(x)
        for i, expert in enumerate(self.experts):
            mask = (topk_indices == i)
            token_mask = mask.any(dim=-1)
            if not token_mask.any():
                output = output + 0 * expert(x[:1]).sum()
                continue
            weight = (topk_scores * mask.float()).sum(dim=-1, keepdim=True)
            output[token_mask] = output[token_mask] + weight[token_mask] * expert(x[token_mask])

        return output.view(orig_shape), aux_loss


class SharedMoEMlp(nn.Module):
    """Shared expert MoE: 1 shared expert (always active) + num_experts routed (top_k)."""

    def __init__(self, hidden_size, mlp_ratio=4.0, num_experts=3, top_k=1):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.shared_expert = Mlp(
            in_features=hidden_size, hidden_features=mlp_hidden_dim,
            act_layer=approx_gelu, drop=0,
        )
        self.experts = nn.ModuleList([
            Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim,
                act_layer=approx_gelu, drop=0)
            for _ in range(num_experts)
        ])
        self.gate = MoEGate(hidden_size, num_experts, top_k)

    def forward(self, x):
        orig_shape = x.shape
        if x.dim() == 3:
            x = x.reshape(-1, x.shape[-1])

        shared_out = self.shared_expert(x)

        topk_scores, topk_indices, aux_loss = self.gate(x)
        routed_out = torch.zeros_like(x)
        for i, expert in enumerate(self.experts):
            mask = (topk_indices == i)
            token_mask = mask.any(dim=-1)
            if not token_mask.any():
                routed_out = routed_out + 0 * expert(x[:1]).sum()
                continue
            weight = (topk_scores * mask.float()).sum(dim=-1, keepdim=True)
            routed_out[token_mask] = routed_out[token_mask] + weight[token_mask] * expert(x[token_mask])

        output = shared_out + routed_out
        return output.view(orig_shape), aux_loss


# ─── Blocks ───────────────────────────────────────────────────────────────────

class SiTMoEBlock(nn.Module):
    """SiT block with MoE MLP (adaLN-Zero conditioning)."""

    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0,
                 num_experts=4, top_k=2, **block_kwargs):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(
            hidden_size, num_heads=num_heads, qkv_bias=True,
            qk_norm=block_kwargs.get("qk_norm", False),
        )
        if "fused_attn" in block_kwargs:
            self.attn.fused_attn = block_kwargs["fused_attn"]
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.mlp = MoEMlp(hidden_size, mlp_ratio=mlp_ratio,
                          num_experts=num_experts, top_k=top_k)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True),
        )

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=-1)
        )
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        mlp_out, aux_loss = self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        x = x + gate_mlp.unsqueeze(1) * mlp_out
        return x, aux_loss


class SiTSharedMoEBlock(nn.Module):
    """SiT block with Shared-Expert MoE MLP (adaLN-Zero conditioning)."""

    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0,
                 num_experts=3, top_k=1, **block_kwargs):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(
            hidden_size, num_heads=num_heads, qkv_bias=True,
            qk_norm=block_kwargs.get("qk_norm", False),
        )
        if "fused_attn" in block_kwargs:
            self.attn.fused_attn = block_kwargs["fused_attn"]
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.mlp = SharedMoEMlp(hidden_size, mlp_ratio=mlp_ratio,
                                num_experts=num_experts, top_k=top_k)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True),
        )

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=-1)
        )
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        mlp_out, aux_loss = self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        x = x + gate_mlp.unsqueeze(1) * mlp_out
        return x, aux_loss


# ─── Model classes ────────────────────────────────────────────────────────────

from .sit import SiT


class SiTMoE(SiT):
    """SiT with standard MoE (4 experts, top-2) replacing every MLP."""

    def __init__(self, num_experts=4, top_k=2, **kwargs):
        self._num_experts = num_experts
        self._top_k = top_k
        super().__init__(**kwargs)

    def _build_blocks(self, depth, hidden_size, num_heads, mlp_ratio, block_kwargs):
        return nn.ModuleList([
            SiTMoEBlock(
                hidden_size, num_heads, mlp_ratio=mlp_ratio,
                num_experts=self._num_experts, top_k=self._top_k,
                **block_kwargs,
            )
            for _ in range(depth)
        ])

    def forward(self, x, t, y, return_logvar=False):
        x = self.x_embedder(x) + self.pos_embed
        N, T, D = x.shape

        t_embed = self.t_embedder(t)
        y = self.y_embedder(y, self.training)
        c = t_embed + y

        total_aux_loss = 0.0
        zs = []
        for i, block in enumerate(self.blocks):
            x, aux_loss = block(x, c)
            total_aux_loss = total_aux_loss + aux_loss
            if self.projectors and (i + 1) == self.encoder_depth:
                zs = [proj(x.reshape(-1, D)).reshape(N, T, -1) for proj in self.projectors]

        self.aux_loss = total_aux_loss / len(self.blocks)

        x = self.final_layer(x, c)
        x = self.unpatchify(x)
        if self.learn_sigma:
            x, _ = x.chunk(2, dim=1)
        return x, zs


class SiTSharedMoE(SiT):
    """SiT with shared-expert MoE (1 shared + 3 routed, top-1) replacing every MLP."""

    def __init__(self, num_experts=3, top_k=1, **kwargs):
        self._num_experts = num_experts
        self._top_k = top_k
        super().__init__(**kwargs)

    def _build_blocks(self, depth, hidden_size, num_heads, mlp_ratio, block_kwargs):
        return nn.ModuleList([
            SiTSharedMoEBlock(
                hidden_size, num_heads, mlp_ratio=mlp_ratio,
                num_experts=self._num_experts, top_k=self._top_k,
                **block_kwargs,
            )
            for _ in range(depth)
        ])

    def forward(self, x, t, y, return_logvar=False):
        x = self.x_embedder(x) + self.pos_embed
        N, T, D = x.shape

        t_embed = self.t_embedder(t)
        y = self.y_embedder(y, self.training)
        c = t_embed + y

        total_aux_loss = 0.0
        zs = []
        for i, block in enumerate(self.blocks):
            x, aux_loss = block(x, c)
            total_aux_loss = total_aux_loss + aux_loss
            if self.projectors and (i + 1) == self.encoder_depth:
                zs = [proj(x.reshape(-1, D)).reshape(N, T, -1) for proj in self.projectors]

        self.aux_loss = total_aux_loss / len(self.blocks)

        x = self.final_layer(x, c)
        x = self.unpatchify(x)
        if self.learn_sigma:
            x, _ = x.chunk(2, dim=1)
        return x, zs


# ─── Model configs ────────────────────────────────────────────────────────────

def SiTMoE_XL_2(**kwargs):
    return SiTMoE(depth=28, hidden_size=1152, decoder_hidden_size=1152, patch_size=2, num_heads=16, **kwargs)

def SiTMoE_L_2(**kwargs):
    return SiTMoE(depth=24, hidden_size=1024, decoder_hidden_size=1024, patch_size=2, num_heads=16, **kwargs)

def SiTMoE_B_2(**kwargs):
    return SiTMoE(depth=12, hidden_size=768, decoder_hidden_size=768, patch_size=2, num_heads=12, **kwargs)

def SiTMoE_S_2(**kwargs):
    return SiTMoE(depth=12, hidden_size=384, patch_size=2, num_heads=6, **kwargs)


def SiTSMoE_XL_2(**kwargs):
    return SiTSharedMoE(depth=28, hidden_size=1152, decoder_hidden_size=1152, patch_size=2, num_heads=16, **kwargs)

def SiTSMoE_L_2(**kwargs):
    return SiTSharedMoE(depth=24, hidden_size=1024, decoder_hidden_size=1024, patch_size=2, num_heads=16, **kwargs)

def SiTSMoE_B_2(**kwargs):
    return SiTSharedMoE(depth=12, hidden_size=768, decoder_hidden_size=768, patch_size=2, num_heads=12, **kwargs)

def SiTSMoE_S_2(**kwargs):
    return SiTSharedMoE(depth=12, hidden_size=384, patch_size=2, num_heads=6, **kwargs)


SiTMoE_models = {
    'SiT-MoE-XL/2': SiTMoE_XL_2,
    'SiT-MoE-L/2':  SiTMoE_L_2,
    'SiT-MoE-B/2':  SiTMoE_B_2,
    'SiT-MoE-S/2':  SiTMoE_S_2,
    'SiT-SMoE-XL/2': SiTSMoE_XL_2,
    'SiT-SMoE-L/2':  SiTSMoE_L_2,
    'SiT-SMoE-B/2':  SiTSMoE_B_2,
    'SiT-SMoE-S/2':  SiTSMoE_S_2,
}
