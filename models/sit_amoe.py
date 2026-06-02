import torch
import torch.nn as nn
import torch.utils.checkpoint
from timm.models.vision_transformer import Attention

from .sit import SiT, modulate
from .sit_moe import MoEMlp


# ---------------------------------------------------------------------------
# AttnRes utilities (same as sit_asmoe.py, inlined to avoid circular import)
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def block_attn_res(blocks, partial_block, proj, norm):
    """Cross-block attention aggregation.

    Args:
        blocks: list of completed block tensors, each [B, T, D]
        partial_block: current partial block tensor [B, T, D]
        proj: nn.Linear(D, 1) -- learned pseudo-query
        norm: RMSNorm(D) -- key normalization
    Returns:
        h: aggregated representation [B, T, D]
    """
    V = torch.stack(blocks + [partial_block])  # [N+1, B, T, D]
    K = norm(V)  # [N+1, B, T, D]
    logits = torch.einsum("d, n b t d -> n b t", proj.weight.squeeze(), K)
    h = torch.einsum("n b t, n b t d -> b t d", logits.softmax(0), V)
    return h


# ---------------------------------------------------------------------------
# AMOE block
# ---------------------------------------------------------------------------


class SiTAMOEBlock(nn.Module):
    """SiT block with standard MoE MLP and split compute_attn/compute_mlp for AttnRes."""

    def __init__(
        self,
        hidden_size,
        num_heads,
        mlp_ratio=4.0,
        num_experts=4,
        top_k=2,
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
        self.mlp = MoEMlp(
            hidden_size,
            mlp_ratio=mlp_ratio,
            num_experts=num_experts,
            top_k=top_k,
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True),
        )

    def compute_attn(self, x, c):
        """Attention sublayer with adaLN-Zero conditioning.

        Returns:
            h: post-attention output [B, T, D]
            cached_mod: (shift_mlp, scale_mlp, gate_mlp) for reuse in compute_mlp
        """
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=-1)
        )
        h = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        return h, (shift_mlp, scale_mlp, gate_mlp)

    def compute_mlp(self, x, c, cached_modulation=None):
        """MLP (standard MoE) sublayer with adaLN-Zero conditioning.

        Args:
            x: input [B, T, D] (from AttnRes or post-attention state)
            c: conditioning [B, D]
            cached_modulation: (shift_mlp, scale_mlp, gate_mlp) from compute_attn
        Returns:
            h: post-MLP output [B, T, D]
            aux_loss: MoE load-balancing auxiliary loss (scalar tensor)
        """
        if cached_modulation is not None:
            shift_mlp, scale_mlp, gate_mlp = cached_modulation
        else:
            _, _, _, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)
        mlp_out, aux_loss = self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        h = x + gate_mlp.unsqueeze(1) * mlp_out
        return h, aux_loss


# ---------------------------------------------------------------------------
# AMOE model
# ---------------------------------------------------------------------------


def _checkpointed_block_fn(block, x_attn, c, x_attn_mlp, proj_attn, norm_attn, proj_mlp, norm_mlp,
                           completed_blocks, attn_res_projs_i, attn_res_norms_i,
                           mlp_res_projs_i, mlp_res_norms_i):
    """Single block computation for gradient checkpointing.

    Wraps the full block (AttnRes + Attn + AttnRes + MLP) so that intermediate
    activations are freed after the block and recomputed during backward.
    """
    # AttnRes before attention
    if completed_blocks:
        x_attn_in = block_attn_res(completed_blocks, x_attn, attn_res_projs_i, attn_res_norms_i)
    else:
        x_attn_in = x_attn

    # Attention sublayer
    h_attn, cached_mod = block.compute_attn(x_attn_in, c)

    # AttnRes before MLP
    if completed_blocks:
        x_mlp_in = block_attn_res(completed_blocks, h_attn, mlp_res_projs_i, mlp_res_norms_i)
    else:
        x_mlp_in = h_attn

    # MLP sublayer
    h_mlp, aux_loss = block.compute_mlp(x_mlp_in, c, cached_modulation=cached_mod)
    return h_mlp, aux_loss


class SiTAMOE(SiT):
    def __init__(
        self,
        num_experts=4,
        top_k=2,
        block_size=8,
        gradient_checkpointing=False,
        **kwargs,
    ):
        self._num_experts = num_experts
        self._top_k = top_k
        self._block_size = block_size
        super().__init__(**kwargs)
        # Set after super().__init__() to override parent's default=False
        self._gradient_checkpointing = gradient_checkpointing

    def _build_blocks(self, depth, hidden_size, num_heads, mlp_ratio, block_kwargs):
        blocks = nn.ModuleList([
            SiTAMOEBlock(
                hidden_size=hidden_size,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                num_experts=self._num_experts,
                top_k=self._top_k,
                **block_kwargs,
            )
            for _ in range(depth)
        ])
        # AttnRes parameters: one set per layer for each sublayer (attn + mlp)
        self.attn_res_projs = nn.ModuleList([nn.Linear(hidden_size, 1, bias=False) for _ in range(depth)])
        self.attn_res_norms = nn.ModuleList([RMSNorm(hidden_size) for _ in range(depth)])
        self.mlp_res_projs = nn.ModuleList([nn.Linear(hidden_size, 1, bias=False) for _ in range(depth)])
        self.mlp_res_norms = nn.ModuleList([RMSNorm(hidden_size) for _ in range(depth)])
        return blocks

    def forward(self, x, t, y, return_logvar=False):
        x = self.x_embedder(x) + self.pos_embed
        n, tokens, dim = x.shape

        t_embed = self.t_embedder(t)
        y = self.y_embedder(y, self.training)
        c = t_embed + y

        completed_blocks = []
        partial_block = x
        total_aux_loss = 0.0
        zs = []
        block_boundary = self._block_size // 2

        for i, block in enumerate(self.blocks):
            if self._gradient_checkpointing and self.training:
                # Gradient checkpointing: wrap entire block in checkpoint
                # Pass a snapshot of completed_blocks so recomputation sees the same state
                h_mlp, aux_loss = torch.utils.checkpoint.checkpoint(
                    _checkpointed_block_fn,
                    block, partial_block, c, None, None, None, None, None,
                    list(completed_blocks),  # snapshot, not the live list
                    self.attn_res_projs[i], self.attn_res_norms[i],
                    self.mlp_res_projs[i], self.mlp_res_norms[i],
                    use_reentrant=False,
                )
                total_aux_loss = total_aux_loss + aux_loss
                partial_block = h_mlp
            else:
                # Standard forward (no checkpointing)
                # --- AttnRes before attention sublayer ---
                if completed_blocks:
                    x_attn = block_attn_res(
                        completed_blocks, partial_block,
                        self.attn_res_projs[i], self.attn_res_norms[i],
                    )
                else:
                    x_attn = partial_block

                # --- Attention sublayer ---
                h_attn, cached_mod = block.compute_attn(x_attn, c)
                partial_block = h_attn

                # --- AttnRes before MLP sublayer ---
                if completed_blocks:
                    x_attn_mlp = block_attn_res(
                        completed_blocks, partial_block,
                        self.mlp_res_projs[i], self.mlp_res_norms[i],
                    )
                else:
                    x_attn_mlp = partial_block

                # --- MLP sublayer (standard MoE) ---
                h_mlp, aux_loss = block.compute_mlp(x_attn_mlp, c, cached_modulation=cached_mod)
                total_aux_loss = total_aux_loss + aux_loss
                partial_block = h_mlp

            # --- Block boundary: finalize and reset ---
            if (i + 1) % block_boundary == 0:
                completed_blocks.append(partial_block)
                partial_block = torch.zeros_like(x)

            # --- Projector checkpoint ---
            if self.projectors and (i + 1) == self.encoder_depth:
                zs = [proj(h_mlp.reshape(-1, dim)).reshape(n, tokens, -1) for proj in self.projectors]

        self.aux_loss = total_aux_loss / len(self.blocks)

        x = self.final_layer(h_mlp, c)
        x = self.unpatchify(x)
        if self.learn_sigma:
            x, _ = x.chunk(2, dim=1)
        return x, zs


# ---------------------------------------------------------------------------
# Model configs and registry
# ---------------------------------------------------------------------------


def SiTAMOE_XL_2(**kwargs):
    return SiTAMOE(depth=28, hidden_size=1152, decoder_hidden_size=1152, patch_size=2, num_heads=16, **kwargs)


def SiTAMOE_L_2(**kwargs):
    return SiTAMOE(depth=24, hidden_size=1024, decoder_hidden_size=1024, patch_size=2, num_heads=16, **kwargs)


def SiTAMOE_B_2(**kwargs):
    return SiTAMOE(depth=12, hidden_size=768, decoder_hidden_size=768, patch_size=2, num_heads=12, **kwargs)


def SiTAMOE_S_2(**kwargs):
    return SiTAMOE(depth=12, hidden_size=384, decoder_hidden_size=384, patch_size=2, num_heads=6, **kwargs)


SiTAMOE_models = {
    "SiT-AMOE-XL/2": SiTAMOE_XL_2,
    "SiT-AMOE-L/2": SiTAMOE_L_2,
    "SiT-AMOE-B/2": SiTAMOE_B_2,
    "SiT-AMOE-S/2": SiTAMOE_S_2,
}
