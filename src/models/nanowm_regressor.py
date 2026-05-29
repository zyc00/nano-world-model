"""
NanoWMRegressor: direct latent-space regression (no diffusion).

Reuses the spatial/temporal transformer blocks from NanoWM but:
  - drops the diffusion timestep embedder
  - uses a single learnable conditioning token for adaLN
  - replaces future-frame positions with a learnable mask token
  - FinalLayer outputs the raw latent (in_channels), not noise/v/x

Inference is one-shot: model(z_full, n_context, action) → predicted latents
for all frames. The caller cares about positions >= n_context.
"""
import numpy as np
import torch
import torch.nn as nn
from einops import rearrange, repeat

from .nanowm import (
    PatchEmbed,
    TimestepEmbedder,
    TransformerBlock,
    FinalLayer,
    ActionEmbedder,
    get_1d_rotary_pos_embed,
    get_2d_rotary_pos_embed,
)


class NanoWMRegressor(nn.Module):
    def __init__(
        self,
        input_size=32,
        patch_size=2,
        in_channels=4,
        hidden_size=384,
        depth=12,
        num_heads=6,
        mlp_ratio=4.0,
        num_frames=4,
        use_action=False,
        action_dim=None,
        action_injection_type='additive',
        causal=True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = in_channels
        self.patch_size = patch_size
        self.num_heads = num_heads
        self.num_frames = num_frames
        self.action_injection_type = action_injection_type
        self.causal = causal

        self.use_action = use_action
        self.action_dim = action_dim
        if self.use_action:
            assert action_dim is not None, "action_dim must be specified when use_action=True"
            self.action_embedder = ActionEmbedder(action_dim, hidden_size)

        self.x_embedder = PatchEmbed(input_size, patch_size, in_channels, hidden_size)

        # Learnable mask token used at future-frame positions (latent space, pre-patchify).
        # Broadcast to [B, n_future, C, H, W] in forward().
        self.mask_token = nn.Parameter(torch.zeros(1, 1, in_channels, input_size, input_size))

        # Learnable conditioning token; replaces the diffusion timestep embedding.
        # Feeds adaLN modulation as a constant per-sample vector.
        self.cond_token = nn.Parameter(torch.zeros(1, hidden_size))

        num_patches = self.x_embedder.num_patches
        self.num_patches = num_patches
        head_dim = hidden_size // num_heads
        grid_size = int(num_patches ** 0.5)
        self.register_buffer("spatial_rope_freqs", get_2d_rotary_pos_embed(head_dim, grid_size), persistent=False)
        self.register_buffer("temporal_rope_freqs", get_1d_rotary_pos_embed(head_dim, num_frames), persistent=False)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size))
        self.temp_embed = nn.Parameter(torch.zeros(1, num_frames, hidden_size))
        self.hidden_size = hidden_size

        self.blocks = nn.ModuleList([
            TransformerBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio,
                             action_injection_type=action_injection_type) for _ in range(depth)
        ])

        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)
        self.initialize_weights()

    def initialize_weights(self):
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        nn.init.normal_(self.pos_embed, std=0.02)
        nn.init.normal_(self.temp_embed, std=0.02)
        nn.init.normal_(self.mask_token, std=0.02)
        nn.init.normal_(self.cond_token, std=0.02)

        w = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj.bias, 0)

        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
            if hasattr(block, 'action_adaLN_modulation'):
                nn.init.constant_(block.action_adaLN_modulation[-1].weight, 0)
                nn.init.constant_(block.action_adaLN_modulation[-1].bias, 0)
            if hasattr(block, 'film_modulation'):
                nn.init.constant_(block.film_modulation[-1].weight, 0)
                nn.init.constant_(block.film_modulation[-1].bias, 0)
            if hasattr(block, 'cross_attn'):
                nn.init.constant_(block.cross_attn.proj.weight, 0)
                nn.init.constant_(block.cross_attn.proj.bias, 0)

        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def unpatchify(self, x):
        c = self.out_channels
        p = self.x_embedder.patch_size[0]
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]
        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        x = torch.einsum('nhwpqc->nchpwq', x)
        return x.reshape(shape=(x.shape[0], c, h * p, h * p))

    def forward(self, z, n_context, action=None, use_fp16=False):
        """
        z:         [B, T, C, H, W]   full latent sequence; positions >= n_context are
                                     replaced internally with the learnable mask token.
        n_context: int               number of leading frames used as conditioning.
        action:    [B, T, action_dim] optional; per-frame action (will be shifted internally
                                     so frame t conditions on a_{t-1}, matching NanoWM).
        Returns:   [B, T, C, H, W]   predicted latents. Only positions >= n_context are
                                     meaningful for loss/eval.
        """
        if use_fp16:
            z = z.to(dtype=torch.float16)

        B, T, C, H, W = z.shape
        assert T <= self.num_frames, f"got T={T} > num_frames={self.num_frames}"

        # Replace future positions with learnable mask token (in latent space)
        if n_context < T:
            mask = self.mask_token.expand(B, T - n_context, C, H, W)
            z = torch.cat([z[:, :n_context], mask], dim=1)

        # Action embedding with t-1 shift (matches NanoWM convention)
        action_emb = None
        if self.use_action and action is not None:
            action_emb_all = self.action_embedder(action)
            action_emb = torch.cat([
                torch.zeros_like(action_emb_all[:, :1, :]),
                action_emb_all[:, :-1, :],
            ], dim=1)
            if use_fp16:
                action_emb = action_emb.to(dtype=torch.float16)

        num_patches = self.pos_embed.shape[1]
        action_emb_spatial_in = None
        action_emb_temp_in = None
        if action_emb is not None:
            action_emb_spatial_in = rearrange(action_emb, 'b f d -> (b f) 1 d')
            action_emb_temp_in = repeat(action_emb, 'b f d -> (b p) f d', p=num_patches)

        # Patchify
        x = rearrange(z, 'b f c h w -> (b f) c h w')
        x = self.x_embedder(x) + self.pos_embed

        # adaLN conditioning: just the learnable cond_token, broadcast across batch/frame/patch
        cond_spatial = self.cond_token.expand(B * T, -1)            # [B*T, D]
        cond_temp = self.cond_token.expand(B * num_patches, -1)     # [B*P, D]

        for i in range(0, len(self.blocks), 2):
            spatial_block, temp_block = self.blocks[i:i + 2]

            c = cond_spatial
            spatial_action = None
            if action_emb is not None:
                if self.action_injection_type == 'adaln_fuse':
                    c = c + action_emb_spatial_in.squeeze(1)
                else:
                    spatial_action = action_emb_spatial_in

            x = spatial_block(x, c, action_emb=spatial_action, rope_freqs=self.spatial_rope_freqs, is_causal=False)

            x = rearrange(x, '(b f) t d -> (b t) f d', b=B)
            if i == 0:
                x = x + self.temp_embed[:, :T]

            c = cond_temp
            temporal_action = None
            if action_emb is not None:
                if self.action_injection_type == 'adaln_fuse':
                    if c.ndim == 2:
                        c = c.unsqueeze(1) + action_emb_temp_in
                    else:
                        c = c + action_emb_temp_in
                else:
                    temporal_action = action_emb_temp_in

            x = temp_block(x, c, action_emb=temporal_action, rope_freqs=self.temporal_rope_freqs, is_causal=self.causal)
            x = rearrange(x, '(b t) f d -> (b f) t d', b=B)

        x = self.final_layer(x, cond_spatial)
        x = self.unpatchify(x)
        x = rearrange(x, '(b f) c h w -> b f c h w', b=B)
        return x


class NanoWMRegressorMIP(nn.Module):
    """
    MIP-style two-step regressor (from `simchowitzlabpublic/much-ado-about-noising`).

    Same backbone as NanoWMRegressor but conditioned on a per-sample scalar `t`
    via an adaLN timestep embedding (re-added). Caller is responsible for
    constructing the input z (mask token for the "step 0" pass, noisy GT / pred_0
    for the "step t_two_step" pass). Use `make_step0_input(z, n_context)` to fill
    future positions with the learnable mask token.

    The two-step training/inference protocol lives in train_experiment.py.
    """
    def __init__(
        self,
        input_size=32,
        patch_size=2,
        in_channels=4,
        hidden_size=384,
        depth=12,
        num_heads=6,
        mlp_ratio=4.0,
        num_frames=4,
        use_action=False,
        action_dim=None,
        action_injection_type='additive',
        causal=True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = in_channels
        self.patch_size = patch_size
        self.num_heads = num_heads
        self.num_frames = num_frames
        self.action_injection_type = action_injection_type
        self.causal = causal

        self.use_action = use_action
        self.action_dim = action_dim
        if self.use_action:
            assert action_dim is not None
            self.action_embedder = ActionEmbedder(action_dim, hidden_size)

        self.x_embedder = PatchEmbed(input_size, patch_size, in_channels, hidden_size)
        # Re-added: timestep embedder for the per-sample MIP anchor (0 / t_two_step).
        self.t_embedder = TimestepEmbedder(hidden_size)

        # MIP step 0 uses literal zeros at future positions (not a learnable token),
        # matching the reference `act_0 = torch.zeros_like(act)`. Kept as a buffer
        # so existing `make_step0_input` callers don't need to change.
        self.register_buffer(
            "mask_token",
            torch.zeros(1, 1, in_channels, input_size, input_size),
            persistent=False,
        )

        num_patches = self.x_embedder.num_patches
        self.num_patches = num_patches
        head_dim = hidden_size // num_heads
        grid_size = int(num_patches ** 0.5)
        self.register_buffer("spatial_rope_freqs", get_2d_rotary_pos_embed(head_dim, grid_size), persistent=False)
        self.register_buffer("temporal_rope_freqs", get_1d_rotary_pos_embed(head_dim, num_frames), persistent=False)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size))
        self.temp_embed = nn.Parameter(torch.zeros(1, num_frames, hidden_size))
        self.hidden_size = hidden_size

        self.blocks = nn.ModuleList([
            TransformerBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio,
                             action_injection_type=action_injection_type) for _ in range(depth)
        ])
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)
        self.initialize_weights()

    def initialize_weights(self):
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        nn.init.normal_(self.pos_embed, std=0.02)
        nn.init.normal_(self.temp_embed, std=0.02)
        # mask_token is a frozen-zero buffer (not learnable) — no init needed.
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        w = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj.bias, 0)

        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
            if hasattr(block, 'action_adaLN_modulation'):
                nn.init.constant_(block.action_adaLN_modulation[-1].weight, 0)
                nn.init.constant_(block.action_adaLN_modulation[-1].bias, 0)
            if hasattr(block, 'film_modulation'):
                nn.init.constant_(block.film_modulation[-1].weight, 0)
                nn.init.constant_(block.film_modulation[-1].bias, 0)
            if hasattr(block, 'cross_attn'):
                nn.init.constant_(block.cross_attn.proj.weight, 0)
                nn.init.constant_(block.cross_attn.proj.bias, 0)

        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def unpatchify(self, x):
        c = self.out_channels
        p = self.x_embedder.patch_size[0]
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]
        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        x = torch.einsum('nhwpqc->nchpwq', x)
        return x.reshape(shape=(x.shape[0], c, h * p, h * p))

    def make_step0_input(self, z, n_context):
        """Replace future positions of z with the learnable mask token. Returns a new tensor."""
        B, T, C, H, W = z.shape
        if n_context >= T:
            return z
        mask = self.mask_token.expand(B, T - n_context, C, H, W)
        return torch.cat([z[:, :n_context], mask], dim=1)

    def forward(self, z, t, action=None, use_fp16=False):
        """
        z:      [B, T, C, H, W]   fully-populated input (caller handles masking / noise)
        t:      [B]               per-sample MIP anchor (scalar in [0, 1])
        action: [B, T, action_dim]
        Returns: [B, T, C, H, W]  raw latent prediction
        """
        if use_fp16:
            z = z.to(dtype=torch.float16)

        B, T, C, H, W = z.shape
        assert T <= self.num_frames

        # Action embedding with t-1 shift (matches NanoWM)
        action_emb = None
        if self.use_action and action is not None:
            action_emb_all = self.action_embedder(action)
            action_emb = torch.cat([
                torch.zeros_like(action_emb_all[:, :1, :]),
                action_emb_all[:, :-1, :],
            ], dim=1)
            if use_fp16:
                action_emb = action_emb.to(dtype=torch.float16)

        num_patches = self.pos_embed.shape[1]
        action_emb_spatial_in = None
        action_emb_temp_in = None
        if action_emb is not None:
            action_emb_spatial_in = rearrange(action_emb, 'b f d -> (b f) 1 d')
            action_emb_temp_in = repeat(action_emb, 'b f d -> (b p) f d', p=num_patches)

        # Patchify
        x = rearrange(z, 'b f c h w -> (b f) c h w')
        x = self.x_embedder(x) + self.pos_embed

        # Timestep embedding (per-sample); t is the raw MIP anchor in [0, 1],
        # matching the reference implementation in much-ado-about-noising.
        t_emb = self.t_embedder(t, use_fp16=use_fp16)                       # [B, D]
        cond_spatial = repeat(t_emb, 'b d -> (b f) d', f=T)                  # [B*T, D]
        cond_temp = repeat(t_emb, 'b d -> (b p) d', p=num_patches)           # [B*P, D]

        for i in range(0, len(self.blocks), 2):
            spatial_block, temp_block = self.blocks[i:i + 2]

            c = cond_spatial
            spatial_action = None
            if action_emb is not None:
                if self.action_injection_type == 'adaln_fuse':
                    c = c + action_emb_spatial_in.squeeze(1)
                else:
                    spatial_action = action_emb_spatial_in
            x = spatial_block(x, c, action_emb=spatial_action, rope_freqs=self.spatial_rope_freqs, is_causal=False)

            x = rearrange(x, '(b f) t d -> (b t) f d', b=B)
            if i == 0:
                x = x + self.temp_embed[:, :T]

            c = cond_temp
            temporal_action = None
            if action_emb is not None:
                if self.action_injection_type == 'adaln_fuse':
                    if c.ndim == 2:
                        c = c.unsqueeze(1) + action_emb_temp_in
                    else:
                        c = c + action_emb_temp_in
                else:
                    temporal_action = action_emb_temp_in
            x = temp_block(x, c, action_emb=temporal_action, rope_freqs=self.temporal_rope_freqs, is_causal=self.causal)
            x = rearrange(x, '(b t) f d -> (b f) t d', b=B)

        x = self.final_layer(x, cond_spatial)
        x = self.unpatchify(x)
        return rearrange(x, '(b f) c h w -> b f c h w', b=B)


def NanoWMRegressor_S_2(**kwargs):
    return NanoWMRegressor(depth=12, hidden_size=384, patch_size=2, num_heads=6, **kwargs)

def NanoWMRegressor_S_4(**kwargs):
    return NanoWMRegressor(depth=12, hidden_size=384, patch_size=4, num_heads=6, **kwargs)

def NanoWMRegressor_B_2(**kwargs):
    return NanoWMRegressor(depth=12, hidden_size=768, patch_size=2, num_heads=12, **kwargs)

def NanoWMRegressor_L_2(**kwargs):
    return NanoWMRegressor(depth=24, hidden_size=1024, patch_size=2, num_heads=16, **kwargs)


def NanoWMRegressorMIP_S_2(**kwargs):
    return NanoWMRegressorMIP(depth=12, hidden_size=384, patch_size=2, num_heads=6, **kwargs)

def NanoWMRegressorMIP_B_2(**kwargs):
    return NanoWMRegressorMIP(depth=12, hidden_size=768, patch_size=2, num_heads=12, **kwargs)


NanoWMRegressor_models = {
    'NanoWM-S/2-Regression': NanoWMRegressor_S_2,
    'NanoWM-S/4-Regression': NanoWMRegressor_S_4,
    'NanoWM-B/2-Regression': NanoWMRegressor_B_2,
    'NanoWM-L/2-Regression': NanoWMRegressor_L_2,
    'NanoWM-S/2-MIP': NanoWMRegressorMIP_S_2,
    'NanoWM-B/2-MIP': NanoWMRegressorMIP_B_2,
}
