#!/usr/bin/env python
# coding: utf-8

import math
import typing
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _get_num_heads(n_channels: int, head_dim: int = 32) -> int:
    """Choose a valid number of attention heads dividing `n_channels`."""
    num_heads = max(1, n_channels // head_dim)
    while num_heads > 1 and (n_channels % num_heads) != 0:
        num_heads -= 1
    return num_heads


class TimeEmbedding(nn.Module):
    def __init__(self, n_channels: int):
        """
        Initialize the TimeEmbedding module.

        Args:
            n_channels (int): Number of channels for the embedding.
        """
        super().__init__()

        self.n_channels = n_channels
        self.model = nn.Sequential(
            nn.Linear(n_channels // 4, n_channels // 2),
            nn.SiLU(),
            nn.Linear(n_channels // 2, n_channels),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the TimeEmbedding module.

        Args:
            t (torch.Tensor): Input tensor of shape (B,).

        Returns:
            torch.Tensor: Output tensor after embedding of shape (B, n_channels).
        """
        half_dim = self.n_channels // 8
        emb = math.log(10_000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device, dtype=torch.float32) * -emb)
        emb = t[:, None].float() * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=1)
        return self.model(emb)


class ConditionEmbedding(nn.Module):
    """
    Embeds scalar conditioning vectors (e.g. volume fractions) with:
      - optional standardization (mean/std buffers),
      - scaled sinusoidal/Fourier encoding suitable for [0, 1] scalars,
      - optional per-condition presence masks (value, is_present),
      - a learned null embedding for classifier-free guidance (CFG),
      - optional per-property token projection for multi-token CrossAttention.
    """

    def __init__(
        self,
        n_channels: int,
        condition_dim: int,
        emb_type: str = "linear",
        input_scale: float = 1000.0,
        per_cond_mask: bool = False,
        token_dim: typing.Optional[int] = None,
    ):
        super().__init__()
        self.n_channels = n_channels
        self.condition_dim = condition_dim
        self.emb_type = emb_type
        self.input_scale = input_scale
        self.per_cond_mask = per_cond_mask
        self.token_dim = token_dim

        # Optional standardization statistics (can be set via set_stats)
        self.register_buffer("cond_mean", torch.zeros(condition_dim), persistent=True)
        self.register_buffer("cond_std", torch.ones(condition_dim), persistent=True)

        # Learned unconditional ("null") embedding for CFG
        self.null_cond_emb = nn.Parameter(torch.zeros(1, n_channels))

        effective_dim = condition_dim * 2 if per_cond_mask else condition_dim

        if emb_type in ("sinusoidal", "fourier"):
            self.embedding_dim = max(8, (n_channels // 8))
            in_features = effective_dim * self.embedding_dim * 2
            self.model = nn.Sequential(
                nn.Linear(in_features, n_channels * 2),
                nn.SiLU(),
                nn.Linear(n_channels * 2, n_channels * 2),
                nn.SiLU(),
                nn.Linear(n_channels * 2, n_channels),
            )
        else:
            self.model = nn.Sequential(
                nn.Linear(effective_dim, n_channels * 2),
                nn.SiLU(),
                nn.Linear(n_channels * 2, n_channels * 2),
                nn.SiLU(),
                nn.Linear(n_channels * 2, n_channels),
            )

        # Optional multi-token projection: one token per scalar property
        if token_dim is not None:
            per_prop_in = 2 if per_cond_mask else 1
            self.token_proj = nn.Sequential(
                nn.Linear(per_prop_in, token_dim),
                nn.SiLU(),
                nn.Linear(token_dim, token_dim),
            )
            self.property_emb = nn.Parameter(torch.randn(1, condition_dim, token_dim) * 0.02)
            self.null_tokens = nn.Parameter(torch.zeros(1, condition_dim, token_dim))
        else:
            self.token_proj = None
            self.property_emb = None
            self.null_tokens = None

    def set_stats(self, mean: torch.Tensor, std: torch.Tensor):
        self.cond_mean.copy_(mean.to(self.cond_mean.device, dtype=self.cond_mean.dtype))
        self.cond_std.copy_(std.clamp(min=1e-6).to(self.cond_std.device, dtype=self.cond_std.dtype))

    def _prepare_inputs(
        self, c: torch.Tensor, cond_mask: typing.Optional[torch.Tensor] = None
    ) -> typing.Tuple[torch.Tensor, typing.Optional[torch.Tensor]]:
        c_norm = (c.float() - self.cond_mean) / self.cond_std
        if self.per_cond_mask:
            if cond_mask is None:
                cond_mask = torch.ones_like(c_norm)
            else:
                cond_mask = cond_mask.to(c_norm.dtype)
            c_norm = c_norm * cond_mask
            return c_norm, cond_mask
        return c_norm, None

    def _sinusoidal_encode(self, x: torch.Tensor) -> torch.Tensor:
        half_dim = self.embedding_dim
        emb = math.log(10_000) / max(1, half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=x.device, dtype=torch.float32) * -emb)
        # Scale [0, 1] / standardized scalars so frequencies cover multiple cycles
        scaled = x.unsqueeze(-1) * self.input_scale
        emb = scaled * emb.view(1, 1, -1)
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb.view(x.shape[0], -1)

    def forward(
        self,
        c: typing.Optional[torch.Tensor],
        batch_size: typing.Optional[int] = None,
        cond_mask: typing.Optional[torch.Tensor] = None,
        drop_mask: typing.Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if c is None:
            assert batch_size is not None, "batch_size must be provided when c is None"
            return self.null_cond_emb.expand(batch_size, -1)

        c_norm, mask = self._prepare_inputs(c, cond_mask)
        x_in = torch.cat((c_norm, mask), dim=-1) if mask is not None else c_norm

        if self.emb_type in ("sinusoidal", "fourier"):
            emb = self.model(self._sinusoidal_encode(x_in))
        else:
            emb = self.model(x_in)

        if drop_mask is not None:
            emb = torch.where(drop_mask[:, None], self.null_cond_emb.to(emb.dtype), emb)

        return emb

    def forward_tokens(
        self,
        c: typing.Optional[torch.Tensor],
        batch_size: typing.Optional[int] = None,
        cond_mask: typing.Optional[torch.Tensor] = None,
        drop_mask: typing.Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert self.token_proj is not None, "token_dim must be set to use forward_tokens"
        if c is None:
            assert batch_size is not None, "batch_size must be provided when c is None"
            return self.null_tokens.expand(batch_size, -1, -1)

        c_norm, mask = self._prepare_inputs(c, cond_mask)
        if mask is not None:
            prop_in = torch.stack((c_norm, mask), dim=-1)  # (B, condition_dim, 2)
        else:
            prop_in = c_norm.unsqueeze(-1)  # (B, condition_dim, 1)

        tokens = self.token_proj(prop_in) + self.property_emb
        if drop_mask is not None:
            tokens = torch.where(
                drop_mask[:, None, None], self.null_tokens.to(tokens.dtype), tokens
            )
        return tokens


class SelfAttention(nn.Module):
    """Pre-norm multi-head 3D self-attention using PyTorch scaled_dot_product_attention."""

    def __init__(self, n_channels: int, head_dim: int = 32, n_groups: int = 8):
        super().__init__()
        self.n_channels = n_channels
        self.num_heads = _get_num_heads(n_channels, head_dim)
        self.head_dim = n_channels // self.num_heads

        self.norm = nn.GroupNorm(min(n_groups, n_channels), n_channels)
        self.qkv = nn.Conv3d(n_channels, n_channels * 3, kernel_size=1, bias=False)
        self.out_proj = nn.Conv3d(n_channels, n_channels, kernel_size=1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w, d = x.shape
        n = h * w * d

        qkv = self.qkv(self.norm(x))
        q, k, v = qkv.view(b, 3, self.num_heads, self.head_dim, n).unbind(dim=1)
        # (B, heads, N, head_dim)
        # contiguous: fused SDPA kernels need stride 1 in the last dim, otherwise
        # it falls back to the math kernel, which materializes N x N in fp32
        q = q.transpose(-2, -1).contiguous()
        k = k.transpose(-2, -1).contiguous()
        v = v.transpose(-2, -1).contiguous()

        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(-2, -1).contiguous().view(b, c, h, w, d)
        return x + self.out_proj(out)


class CrossAttention(nn.Module):
    """Pre-norm multi-head 3D cross-attention over condition/SR tokens."""

    def __init__(
        self,
        n_channels: int,
        context_dim: int,
        head_dim: int = 32,
        n_groups: int = 8,
    ):
        super().__init__()
        self.n_channels = n_channels
        self.num_heads = _get_num_heads(n_channels, head_dim)
        self.head_dim = n_channels // self.num_heads

        self.norm = nn.GroupNorm(min(n_groups, n_channels), n_channels)
        self.context_norm = nn.LayerNorm(context_dim)
        self.to_q = nn.Conv3d(n_channels, n_channels, kernel_size=1, bias=False)
        self.to_kv = nn.Linear(context_dim, n_channels * 2, bias=False)
        self.out_proj = nn.Conv3d(n_channels, n_channels, kernel_size=1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Feature map (B, C, H, W, D)
            context: Condition tokens (B, K, context_dim)
        """
        b, c, h, w, d = x.shape
        n = h * w * d
        k_len = context.shape[1]

        q = self.to_q(self.norm(x))
        q = q.view(b, self.num_heads, self.head_dim, n).transpose(-2, -1).contiguous()

        ctx = self.context_norm(context)
        k, v = self.to_kv(ctx).view(b, k_len, 2, self.num_heads, self.head_dim).unbind(dim=2)
        k = k.transpose(1, 2)  # (B, heads, K, head_dim)
        v = v.transpose(1, 2)

        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(-2, -1).contiguous().view(b, c, h, w, d)
        return x + self.out_proj(out)


class SpatialCondEncoder(nn.Module):
    """
    Lightweight 3D encoder turning a super-resolution / spatial conditioning volume
    (B, sr_channels, H, W, D) into low-res spatial tokens (B, K, token_dim).
    """

    def __init__(self, in_channels: int, token_dim: int, downsample_steps: int = 3):
        super().__init__()
        layers = []
        ch = in_channels
        mid_ch = max(16, token_dim // 4)
        for i in range(downsample_steps):
            out_ch = token_dim if i == downsample_steps - 1 else min(token_dim, mid_ch * (2**i))
            layers.append(nn.Conv3d(ch, out_ch, kernel_size=3, stride=2, padding=1))
            layers.append(nn.GroupNorm(min(8, out_ch), out_ch))
            layers.append(nn.SiLU())
            ch = out_ch
        self.net = nn.Sequential(*layers)

    def forward(self, sr_img: torch.Tensor) -> torch.Tensor:
        feat = self.net(sr_img)  # (B, token_dim, h, w, d)
        b, c, h, w, d = feat.shape
        return feat.view(b, c, h * w * d).transpose(1, 2).contiguous()


class ResidualBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_channels: int,
        n_groups: int = 8,
        dropout: float = 0.1,
        condition_injection: str = "adagn",
    ):
        super().__init__()
        self.condition_injection = condition_injection

        self.conv1 = nn.Sequential(
            nn.GroupNorm(min(n_groups, in_channels), in_channels),
            nn.SiLU(),
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.Dropout3d(dropout) if dropout > 0.0 else nn.Identity(),
        )

        self.norm2 = nn.GroupNorm(min(n_groups, out_channels), out_channels)
        self.act2 = nn.SiLU()
        self.conv2_proj = nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1)

        if in_channels != out_channels:
            self.shortcut = nn.Conv3d(in_channels, out_channels, kernel_size=1)
        else:
            self.shortcut = nn.Identity()

        if self.condition_injection == "adagn":
            # Predict scale and shift applied AFTER norm2 (ADM-style AdaGN)
            self.emb_layers = nn.Sequential(
                nn.SiLU(),
                nn.Linear(time_channels, out_channels * 2),
            )
            nn.init.zeros_(self.emb_layers[1].weight)
            nn.init.zeros_(self.emb_layers[1].bias)
            self.time_emb = None
            self.cond_adapter = None
        else:
            self.emb_layers = None
            self.time_emb = nn.Sequential(nn.SiLU(), nn.Linear(time_channels, out_channels))
            if self.condition_injection == "film":
                self.cond_adapter = nn.Sequential(
                    nn.SiLU(),
                    nn.Linear(time_channels, out_channels * 2),
                )
                nn.init.zeros_(self.cond_adapter[1].weight)
                nn.init.zeros_(self.cond_adapter[1].bias)
            else:
                self.cond_adapter = None

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, c: typing.Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        h = self.conv1(x)

        if self.condition_injection == "adagn":
            # `t` already holds combined (time_emb + cond_emb) in AdaGN mode
            emb_out = self.emb_layers(t)
            scale, shift = emb_out.chunk(2, dim=1)
            h = self.norm2(h) * (1.0 + scale[:, :, None, None, None]) + shift[:, :, None, None, None]
            h = self.conv2_proj(self.act2(h))
        else:
            time = self.time_emb(t)
            h = h + time[:, :, None, None, None]
            if self.condition_injection == "film" and c is not None:
                cond_vec = self.cond_adapter(c)
                scale, shift = cond_vec.chunk(2, dim=1)
                h = h * (1.0 + scale[:, :, None, None, None]) + shift[:, :, None, None, None]
            h = self.conv2_proj(self.act2(self.norm2(h)))

        return h + self.shortcut(x)


class DownBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_channels: int,
        has_attn: bool,
        dropout: float,
        condition_injection: str = "adagn",
        has_cross_attn: bool = False,
        context_dim: typing.Optional[int] = None,
        head_dim: int = 32,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.res = ResidualBlock(
            in_channels,
            out_channels,
            time_channels,
            dropout=dropout,
            condition_injection=condition_injection,
        )
        self.attn = SelfAttention(out_channels, head_dim=head_dim) if has_attn else nn.Identity()
        self.cross_attn = (
            CrossAttention(out_channels, context_dim, head_dim=head_dim)
            if (has_cross_attn and context_dim is not None)
            else None
        )

    def _forward_impl(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        c: typing.Optional[torch.Tensor],
        context: typing.Optional[torch.Tensor],
    ) -> torch.Tensor:
        x = self.res(x, t, c)
        x = self.attn(x)
        if self.cross_attn is not None and context is not None:
            x = self.cross_attn(x, context)
        return x

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        c: typing.Optional[torch.Tensor] = None,
        context: typing.Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.use_checkpoint and self.training and x.requires_grad:
            return checkpoint(self._forward_impl, x, t, c, context, use_reentrant=False)
        return self._forward_impl(x, t, c, context)


class UpBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_channels: int,
        has_attn: bool,
        dropout: float,
        condition_injection: str = "adagn",
        has_cross_attn: bool = False,
        context_dim: typing.Optional[int] = None,
        head_dim: int = 32,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.res = ResidualBlock(
            in_channels + out_channels,
            out_channels,
            time_channels,
            dropout=dropout,
            condition_injection=condition_injection,
        )
        self.attn = SelfAttention(out_channels, head_dim=head_dim) if has_attn else nn.Identity()
        self.cross_attn = (
            CrossAttention(out_channels, context_dim, head_dim=head_dim)
            if (has_cross_attn and context_dim is not None)
            else None
        )

    def _forward_impl(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        c: typing.Optional[torch.Tensor],
        context: typing.Optional[torch.Tensor],
    ) -> torch.Tensor:
        x = self.res(x, t, c)
        x = self.attn(x)
        if self.cross_attn is not None and context is not None:
            x = self.cross_attn(x, context)
        return x

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        c: typing.Optional[torch.Tensor] = None,
        context: typing.Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.use_checkpoint and self.training and x.requires_grad:
            return checkpoint(self._forward_impl, x, t, c, context, use_reentrant=False)
        return self._forward_impl(x, t, c, context)


class MiddleBlock(nn.Module):
    def __init__(
        self,
        n_channels: int,
        time_channels: int,
        middle_attn: bool = False,
        condition_injection: str = "adagn",
        has_cross_attn: bool = False,
        context_dim: typing.Optional[int] = None,
        head_dim: int = 32,
    ):
        super().__init__()
        self.res1 = ResidualBlock(
            n_channels, n_channels, time_channels, dropout=0, condition_injection=condition_injection
        )
        self.attn = SelfAttention(n_channels, head_dim=head_dim) if middle_attn else nn.Identity()
        self.cross_attn = (
            CrossAttention(n_channels, context_dim, head_dim=head_dim)
            if (has_cross_attn and context_dim is not None)
            else None
        )
        self.res2 = ResidualBlock(
            n_channels, n_channels, time_channels, dropout=0, condition_injection=condition_injection
        )

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        c: typing.Optional[torch.Tensor] = None,
        context: typing.Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = self.res1(x, t, c)
        x = self.attn(x)
        if self.cross_attn is not None and context is not None:
            x = self.cross_attn(x, context)
        x = self.res2(x, t, c)
        return x


class Upsample(nn.Module):
    """Scale up the feature map by 2x."""

    def __init__(self, n_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv3d(n_channels, n_channels, kernel_size=3, stride=1, padding="same"),
        )

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        c: typing.Optional[torch.Tensor] = None,
        context: typing.Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.conv(x)


class Downsample(nn.Module):
    """Scale down the feature map by 1/2x."""

    def __init__(self, n_channels: int):
        super().__init__()
        self.conv = nn.Conv3d(n_channels, n_channels, 3, 2, 1)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        c: typing.Optional[torch.Tensor] = None,
        context: typing.Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.conv(x)


class UNet(nn.Module):
    def __init__(
        self,
        image_channels: int = 1,
        n_channels: int = 64,
        ch_mults=(1, 2, 2, 4),
        is_attn=(False, False, False, True),
        n_blocks: int = 2,
        middle_attn: bool = True,
        dropout: float = 0.05,
        condition_dim: typing.Optional[int] = None,
        cross_attn: bool = False,
        condition_emb_type: str = "linear",
        condition_injection: str = "adagn",
        cond_input_scale: float = 1000.0,
        per_cond_mask: bool = False,
        sr_channels: int = 0,
        sr_cross_attn: bool = False,
        cross_attn_res: typing.Optional[typing.Sequence[bool]] = None,
        grad_checkpoint_stages: typing.Optional[typing.Sequence[bool]] = None,
        attn_head_dim: int = 32,
    ):
        super().__init__()
        self.condition_injection = condition_injection
        self.sr_channels = sr_channels
        self.sr_cross_attn = sr_cross_attn
        self.cross_attn_enabled = cross_attn

        if isinstance(dropout, (float, int)):
            dropout = [float(dropout)] * len(ch_mults)
        n_resolutions = len(ch_mults)

        if cross_attn_res is None:
            # By default, apply cross-attention only at stages that already use attention (low-res)
            cross_attn_res = tuple(bool(a) for a in is_attn)
        if grad_checkpoint_stages is None:
            grad_checkpoint_stages = tuple(False for _ in range(n_resolutions))

        self.image_proj = nn.Conv3d(
            image_channels + sr_channels, n_channels, kernel_size=3, padding=1
        )
        time_dim = n_channels * 4
        self.time_emb = TimeEmbedding(time_dim)

        context_dim = time_dim if (cross_attn or sr_cross_attn) else None

        if condition_dim is not None:
            self.condition_emb = ConditionEmbedding(
                time_dim,
                condition_dim,
                emb_type=condition_emb_type,
                input_scale=cond_input_scale,
                per_cond_mask=per_cond_mask,
                token_dim=context_dim if cross_attn else None,
            )
            if self.condition_injection == "add":
                self.time_concat = nn.Linear(time_dim, time_dim)
                nn.init.zeros_(self.time_concat.weight)
                nn.init.zeros_(self.time_concat.bias)
            else:
                self.time_concat = None
        else:
            self.condition_emb = None
            self.time_concat = None

        if sr_cross_attn and sr_channels > 0:
            self.sr_encoder = SpatialCondEncoder(
                sr_channels, context_dim, downsample_steps=max(1, n_resolutions - 1)
            )
        else:
            self.sr_encoder = None

        down = []
        out_channels = in_channels = n_channels
        for i, drop_val in zip(range(n_resolutions), dropout):
            out_channels = in_channels * ch_mults[i]
            stage_cross = bool(cross_attn_res[i]) and (context_dim is not None)
            stage_ckpt = bool(grad_checkpoint_stages[i])
            for _ in range(n_blocks):
                down.append(
                    DownBlock(
                        in_channels,
                        out_channels,
                        time_dim,
                        bool(is_attn[i]),
                        drop_val,
                        condition_injection=condition_injection,
                        has_cross_attn=stage_cross,
                        context_dim=context_dim,
                        head_dim=attn_head_dim,
                        use_checkpoint=stage_ckpt,
                    )
                )
                in_channels = out_channels
            if i < n_resolutions - 1:
                down.append(Downsample(in_channels))
        self.down = nn.ModuleList(down)

        self.middle = MiddleBlock(
            out_channels,
            time_dim,
            middle_attn=middle_attn,
            condition_injection=condition_injection,
            has_cross_attn=(context_dim is not None),
            context_dim=context_dim,
            head_dim=attn_head_dim,
        )

        up = []
        in_channels = out_channels
        for i, drop_val in zip(reversed(range(n_resolutions)), reversed(dropout)):
            out_channels = in_channels
            stage_cross = bool(cross_attn_res[i]) and (context_dim is not None)
            stage_ckpt = bool(grad_checkpoint_stages[i])
            for _ in range(n_blocks):
                up.append(
                    UpBlock(
                        in_channels,
                        out_channels,
                        time_dim,
                        bool(is_attn[i]),
                        drop_val,
                        condition_injection=condition_injection,
                        has_cross_attn=stage_cross,
                        context_dim=context_dim,
                        head_dim=attn_head_dim,
                        use_checkpoint=stage_ckpt,
                    )
                )
            out_channels = in_channels // ch_mults[i]
            up.append(
                UpBlock(
                    in_channels,
                    out_channels,
                    time_dim,
                    bool(is_attn[i]),
                    0.0,
                    condition_injection=condition_injection,
                    has_cross_attn=stage_cross,
                    context_dim=context_dim,
                    head_dim=attn_head_dim,
                    use_checkpoint=stage_ckpt,
                )
            )
            in_channels = out_channels
            if i > 0:
                up.append(Upsample(in_channels))
        self.up = nn.ModuleList(up)

        self.norm = nn.GroupNorm(min(8, n_channels), n_channels)
        self.act = nn.SiLU()
        self.final = nn.Conv3d(in_channels, image_channels, kernel_size=3, padding=1)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        c: typing.Optional[torch.Tensor] = None,
        cond_mask: typing.Optional[torch.Tensor] = None,
        drop_mask: typing.Optional[torch.Tensor] = None,
        sr_img: typing.Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size = x.shape[0]

        # Optional super-resolution input concatenation
        if self.sr_channels > 0:
            if sr_img is None:
                sr_concat = x.new_zeros((batch_size, self.sr_channels, *x.shape[2:]))
            else:
                if sr_img.shape[2:] != x.shape[2:]:
                    sr_concat = F.interpolate(sr_img, size=x.shape[2:], mode="trilinear", align_corners=False)
                else:
                    sr_concat = sr_img
            x_in = torch.cat((x, sr_concat), dim=1)
        else:
            x_in = x

        t_emb = self.time_emb(t)
        x = self.image_proj(x_in)

        context_tokens = []
        if self.condition_emb is not None:
            c_emb = self.condition_emb(
                c, batch_size=batch_size, cond_mask=cond_mask, drop_mask=drop_mask
            )
            if self.condition_injection == "adagn":
                t_emb = t_emb + c_emb
                c_pass = None
            elif self.condition_injection == "add":
                t_emb = t_emb + self.time_concat(c_emb)
                c_pass = None
            else:
                c_pass = c_emb

            if self.cross_attn_enabled and self.condition_emb.token_proj is not None:
                context_tokens.append(
                    self.condition_emb.forward_tokens(
                        c, batch_size=batch_size, cond_mask=cond_mask, drop_mask=drop_mask
                    )
                )
        else:
            c_pass = None

        if self.sr_encoder is not None and sr_img is not None:
            context_tokens.append(self.sr_encoder(sr_img))

        context = torch.cat(context_tokens, dim=1) if context_tokens else None

        h = [x]
        for m in self.down:
            x = m(x, t_emb, c_pass, context)
            h.append(x)

        x = self.middle(x, t_emb, c_pass, context)

        for m in self.up:
            if isinstance(m, Upsample):
                x = m(x, t_emb, c_pass, context)
            else:
                s = h.pop()
                x = torch.cat((x, s), dim=1)
                x = m(x, t_emb, c_pass, context)

        return self.final(self.act(self.norm(x)))
