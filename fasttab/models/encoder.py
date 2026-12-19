"""Fully-convolutional visual encoder (paper §3.1).

Six convolutional blocks followed by four residual depthwise-separable blocks, with an
anisotropic stride schedule: the output is ``d_model x H/16 x W/8`` (four downsamplings in
height, three in width) so that thin columns keep enough horizontal resolution. A 2D
sinusoidal positional encoding is added to the output.
"""

from __future__ import annotations

import math

import torch
from torch import nn

ENCODER_STRIDES = ((1, 1), (2, 2), (2, 2), (2, 2), (2, 1), (1, 1))
HEIGHT_STRIDE = 16
WIDTH_STRIDE = 8


class MixDropout(nn.Module):
    """Randomly applies element-wise or channel-wise dropout."""

    def __init__(self, p: float = 0.4):
        super().__init__()
        self.dropout = nn.Dropout(p)
        self.dropout2d = nn.Dropout2d(p / 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if torch.rand(()) < 0.5:
            return self.dropout(x)
        return self.dropout2d(x)


class DepthSepConv2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride=(1, 1)):
        super().__init__()
        self.depth_conv = nn.Conv2d(
            in_ch, in_ch, kernel_size, stride=stride, padding=kernel_size // 2, groups=in_ch
        )
        self.point_conv = nn.Conv2d(in_ch, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.point_conv(self.depth_conv(x))


class MaskedInstanceNorm2d(nn.InstanceNorm2d):
    """Instance norm whose statistics ignore the zero padding of batched images.

    Identical to ``nn.InstanceNorm2d`` (no affine, biased variance) when nothing is padded.
    """

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if mask is None:
            return super().forward(x)
        # x is already zero on padded pixels (blocks re-mask after every convolution), so
        # plain sums are masked sums; E[x^2] - E[x]^2 avoids full-size temporaries.
        count = mask.sum((2, 3), keepdim=True).clamp_min(1.0)
        mean = x.sum((2, 3), keepdim=True) / count
        var = (x.square().sum((2, 3), keepdim=True) / count - mean.square()).clamp_min(0.0)
        return ((x - mean) * torch.rsqrt(var + self.eps)).mul_(mask)


class _Block(nn.Module):
    """conv -> act -> conv -> act -> InstanceNorm -> strided conv (-> act), with MixDropout
    inserted at a random position during training.

    ``mask`` (``[B, 1, H, W]``, 1 on real pixels) keeps padded areas at exactly zero after
    every convolution, so a padded image is processed exactly like the same image alone.
    """

    def __init__(self, conv1: nn.Module, conv2: nn.Module, conv3: nn.Module, out_ch: int,
                 dropout: float, last_activation: bool, stride=(1, 1)):
        super().__init__()
        self.activation = nn.SiLU()
        self.conv1, self.conv2, self.conv3 = conv1, conv2, conv3
        self.norm_layer = MaskedInstanceNorm2d(out_ch, eps=0.001, momentum=0.99, track_running_stats=False)
        self.dropout = MixDropout(dropout)
        self.last_activation = last_activation
        self.stride = tuple(stride)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None,
                out_mask: torch.Tensor | None = None) -> torch.Tensor:
        def m(t, mk):
            return t if mk is None else t * mk

        position = int(torch.randint(1, 4, ())) if self.training else 0
        x = m(self.activation(self.conv1(x)), mask)
        if position == 1:
            x = self.dropout(x)
        x = m(self.activation(self.conv2(x)), mask)
        if position == 2:
            x = self.dropout(x)
        x = self.conv3(self.norm_layer(x, mask))
        if self.last_activation:
            x = self.activation(x)
        if position == 3:
            x = self.dropout(x)
        return m(x, out_mask)


class ConvBlock(_Block):
    def __init__(self, in_ch: int, out_ch: int, stride=(1, 1), dropout: float = 0.4):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, stride=stride),
            out_ch, dropout, last_activation=True, stride=stride,
        )


class DSCBlock(_Block):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.4):
        super().__init__(
            DepthSepConv2d(in_ch, out_ch),
            DepthSepConv2d(out_ch, out_ch),
            DepthSepConv2d(out_ch, out_ch),
            out_ch, dropout, last_activation=False,
        )


def sinusoidal_encoding_2d(dim: int, height: int, width: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """2D sine/cosine positional encoding ``[1, dim, H, W]``: the first half of the channels
    encodes the row, the second half the column (DAN-style)."""
    div = torch.exp(-torch.arange(0.0, dim // 2, 2, device=device) / dim * math.log(10000.0)).unsqueeze(1)
    h_pos = torch.arange(0.0, height, device=device)
    w_pos = torch.arange(0.0, width, device=device)
    pe = torch.zeros(1, dim, height, width, device=device)
    pe[:, 0 : dim // 2 : 2] = torch.sin(h_pos * div)[None, :, :, None].expand(-1, -1, -1, width)
    pe[:, 1 : dim // 2 : 2] = torch.cos(h_pos * div)[None, :, :, None].expand(-1, -1, -1, width)
    pe[:, dim // 2 :: 2] = torch.sin(w_pos * div)[None, :, None, :].expand(-1, -1, height, -1)
    pe[:, dim // 2 + 1 :: 2] = torch.cos(w_pos * div)[None, :, None, :].expand(-1, -1, height, -1)
    return pe.to(dtype)


class FCNEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        channels: tuple[int, ...] = (32, 64, 128, 256, 512, 512),
        dsc_channels: tuple[int, ...] = (512, 512, 512, 1024),
        dropout: float = 0.5,
        fp32_tail: bool = True,
    ):
        super().__init__()
        if len(channels) != len(ENCODER_STRIDES):
            raise ValueError(f"encoder_channels must have {len(ENCODER_STRIDES)} entries")
        ins = (in_channels, *channels[:-1])
        self.init_blocks = nn.ModuleList(
            ConvBlock(i, o, s, dropout) for i, o, s in zip(ins, channels, ENCODER_STRIDES, strict=True)
        )
        ins = (channels[-1], *dsc_channels[:-1])
        self.blocks = nn.ModuleList(DSCBlock(i, o, dropout) for i, o in zip(ins, dsc_channels, strict=True))
        self.out_channels = dsc_channels[-1]
        self.fp32_tail = fp32_tail
        self._pe_cache: dict[tuple, torch.Tensor] = {}

    @staticmethod
    def feature_size(height: torch.Tensor | int, width: torch.Tensor | int):
        """Size of the feature map produced for an input of the given size (ceil division)."""
        if torch.is_tensor(height):
            return (height + HEIGHT_STRIDE - 1) // HEIGHT_STRIDE, (width + WIDTH_STRIDE - 1) // WIDTH_STRIDE
        return -(-height // HEIGHT_STRIDE), -(-width // WIDTH_STRIDE)

    def positional_encoding(self, height: int, width: int, device) -> torch.Tensor:
        key = (height, width, str(device))
        if key not in self._pe_cache:
            if len(self._pe_cache) > 64:
                self._pe_cache.clear()
            self._pe_cache[key] = sinusoidal_encoding_2d(self.out_channels, height, width, device)
        return self._pe_cache[key]

    @staticmethod
    def _masks(image_sizes: torch.Tensor | None, shapes: list[tuple[int, int]], device):
        """Validity mask at the input of every block (and at the output)."""
        if image_sizes is None:
            return [None] * len(shapes)
        h, w = image_sizes[:, 0], image_sizes[:, 1]
        masks = []
        for (H, W), stride in zip(shapes, (*ENCODER_STRIDES, (1, 1)), strict=True):
            if bool((h >= H).all() and (w >= W).all()):
                masks.append(None)  # nothing padded at this resolution
            else:
                rows = torch.arange(H, device=device)[None, :] < h[:, None]
                cols = torch.arange(W, device=device)[None, :] < w[:, None]
                masks.append((rows[:, None, :, None] & cols[:, None, None, :]).float())
            h = torch.div(h + stride[0] - 1, stride[0], rounding_mode="floor")
            w = torch.div(w + stride[1] - 1, stride[1], rounding_mode="floor")
        return masks

    def _tail(self, x: torch.Tensor, masks: list) -> torch.Tensor:
        x = self.init_blocks[-1](x, masks[-2], masks[-1])
        for block in self.blocks:
            y = block(x, masks[-1], masks[-1])
            x = x + y if x.shape == y.shape else y
        return x + self.positional_encoding(x.shape[2], x.shape[3], x.device)

    def forward(self, images: torch.Tensor, image_sizes: torch.Tensor | None = None) -> torch.Tensor:
        """images ``[B, C, H, W]``; image_sizes ``[B, 2]`` valid ``(h, w)`` of zero-padded images."""
        H, W = images.shape[2:]
        shapes = [(H, W)]
        for sh, sw in ENCODER_STRIDES:
            H, W = -(-H // sh), -(-W // sw)
            shapes.append((H, W))
        masks = self._masks(image_sizes, shapes, images.device)
        x = images
        for i, block in enumerate(self.init_blocks[:-1]):
            x = block(x, masks[i], masks[i + 1])
        if self.fp32_tail and torch.is_autocast_enabled() and x.is_cuda:
            with torch.autocast(device_type="cuda", enabled=False):
                return self._tail(x.float(), masks)
        return self._tail(x, masks)
