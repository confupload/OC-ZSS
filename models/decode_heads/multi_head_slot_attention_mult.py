from __future__ import annotations

import torch
from torch import einsum, nn
from torch.nn import init
from torch.nn import Module
import torch.nn.functional as F

from einops import rearrange, repeat, pack, unpack
from einops.layers.torch import Rearrange


import torch
import torch.nn as nn
import torch.nn.functional as F

class DepthwiseSeparableConv(nn.Module):
    """Depthwise separable convolution: depthwise conv + pointwise conv."""
    def __init__(self, in_channels, out_channels, kernel_size, padding, dilation):
        super(DepthwiseSeparableConv, self).__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=kernel_size, 
                                   padding=padding, dilation=dilation, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))

class ASPP(nn.Module):
    def __init__(self, dim, dim_out, dilation_rates=(1, 6, 12, 18)):
        super(ASPP, self).__init__()

        # Depthwise Separable ASPP Blocks
        self.aspp_blocks = nn.ModuleList([
            DepthwiseSeparableConv(dim, dim_out, kernel_size=3, padding=d, dilation=d) 
            for d in dilation_rates
        ])

        # Global pooling with depthwise separable conv
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            DepthwiseSeparableConv(dim, dim_out, kernel_size=1, padding=0, dilation=1)
        )

        # Final 1x1 Conv to fuse outputs (pointwise only, no depthwise)
        self.final_conv = nn.Conv2d(len(dilation_rates) * dim_out + dim_out, dim_out, kernel_size=1, bias=False)

    def forward(self, x):
        b, n, d = x.shape
        h = w = int(n ** 0.5)  # No assertion needed
        x = x.transpose(-1, -2).reshape(b, d, h, w)

        aspp_features = [conv(x) for conv in self.aspp_blocks]  # Dilated depthwise convolutions
        global_feature = self.global_pool(x)  # Global context
        global_feature = F.interpolate(global_feature, size=x.shape[2:], mode="bilinear", align_corners=False)

        # Concatenate all features
        out = torch.cat(aspp_features + [global_feature], dim=1)
        out = self.final_conv(out)  # Final fusion
        out = out.reshape(b, -1, h * w).transpose(-1, -2)
        return out

class MultiHeadSlotAttention(Module):
    def __init__(
        self,
        num_slots,
        dim,
        heads = 4,
        dim_head = 64,
        iters = 4,
        eps = 1e-8,
        hidden_dim = 128
    ):
        super().__init__()
        self.dim = dim
        self.num_slots = num_slots
        self.iters = iters
        self.eps = eps
        self.scale = dim ** -0.5

        self.slots_mu = nn.Parameter(torch.randn(1, 1, dim))

        self.slots_logsigma = nn.Parameter(torch.zeros(1, 1, dim))
        init.xavier_uniform_(self.slots_logsigma)

        self.norm_input  = nn.LayerNorm(dim)
        self.norm_slots  = nn.LayerNorm(dim)

        dim_inner = dim_head * heads

        self.split_heads = Rearrange('b n (h d) -> b h n d', h = heads)

        self.to_q = nn.Linear(dim, dim_inner)
        self.to_k = ASPP(dim, dim_inner)
        self.to_v = ASPP(dim, dim_inner)
        
        self.to_q_patch = ASPP(dim, dim_inner)
        self.to_k_patch = nn.Linear(dim, dim_inner)
        self.to_v_patch = nn.Linear(dim, dim_inner)

        self.merge_heads = Rearrange('b h n d -> b n (h d)')
        self.combine_heads = nn.Linear(dim_inner, dim)
        self.combine_heads_patch = nn.Linear(dim_inner, dim)

        self.gru = nn.GRUCell(dim, dim)
        self.gru_patches = nn.GRUCell(dim, dim)

        hidden_dim = max(dim, hidden_dim)

        self.norm_pre_ff = nn.LayerNorm(dim)

        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, dim)
        )
        
        self.norm_pre_ff_patch = nn.LayerNorm(dim)
        
        self.mlp_patch = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, dim)
        )

    def forward(
        self,
        inputs,
        slots,
        num_slots: int | None = None
    ):
        b, n, d, device, dtype = *inputs.shape, inputs.device, inputs.dtype
        n_s = num_slots if num_slots is not None else self.num_slots
        
        mu = repeat(self.slots_mu, '1 1 d -> b s d', b = b, s = n_s)
        sigma = repeat(self.slots_logsigma.exp(), '1 1 d -> b s d', b = b, s = n_s)

        #slots = mu + sigma * torch.randn(mu.shape, device = device, dtype = dtype)

        for _ in range(self.iters):
            inputs_prev = inputs
            inputs = self.norm_input(inputs)        

            k, v, q_patch = self.to_k(inputs), self.to_v(inputs), self.to_q_patch(inputs)
            k, v, q_patch = map(self.split_heads, (k, v, q_patch))

            slots_prev = slots

            slots = self.norm_slots(slots)

            q = self.to_q(slots)
            q = self.split_heads(q)

            dots = einsum('... i d, ... j d -> ... i j', q, k) * self.scale

            attn = dots.softmax(dim = -2)
            attn = F.normalize(attn + self.eps, p = 1, dim = -1)

            updates = einsum('... j d, ... i j -> ... i d', v, attn)
            updates = self.merge_heads(updates)
            updates = self.combine_heads(updates)

            updates, packed_shape = pack([updates], '* d')
            slots_prev, _ = pack([slots_prev], '* d')

            slots = self.gru(updates, slots_prev)

            slots, = unpack(slots, packed_shape, '* d')
            slots = slots + self.mlp(self.norm_pre_ff(slots))
            
            k_patch, v_patch = self.to_k_patch(slots), self.to_v_patch(slots)
            k_patch, v_patch = map(self.split_heads, (k_patch, v_patch))
            
            dots_patch = einsum('... i d, ... j d -> ... i j', q_patch, k_patch) * self.scale

            attn_patch = dots_patch.softmax(dim = -2)
            attn_patch = F.normalize(attn_patch + self.eps, p = 1, dim = -1)

            updates_patches = einsum('... j d, ... i j -> ... i d', v_patch, attn_patch)
            updates_patches = self.merge_heads(updates_patches)
            updates_patches = self.combine_heads(updates_patches)

            updates_patches, patches_packed_shape = pack([updates_patches], '* d')
            inputs_prev, _ = pack([inputs_prev], '* d')
            inputs = self.gru_patches(updates_patches, inputs_prev)

            inputs, = unpack(inputs, patches_packed_shape, '* d')
            
            inputs = inputs + self.mlp_patch(self.norm_pre_ff_patch(inputs))
        

        return slots, inputs
