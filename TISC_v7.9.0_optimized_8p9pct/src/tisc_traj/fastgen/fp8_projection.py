"""Experimental FP8 tensor-core projections with FP32 accumulation and output."""
from __future__ import annotations


def quantize(x):
    """Scale each matrix to the finite E4M3 range and return its dequantization scale."""
    import torch

    x = x.float()
    limit = torch.finfo(torch.float8_e4m3fn).max
    scale = x.abs().amax().clamp_min(1e-12) / limit
    return (x / scale).clamp(-limit, limit).to(torch.float8_e4m3fn), scale


def prepare_weights(weights):
    """Pack transposed weights once at engine initialization for cuBLASLt."""
    import torch

    for block in weights:
        for key in ("qkv", "o", "gu", "down"):
            weight = block[key]
            if not weight.is_cuda or torch.cuda.get_device_capability(weight.device) < (8, 9):
                raise ValueError("the FP8 projection backend requires an FP8-capable CUDA device")
            if any(dim % 16 for dim in weight.shape):
                raise ValueError(f"FP8 projection {key} requires dimensions divisible by 16, got {weight.shape}")
            packed, scale = quantize(weight)
            block[f"{key}_fp8"] = packed.contiguous().t()
            block[f"{key}_scale"] = scale


def scaled_mm(a, weight, weight_scale):
    import torch

    a8, a_scale = quantize(a)
    return torch._scaled_mm(a8.contiguous(), weight, a_scale, weight_scale,
                            out_dtype=torch.float32, use_fast_accum=False)
