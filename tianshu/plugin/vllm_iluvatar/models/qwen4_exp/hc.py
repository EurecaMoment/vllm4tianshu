# SPDX-License-Identifier: Apache-2.0
"""BF16 Qwen HyperConnection operations using the CoreX PyTorch runtime."""
import torch

from . import hc_corex43 as fused


def grouped_gemma_rmsnorm(x, weight, eps, num_groups):
    if fused.eligible(x) and weight.is_contiguous():
        return fused.normalize(x, weight, eps, num_groups)
    grouped = x.float().unflatten(-1, (num_groups, x.shape[-1] // num_groups))
    scale = torch.rsqrt(grouped.square().mean(-1, keepdim=True) + eps)
    return ((grouped * scale).flatten(-2) * (1.0 + weight.float())).to(x.dtype)


def hc_silu(x, hc_count):
    if fused.eligible(x):
        return fused.silu(x, hc_count)
    return torch.nn.functional.silu(x.float() / hc_count).to(x.dtype)


def hc_gate_mix(x, gate, hc_count):
    if fused.eligible(x) and gate.is_contiguous():
        return fused.mix(x, gate, hc_count)
    shape = (hc_count, x.shape[-1] // hc_count)
    values = x.float().unflatten(-1, shape)
    weights = gate.float().unflatten(-1, shape).sigmoid()
    return (values * weights).mean(-2).to(x.dtype)


def hc_combine(residual, block_output, injection_logits, hc_count):
    if fused.eligible(residual) and block_output.is_contiguous() and injection_logits.stride(-1) == 1:
        return fused.combine(residual, block_output, injection_logits, hc_count)[0]
    residual_groups = residual.float().unflatten(-1, (hc_count, residual.shape[-1] // hc_count))
    weights = 2.0 * (injection_logits.float() / hc_count).sigmoid()
    combined = residual_groups + block_output.float().unsqueeze(-2) * weights.unsqueeze(-1)
    return combined.flatten(-2).to(residual.dtype)


def hc_combine_norm(residual, block_output, injection_logits, norm_weight, eps, hc_count):
    if (
        fused.eligible(residual) and block_output.is_contiguous()
        and injection_logits.stride(-1) == 1 and norm_weight.is_contiguous()
    ):
        return fused.combine(residual, block_output, injection_logits, hc_count, norm_weight, eps)
    combined = hc_combine(residual, block_output, injection_logits, hc_count)
    return combined, grouped_gemma_rmsnorm(combined, norm_weight, eps, hc_count)
