import torch
def rms_norm(x, weight, eps):
    """Normalize each token across its features using Qwen's learned scales."""
    values = x.float()
    mean_square = values.square().mean(dim=-1, keepdim=True)
    inverse_rms = torch.rsqrt(mean_square + eps)
    normalized = values * inverse_rms
    return normalized.to(x.dtype) * weight
