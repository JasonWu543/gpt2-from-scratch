import torch

def softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    if x.ndim == 0:
        return torch.ones_like(x)
    shifted = x - torch.amax(x, dim=dim, keepdim=True)
    exp_vals = torch.exp(shifted)
    return exp_vals / exp_vals.sum(dim=dim, keepdim=True)