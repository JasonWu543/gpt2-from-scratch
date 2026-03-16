import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .linear import Linear

def SiLU(x: Tensor):
    in_type = x.dtype
    x = x.to(torch.float32)
    return (x * torch.sigmoid(x)).to(in_type)

class SwiGLU(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.d_model = d_model
        self.d_ff = d_ff
        self.w1 = Linear(d_model, d_ff, bias=False, **factory_kwargs)
        self.w2 = Linear(d_ff, d_model, bias=False, **factory_kwargs)
        self.w3 = Linear(d_model, d_ff, bias=False, **factory_kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        up = self.w1(x)
        gate = self.w3(x)
        activated = F.silu(up)
        return self.w2(activated * gate)