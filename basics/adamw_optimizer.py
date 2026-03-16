from collections.abc import Callable
from typing import Optional
import torch.optim as optim
import torch
from torch import Tensor
import math

class MyAdamW(optim.Optimizer):
    def __init__(
        self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01
    ):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], Tensor]] = None) -> Optional[Tensor]:
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr, betas, eps, weight_decay = (  # α, (β₁, β₂), ϵ, λ
                group["lr"],
                group["betas"],
                group["eps"],
                group["weight_decay"],
            )

            for p in group["params"]:  # Iterate over parameters
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]

                if len(state) == 0:
                    state["exp_avg"] = torch.zeros_like(
                        p, memory_format=torch.preserve_format
                    )
                    state["exp_avg_sq"] = torch.zeros_like(
                        p, memory_format=torch.preserve_format
                    )
                    state["step"] = 0

                state["step"] += 1
                t = state["step"]
                m, v = state["exp_avg"], state["exp_avg_sq"]

                m.mul_(betas[0]).add_(grad, alpha=1 - betas[0])
                v.mul_(betas[1]).addcmul_(grad, grad, value=1 - betas[1])

                adjusted_lr = lr / (1 - betas[0] ** t) * math.sqrt(1 - betas[1] ** t)

                p.data.add_(m / (v.sqrt() + eps), alpha=-adjusted_lr)

                p.data.add_(p.data, alpha=-weight_decay * lr)

        return loss

