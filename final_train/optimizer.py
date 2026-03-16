import math
from typing import Callable, Iterable, Optional

import torch


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    logit_max = logits.max(dim=-1, keepdim=True).values
    stabilized = logits - logit_max
    log_probs = stabilized - stabilized.exp().sum(dim=-1, keepdim=True).log()
    target_log_probs = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return -target_log_probs.mean()


class AdamW(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        lr: float = 1e-3,
        weight_decay: float = 0.01,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ) -> None:
        defaults = dict(lr=lr, weight_decay=weight_decay, betas=betas, eps=eps)
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable[[], float]] = None) -> Optional[float]:
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.data
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                state["step"] += 1
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                bias_correction1 = 1 - beta1 ** state["step"]
                bias_correction2 = 1 - beta2 ** state["step"]
                step_size = lr * math.sqrt(bias_correction2) / bias_correction1
                denom = exp_avg_sq.sqrt().add_(eps)
                p.data.addcdiv_(exp_avg, denom, value=-step_size)
                if weight_decay != 0:
                    p.data.add_(p.data, alpha=-lr * weight_decay)
        return loss


def get_lr_cosine_schedule(
    step: int,
    lr_max: float,
    lr_min: float,
    warmup_steps: int,
    total_steps: int,
) -> float:
    if total_steps <= 0:
        return lr_min
    warmup_steps = max(0, warmup_steps)
    if step < warmup_steps and warmup_steps > 0:
        return lr_min + (lr_max - lr_min) * step / warmup_steps
    if step >= total_steps:
        return lr_min
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return lr_min + (lr_max - lr_min) * cosine


def gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_norm: float) -> None:
    max_norm = max(max_norm, 1e-6)
    total_norm = 0.0
    grads = []
    for p in parameters:
        if p.grad is None:
            continue
        grad = p.grad.data
        grads.append(p)
        total_norm += grad.norm(2).item() ** 2
    total_norm = math.sqrt(total_norm)
    if total_norm <= max_norm or total_norm == 0:
        return
    clip_coef = max_norm / (total_norm + 1e-6)
    for p in grads:
        p.grad.data.mul_(clip_coef)
