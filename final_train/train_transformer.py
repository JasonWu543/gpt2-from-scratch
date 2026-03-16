import argparse
import math
import os
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch

from module import TransformerLM
from optimizer import AdamW, cross_entropy, get_lr_cosine_schedule, gradient_clipping

try:
    import wandb
except ImportError:  # pragma: no cover - wandb is optional during grading
    wandb = None


def resolve_device(device_arg: str) -> torch.device:
    """
    Provide a unified device flag for both local Apple Silicon (mps) runs and CUDA clusters.
    Use --device=mps for Apple M-series, --device=cuda for GPU clusters, or keep 'auto'.
    """
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():  # type: ignore[attr-defined]
        return torch.device("mps")
    return torch.device("cpu")


def parse_dtype(dtype_str: str) -> torch.dtype:
    if not hasattr(torch, dtype_str):
        raise ValueError(f"Unsupported dtype: {dtype_str}")
    dtype = getattr(torch, dtype_str)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"Argument {dtype_str} is not a torch.dtype")
    return dtype


def load_uint16_memmap(path: str | os.PathLike[str]) -> np.memmap:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Data file not found: {path}")
    return np.memmap(path, dtype=np.uint16, mode="r")


def get_batch(
    data: np.memmap,
    batch_size: int,
    context_length: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    max_start = data.shape[0] - context_length - 1
    if max_start <= 0:
        raise ValueError("Dataset is too small for the chosen context length.")
    starts = np.random.randint(0, max_start, size=batch_size)
    buffer = np.empty((batch_size, context_length + 1), dtype=np.int64)
    for idx, start in enumerate(starts):
        buffer[idx] = data[start : start + context_length + 1]
    inputs = torch.from_numpy(buffer[:, :-1].copy()).to(device=device, dtype=torch.long)
    targets = torch.from_numpy(buffer[:, 1:].copy()).to(device=device, dtype=torch.long)
    return inputs, targets


def evaluate(
    model: TransformerLM,
    data: np.memmap,
    batch_size: int,
    context_length: int,
    device: torch.device,
    eval_iters: int,
) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for _ in range(eval_iters):
            inputs, targets = get_batch(data, batch_size, context_length, device)
            logits = model(inputs)
            loss = cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def save_checkpoint(
    path: str | os.PathLike[str],
    iteration: int,
    model: TransformerLM,
    optimizer: torch.optim.Optimizer,
    model_config: Dict[str, Any],
) -> None:
    checkpoint = {
        "iteration": iteration,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "model_config": model_config,
    }
    torch.save(checkpoint, path)


def load_checkpoint(
    path: str | os.PathLike[str],
    model: TransformerLM,
    optimizer: torch.optim.Optimizer,
) -> int:
    checkpoint = torch.load(path, map_location=next(model.parameters()).device)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    return int(checkpoint.get("iteration", 0))


def train(args: argparse.Namespace) -> None:
    device = resolve_device(args.device)
    dtype = parse_dtype(args.dtype)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_tokens = load_uint16_memmap(args.train_path)
    val_tokens = load_uint16_memmap(args.val_path)

    model = TransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        rope_theta=args.rope_theta,
        device=device,
        dtype=dtype,
    )

    optimizer = AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        betas=(args.beta1, args.beta2),
        eps=args.eps,
    )

    model_config = dict(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        rope_theta=args.rope_theta,
        device=str(device),
        dtype=args.dtype,
    )

    start_iter = 0
    if args.resume and os.path.exists(args.checkpoint_path):
        start_iter = load_checkpoint(args.checkpoint_path, model, optimizer)
        print(f"Resumed from {args.checkpoint_path} @ iteration {start_iter}")

    run = None
    if args.use_wandb:
        if wandb is None:
            raise ImportError("wandb is not installed; disable --use-wandb to proceed.")
        run = wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name or None,
            config=vars(args),
        )

    for iteration in range(start_iter, args.max_iters):
        inputs, targets = get_batch(
            train_tokens, args.batch_size, args.context_length, device
        )
        logits = model(inputs)
        loss = cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_clipping(model.parameters(), args.max_grad_norm)

        lr = get_lr_cosine_schedule(
            step=iteration,
            lr_max=args.learning_rate,
            lr_min=args.min_learning_rate,
            warmup_steps=args.warmup_iters,
            total_steps=args.max_iters,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.step()
        ppl = torch.exp(loss.detach())

        if iteration % args.log_interval == 0:
            print(
                f"[step {iteration}] train_loss={loss.item():.4f} "
                f"train_ppl={ppl.item():.2f} lr={lr:.2e}"
            )
            if run:
                run.log(
                    {
                        "train_loss": loss.item(),
                        "train_perplexity": ppl.item(),
                        "learning_rate": lr,
                        "iteration": iteration,
                    },
                    step=iteration,
                )

        if iteration % args.eval_interval == 0 and iteration > 0:
            val_loss = evaluate(
                model,
                val_tokens,
                args.batch_size,
                args.context_length,
                device,
                args.eval_iters,
            )
            val_ppl = math.exp(val_loss)
            print(
                f"[step {iteration}] val_loss={val_loss:.4f} val_ppl={val_ppl:.2f}"
            )
            if run:
                run.log(
                    {
                        "val_loss": val_loss,
                        "val_perplexity": val_ppl,
                    },
                    step=iteration,
                )

        if iteration % args.save_interval == 0 and iteration > 0:
            ckpt_path = Path(args.checkpoint_path)
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            save_checkpoint(ckpt_path, iteration, model, optimizer, model_config)
            print(f"Saved checkpoint to {ckpt_path}")

    final_path = Path(args.checkpoint_path)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(final_path, args.max_iters, model, optimizer, model_config)
    print(f"Training finished. Final checkpoint saved to {final_path}")
    if run:
        run.finish()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a Transformer LM on TinyStories.")
    parser.add_argument("--train-path", type=str, default="../data/tinystories_train.uint16.bin")
    parser.add_argument("--val-path", type=str, default="../data/tinystories_valid.uint16.bin")
    parser.add_argument("--vocab-size", type=int, default=10000)
    parser.add_argument("--context-length", type=int, default=256)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--num-layers", type=int, default=8)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--d-ff", type=int, default=2048)
    parser.add_argument("--rope-theta", type=float, default=10000.0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-iters", type=int, default=20000)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--min-learning-rate", type=float, default=3e-5)
    parser.add_argument("--warmup-iters", type=int, default=200)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--eval-iters", type=int, default=50)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--save-interval", type=int, default=1000)
    parser.add_argument(
        "--checkpoint-path",
        type=str,
        default="./checkpoints/transformerlm.pt",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--dtype", type=str, default="float32")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-wandb", action="store_true")
    parser.add_argument("--wandb-project", type=str, default="nlpdl-hw1")
    parser.add_argument("--wandb-run-name", type=str, default="")
    return parser


if __name__ == "__main__":
    parser = build_arg_parser()
    train(parser.parse_args())
