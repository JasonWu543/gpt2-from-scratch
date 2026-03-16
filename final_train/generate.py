import argparse
import importlib.util
import sys
from pathlib import Path
from typing import Union

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from module import LSTMLM, TransformerLM


def load_tokenizer_class(module_path: Union[str, Path]):
    mod_path = Path(module_path).resolve()
    spec = importlib.util.spec_from_file_location("tokenizer_module", mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module at {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[arg-type]
    if not hasattr(module, "Tokenizer"):
        raise AttributeError("Module does not define Tokenizer class")
    return module.Tokenizer


Tokenizer = load_tokenizer_class(PROJECT_ROOT / "final_train" / "tokenizer.py")  # type: ignore


def resolve_device(device_arg: str) -> torch.device:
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
        raise ValueError(f"{dtype_str} is not a torch dtype")
    return dtype


def load_model(
    checkpoint_path: str, device: torch.device, use_lstm: bool
) -> tuple[torch.nn.Module, dict]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_config = checkpoint.get("model_config")
    if model_config is None:
        raise ValueError("Checkpoint missing model_config.")
    dtype = parse_dtype(model_config.get("dtype", "float32"))
    if use_lstm:
        model = LSTMLM(
            vocab_size=model_config["vocab_size"],
            d_model=model_config["d_model"],
            num_layers=model_config["num_layers"],
            device=device,
            dtype=dtype,
        )
    else:
        model = TransformerLM(
            vocab_size=model_config["vocab_size"],
            context_length=model_config["context_length"],
            d_model=model_config["d_model"],
            num_layers=model_config["num_layers"],
            num_heads=model_config["num_heads"],
            d_ff=model_config["d_ff"],
            rope_theta=model_config["rope_theta"],
            device=device,
            dtype=dtype,
        )
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, model_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text with a trained LM.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--prompt", type=str, default="Once upon a time")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--tokenizer-vocab", type=str, default="../data/tinystories_bpe/vocab.json")
    parser.add_argument("--tokenizer-merges", type=str, default="../data/tinystories_bpe/merges.txt")
    parser.add_argument("--use-lstm", action="store_true")
    parser.add_argument("--special-tokens", type=str, default="")
    args = parser.parse_args()

    device = resolve_device(args.device)
    special_tokens = [tok for tok in args.special_tokens.split(",") if tok]
    tokenizer = Tokenizer.from_files(
        args.tokenizer_vocab,
        args.tokenizer_merges,
        special_tokens=special_tokens or None,
    )

    model, _ = load_model(args.checkpoint, device, args.use_lstm)
    input_ids = tokenizer.encode(args.prompt)
    if not input_ids:
        raise ValueError("Prompt produced an empty token list. Provide non-empty text.")
    input_tensor = torch.tensor(input_ids, dtype=torch.long, device=device)
    generated = model.generate(
        input_tensor,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )
    output_text = tokenizer.decode(generated[0].tolist())
    print(output_text)


if __name__ == "__main__":
    main()
