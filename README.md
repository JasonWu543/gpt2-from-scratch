# GPT-2 Style Transformer Language Model — From Scratch

A **from-scratch** implementation of a GPT-2–style Transformer Language Model in PyTorch, trained on the [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) dataset.  
Every component — from the tokenizer to the optimizer — is implemented without relying on HuggingFace Transformers.

> Built as part of the NLPDL-2025Fall coursework (HW1).

---

## ✨ Features

- **Transformer LM** built entirely from scratch
  - Multi-Head Self-Attention with **Rotary Positional Embedding (RoPE)**
  - **SwiGLU** feed-forward blocks
  - **RMSNorm** pre-normalization (Pre-LN architecture)
  - Causal (decoder-only) attention mask
- **Custom AdamW optimizer** with bias-correction and decoupled weight decay
- **Cosine LR schedule** with linear warmup
- **Gradient clipping** (global L2 norm)
- **BPE Tokenizer** — GPT-2 byte-level BPE, implemented from scratch
- Text **generation** with temperature sampling and top-p (nucleus) sampling
- **LSTM** language model baseline
- **WandB** integration for experiment tracking
- Checkpoint save / resume support

---

## 📁 Repository Structure

```
hw1_bpe_and_lm/
│
├── basics/                         # Modular building-block implementations
│   ├── attention.py                #   Scaled dot-product & multi-head attention
│   ├── bpe.py                      #   BPE tokenizer training algorithm
│   ├── tokenizer.py                #   BPE tokenizer (encode / decode)
│   ├── rope.py                     #   Rotary Positional Embedding
│   ├── rmsnorm.py                  #   RMSNorm layer
│   ├── swiglu.py                   #   SwiGLU feed-forward block
│   ├── embedding.py                #   Token embedding layer
│   ├── linear.py                   #   Linear layer (Xavier init)
│   ├── transformerblock.py         #   Single Transformer block
│   ├── transformerlm.py            #   Full Transformer LM
│   ├── adamw_optimizer.py          #   AdamW optimizer
│   ├── sgd_optimizer.py            #   SGD optimizer
│   ├── cross_entropy.py            #   Numerically stable cross entropy
│   ├── gradient_clipping.py        #   Global L2 gradient clipping
│   ├── lr_cosine_schedule.py       #   Cosine LR schedule with warmup
│   ├── lstm.py / lstmcell.py       #   LSTM cell & stacked LSTM
│   ├── lstmlm.py                   #   LSTM language model
│   ├── encode_tinystories.py       #   Encode raw text → uint16 binary
│   └── train_tinystories_bpe.py    #   Train BPE vocab on TinyStories
│
├── final_train/                    # Integrated training pipeline
│   ├── module.py                   #   All model components in one file
│   │                               #   (Linear, RMSNorm, RoPE, MHA, SwiGLU,
│   │                               #    TransformerBlock, TransformerLM, LSTMLM)
│   ├── optimizer.py                #   AdamW + cross_entropy + LR schedule + grad clip
│   ├── tokenizer.py                #   BPE tokenizer
│   ├── train_transformer.py        #   Main Transformer training script
│   ├── train_lstm.py               #   LSTM baseline training script
│   └── generate.py                 #   Text generation from checkpoint
│
└── pyproject.toml                  # Project dependencies
```

---

## 🏗️ Architecture Overview

```
Input token IDs  [B, T]
        │
  Token Embedding  →  [B, T, d_model]
        │
  ┌─────────────────────────────────────┐
  │   TransformerBlock × num_layers     │
  │   ┌─────────────────────────────┐   │
  │   │ Pre-RMSNorm                 │   │
  │   │ MultiHeadSelfAttention      │ ← RoPE applied to Q and K
  │   │   + Residual connection     │   │
  │   │ Pre-RMSNorm                 │   │
  │   │ SwiGLU FFN                  │   │
  │   │   + Residual connection     │   │
  │   └─────────────────────────────┘   │
  └─────────────────────────────────────┘
        │
  Final RMSNorm
        │
  Linear head  →  [B, T, vocab_size]  (logits)
```

**Default hyperparameters** (~50M parameter model):

| Hyperparameter | Value |
|---|---|
| `d_model` | 512 |
| `num_layers` | 8 |
| `num_heads` | 8 |
| `d_ff` | 2048 |
| `context_length` | 256 |
| `vocab_size` | 10 000 |
| `rope_theta` | 10 000 |

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install torch numpy regex wandb
```

### 2. Train BPE tokenizer

```bash
python basics/train_tinystories_bpe.py \
    --input  data/TinyStoriesV2-GPT4-train.txt \
    --output data/tinystories_bpe/ \
    --vocab-size 10000
```

### 3. Encode the dataset

```bash
python basics/encode_tinystories.py \
    --vocab  data/tinystories_bpe/vocab.json \
    --merges data/tinystories_bpe/merges.txt \
    --output data/
```

### 4. Train the Transformer

```bash
python final_train/train_transformer.py \
    --train-path data/tinystories_train.uint16.bin \
    --val-path   data/tinystories_valid.uint16.bin \
    --d-model 512 --num-layers 8 --num-heads 8 --d-ff 2048 \
    --context-length 256 --vocab-size 10000 \
    --batch-size 64 --max-iters 20000 \
    --learning-rate 3e-4 --min-learning-rate 3e-5 \
    --warmup-iters 200 --weight-decay 0.01 \
    --max-grad-norm 1.0 \
    --checkpoint-path checkpoints/transformerlm.pt
```

Resume from a checkpoint:

```bash
python final_train/train_transformer.py ... --resume
```

### 5. Generate text

```bash
python final_train/generate.py \
    --checkpoint checkpoints/transformerlm.pt \
    --tokenizer-vocab data/tinystories_bpe/vocab.json \
    --tokenizer-merges data/tinystories_bpe/merges.txt \
    --prompt "Once upon a time" \
    --max-new-tokens 200 \
    --temperature 0.8 \
    --top-p 0.95
```

---

## 🔧 Key Implementation Details

### Cross Entropy (log-sum-exp trick for numerical stability)
```python
stabilized = logits - logits.max(dim=-1, keepdim=True).values
log_probs = stabilized - stabilized.exp().sum(dim=-1, keepdim=True).log()
loss = -log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1).mean()
```

### AdamW Optimizer (decoupled weight decay)
```python
# Adam adaptive update
p.data.addcdiv_(exp_avg, denom, value=-step_size)
# Weight decay applied directly to weights, NOT folded into gradient
p.data.add_(p.data, alpha=-lr * weight_decay)
```

### Cosine LR Schedule with Warmup
```
lr_max ──╮
         ╰────╮
               ╰──── lr_min ──────
  warmup  │     cosine decay      │
```

### RoPE (Rotary Position Embedding)
Position injected by rotating Q and K — no learned position embeddings needed:
```python
q_rotated = q * cos + rotate_half(q) * sin
k_rotated = k * cos + rotate_half(k) * sin
```

### Top-p (Nucleus) Sampling
```python
sorted_probs, sorted_indices = torch.sort(probs, descending=True)
cumulative = torch.cumsum(sorted_probs, dim=-1)
# Zero out tokens beyond the probability nucleus, then renormalize and sample
```

---

## 📊 One Training Iteration

```
get_batch()              # random sample [B, T] inputs and targets from .bin file
  ↓
model(inputs)            # forward pass → logits [B, T, vocab_size]
  ↓
cross_entropy()          # NLL loss (log-sum-exp numerically stable)
  ↓
optimizer.zero_grad()    # clear stale gradients
  ↓
loss.backward()          # backprop through entire Transformer
  ↓
gradient_clipping()      # scale gradients if global L2 norm > max_grad_norm
  ↓
get_lr_cosine_schedule() # compute lr for this step (warmup → cosine → floor)
  ↓
optimizer.step()         # AdamW: adaptive update + weight decay
```

---

## 📌 Notes

- **Data files** (`.bin`) and **checkpoints** (`.pt`) are excluded via `.gitignore` — you need to generate them locally.
- Device resolution: auto-detects **CUDA** → **Apple Silicon MPS** → **CPU**.
- The `basics/` folder contains self-contained, unit-testable implementations of every component.  
  `final_train/` fuses them into a single `module.py` for a clean, dependency-free training pipeline.

---

## 📄 License

MIT
