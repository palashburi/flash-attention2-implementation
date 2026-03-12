# flash-attention2-implementation
flash-attention2-implementation

### Installation

```bash
# Clone the repository
git clone https://github.com/palashburi/flash-attention2-implementation.git
cd flash-attention2-implementation

# Install dependencies
pip install torch==2.4.0
pip install triton==3.0.0

## What Is This?

This project implements the [FlashAttention-2](https://arxiv.org/abs/2307.08691) algorithm — the core attention mechanism used in modern large language models (GPT-4, LLaMA, etc.) — entirely from scratch using GPU kernel programming.

Standard attention computes:

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}}\right) V$$

This produces the **exact same mathematical result** as naive PyTorch attention, but restructures the computation to be **memory-efficient** by processing the attention matrix in tiles that fit in GPU SRAM, rather than materializing the full N×N attention matrix in HBM (global memory).

---

## Why FlashAttention Matters

### The Memory Wall Problem

Naive attention materializes the full **N×N attention matrix** in GPU global memory (HBM):

```
Naive Attention Pipeline:
  S = Q @ K^T        → shape (B, H, N, N) → written to HBM
  P = softmax(S)     → shape (B, H, N, N) → written to HBM
  O = P @ V          → shape (B, H, N, D) → written to HBM
```

For a sequence length of N=4096 with 16 heads and batch size 8, the attention matrices alone consume **~4 GB** — and they must be read/written from slow HBM at every step. The GPU spends most of its time **waiting for memory transfers** instead of computing.

### How FlashAttention Solves It

FlashAttention keeps everything in fast **SRAM** (~19 TB/s) instead of slow **HBM** (~2 TB/s):

```
┌─────────────────────────────────┐
│     SRAM (~192 KB per SM)       │  ← Q block loaded once, reused 64×
│     ~19 TB/s bandwidth          │  ← K, V blocks streamed through
│     ~5 cycle latency            │  ← All computation happens here
├─────────────────────────────────┤
│     HBM (40-80 GB)              │  ← Only read inputs, write outputs
│     ~2 TB/s bandwidth           │  ← No N×N matrix ever stored
│     ~400 cycle latency          │
└─────────────────────────────────┘
```

### Performance Comparison

| Metric | Naive Attention | FlashAttention-2 |
|---|---|---|
| **Compute (FLOPs)** | O(N² · d) | O(N² · d) — *identical* |
| **HBM Memory** | O(N²) for S, P matrices | **O(N)** — no N² matrix |
| **Memory Reduction** | — | **~16,000×** less memory |
| **Arithmetic Intensity** | ~42 FLOP/byte (memory-bound) | **~128 FLOP/byte** (compute-bound) |

Same math, less waiting → faster execution and support for **4× longer sequences** without OOM.

---

## What's Implemented

### Forward Pass
- **Tiled attention** with SRAM-resident Q-block reuse (64× fewer HBM reads)
- **Online softmax** — computes exact softmax incrementally using running max (`m_i`) and running sum (`l_i`), without ever materializing the full attention row
- **Fused kernel** — QK computation, softmax, and PV multiplication all happen in a single GPU kernel with no intermediate HBM writes
- **Causal masking** via a 2-stage system that skips fully-masked blocks and only applies the mask on the diagonal block
- **Mixed-precision Tensor Core execution** — float16 inputs for matrix multiplies, float32 accumulators for numerical stability

### Backward Pass (3 Fused Kernels)
- **Preprocessing kernel** (`_attn_bwd_preprocess`): Computes D = rowsum(O ⊙ dO) needed by both gradient kernels
- **dK/dV kernel** (`_attn_bwd_dk_dv`): Fixes K/V blocks in SRAM, iterates over all Q blocks to accumulate key and value gradients
- **dQ kernel** (`_attn_bwd_dq`): Fixes Q blocks in SRAM, iterates over all K/V blocks to accumulate query gradients
- **Attention recomputation** — recomputes P from stored logsumexp (`M`) instead of caching the N×N matrix, trading ~33% additional FLOPs for the ~16,000× memory reduction

### Autotuning
- **24 kernel configurations** automatically benchmarked: `BLOCK_SIZE_Q ∈ {64, 128}`, `BLOCK_SIZE_KV ∈ {32, 64}`, `num_stages ∈ {3, 4, 7}`, `num_warps ∈ {2, 4}`
- Cached per `(SEQ_LEN, HEAD_DIM)` — only benchmarks once per problem shape

### PyTorch Integration
- Wrapped in `torch.autograd.Function` (`TritonAttention`) for seamless integration with PyTorch's autograd engine
- Drop-in replacement for standard attention — supports both **causal** and **non-causal** modes
- Validated against PyTorch reference implementation (forward + backward, atol=1e-2)

---

## Architecture Overview

```
PyTorch tensors (Q, K, V in HBM)
         │
         ▼
┌─────────────────────────────────────────────┐
│         _attn_fwd (Triton Kernel)           │
│                                             │
│  For each Q block (stays in SRAM):          │
│  ┌─────────────────────────────────────┐    │
│  │  STAGE 1: Blocks left of diagonal   │    │  ← No masking needed
│  │           (causal only)             │    │
│  ├─────────────────────────────────────┤    │
│  │  STAGE 2: Diagonal block            │    │  ← Causal mask applied
│  │           (causal only)             │    │
│  ├─────────────────────────────────────┤    │
│  │  STAGE 3: All blocks                │    │  ← Non-causal (full range)
│  └─────────────────────────────────────┘    │
│                                             │
│  Inner loop per stage:                      │
│    Load K_block, V_block → SRAM             │
│    QK = Q_block @ K_block^T                 │
│    Online softmax update (m_i, l_i)         │
│    O_block += P_block @ V_block             │
│                                             │
│  Normalize: O = O_block / l_i               │
│  Store O → HBM, Store logsumexp M → HBM    │
└─────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────┐
│       Backward Pass (3 kernels)             │
│                                             │
│  1. _attn_bwd_preprocess                    │
│     D = rowsum(O ⊙ dO)                     │
│                                             │
│  2. _attn_bwd_dk_dv                         │
│     Fix K/V block → iterate Q → dK, dV     │
│                                             │
│  3. _attn_bwd_dq                            │
│     Fix Q block → iterate K/V → dQ         │
│                                             │
│  (P recomputed from logsumexp M, not saved) │
└─────────────────────────────────────────────┘
         │
         ▼
   dQ, dK, dV (gradients for training)
```

### Causal Attention: Stage-Based Block Skipping

```
Attention matrix (query blocks × key blocks):

     K block 0  K block 1  K block 2  K block 3
    ┌──────────┬──────────┬──────────┬──────────┐
Q 0 │ STAGE 2  │  skip    │  skip    │  skip    │
    ├──────────┼──────────┼──────────┼──────────┤
Q 1 │ STAGE 1  │ STAGE 2  │  skip    │  skip    │
    ├──────────┼──────────┼──────────┼──────────┤
Q 2 │ STAGE 1  │ STAGE 1  │ STAGE 2  │  skip    │
    ├──────────┼──────────┼──────────┼──────────┤
Q 3 │ STAGE 1  │ STAGE 1  │ STAGE 1  │ STAGE 2  │
    └──────────┴──────────┴──────────┴──────────┘

STAGE 1: Full block below diagonal — no masking needed (all valid)
STAGE 2: Diagonal block — causal mask applied on this block only
skip:    Above diagonal — not computed at all (saves ~50% work)
```

---

## References

- [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.05198) — Dao et al., 2022
- [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691) — Dao, 2023
- [OpenAI Triton](https://openai.github.io/triton/) — GPU programming language
- [Online Normalizer Calculation for Softmax](https://arxiv.org/abs/1805.02867) — Milakov & Gimelshein, 2018

---

## License

MIT




