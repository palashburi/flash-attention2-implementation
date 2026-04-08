# Triton FlashAttention: Complete Technical Dissection

> **A GPU Systems Engineering Guide to Tiled, Memory-Efficient Attention in Triton**
>
> *Assumes familiarity with PyTorch, Transformers, and basic GPU architecture.*

---

## Table of Contents

1. [High-Level Overview (System View)](#1-high-level-overview-system-view)
2. [Tensor Shapes and Memory Layout](#2-tensor-shapes-and-memory-layout)
3. [Triton Kernel Execution Model](#3-triton-kernel-execution-model)
4. [Pointer System in Triton](#4-pointer-system-in-triton)
5. [Forward Pass Breakdown (FlashAttention)](#5-forward-pass-breakdown-flashattention)
6. [Backward Pass System](#6-backward-pass-system)
7. [Masking Logic](#7-masking-logic)
8. [Autotuning System](#8-autotuning-system)
9. [GPU Memory Flow](#9-gpu-memory-flow)
10. [Computational Complexity](#10-computational-complexity)
11. [Numerical Stability](#11-numerical-stability)
12. [Kernel Scheduling and Parallelism](#12-kernel-scheduling-and-parallelism)
13. [Full Dataflow Walkthrough](#13-full-dataflow-walkthrough)
14. [End-to-End Execution Timeline](#14-end-to-end-execution-timeline)
15. [Final Summary](#15-final-summary)

---

## 1. High-Level Overview (System View)

### 1.1 What Algorithm This Implements

This code implements **FlashAttention-style tiled attention** using OpenAI's Triton compiler. It provides both a **forward pass** and a **backward pass** (gradient computation) for multi-head self-attention, the core operation of Transformer models.

Standard attention computes:

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}}\right) V
$$

FlashAttention computes the **exact same result** but restructures the computation to be **memory-efficient** by processing the attention matrix in tiles rather than materializing the full $N \times N$ matrix.

### 1.2 The Problem With Naive Attention

In naive attention, the computation proceeds as:

```
Step 1:  S = Q @ K^T            → shape (B, H, N, N)    → written to HBM
Step 2:  P = softmax(S)         → shape (B, H, N, N)    → written to HBM
Step 3:  O = P @ V              → shape (B, H, N, D)    → written to HBM
```

The attention matrix `S` and `P` are both `N × N` where `N` is the sequence length. For `N = 4096` with `float16`, a single head's attention matrix consumes:

```
4096 × 4096 × 2 bytes = 32 MB per head
```

For `B=8, H=16`: that's **4 GB** just for the attention matrices — and they must be **read and written from HBM** (High Bandwidth Memory) at every step.

### 1.3 The Memory Bottleneck

Modern GPUs have a **two-tier memory hierarchy**:

```
┌─────────────────────────────────────┐
│         GPU Compute Cores           │
│  ┌───────────────────────────────┐  │
│  │    SRAM (Shared Memory)       │  │
│  │    ~192 KB per SM             │  │
│  │    ~19 TB/s bandwidth         │  │
│  └───────────────────────────────┘  │
│              ↕ (fast)               │
│  ┌───────────────────────────────┐  │
│  │    HBM (Global Memory)        │  │
│  │    40-80 GB                   │  │
│  │    ~2 TB/s bandwidth          │  │
│  └───────────────────────────────┘  │
└─────────────────────────────────────┘
```

Naive attention is **memory-bound**: the GPU spends most of its time waiting for data to transfer between HBM and compute cores. The actual arithmetic (matrix multiplies) is fast — the bottleneck is the **HBM read/write of the N×N matrices**.

### 1.4 How Tiling and SRAM Reuse Solve This

FlashAttention restructures the computation to:

1. **Never materialize the full N×N attention matrix** in HBM.
2. **Process attention in small tiles** (blocks) that fit entirely in SRAM.
3. **Fuse softmax computation** into the tiled loop using an online algorithm.
4. **Accumulate the output** incrementally in SRAM registers.

The key insight is that softmax can be computed **incrementally** using running statistics (max and sum), eliminating the need to see the entire row of attention scores at once.

### 1.5 Complexity Comparison

| Metric | Naive Attention | FlashAttention (Tiled) |
|---|---|---|
| **Compute** | O(N² · d) | O(N² · d) — *identical* |
| **HBM Memory** | O(N²) for S, P matrices | O(N · d) — *no N² matrix* |
| **HBM I/O** | O(N² · d + N²) | O(N² · d² / M) where M = SRAM size |
| **SRAM Usage** | Minimal | O(block_size² + block_size · d) |

The compute is the same — FlashAttention doesn't reduce FLOPs. It reduces **memory traffic**, which is the actual bottleneck.

### 1.6 Full Pipeline

```
PyTorch tensors (Q, K, V in HBM)
         │
         ▼
Triton kernel launch (grid of programs)
         │
         ▼
Block tiling: each program handles a block of Q rows
         │
         ▼
Inner loop: iterate over K/V blocks
         │
    ┌────┴────┐
    ▼         ▼
Load K_block  Load V_block    ← HBM → SRAM
    │         │
    ▼         ▼
QK = Q_block @ K_block^T      ← SRAM compute
    │
    ▼
Online softmax update (m_i, l_i)  ← registers
    │
    ▼
O_block += P_block @ V_block   ← SRAM compute
    │
    └──── loop back for next K/V block
         │
         ▼
Normalize: O_block /= l_i
         │
         ▼
Write O_block to HBM           ← SRAM → HBM
```

---

## 2. Tensor Shapes and Memory Layout

### 2.1 Complete Tensor Catalog

#### Forward Pass Tensors

| Tensor | Shape | Dtype | Location | Purpose |
|---|---|---|---|---|
| `Q` | `(B, H, N, D)` | float16 | HBM | Query matrix |
| `K` | `(B, H, N, D)` | float16 | HBM | Key matrix |
| `V` | `(B, H, N, D)` | float16 | HBM | Value matrix |
| `O` | `(B, H, N, D)` | float16 | HBM | Output matrix |
| `M` | `(B, H, N)` | float32 | HBM | Logsumexp per query (for backward) |

Where: `B` = BATCH_SIZE, `H` = NUM_HEADS, `N` = SEQ_LEN, `D` = HEAD_DIM.

#### Backward Pass Tensors

| Tensor | Shape | Dtype | Location | Purpose |
|---|---|---|---|---|
| `dO` | `(B, H, N, D)` | float16 | HBM | Gradient of loss w.r.t. output |
| `dQ` | `(B, H, N, D)` | float16 | HBM | Gradient w.r.t. queries |
| `dK` | `(B, H, N, D)` | float16 | HBM | Gradient w.r.t. keys |
| `dV` | `(B, H, N, D)` | float16 | HBM | Gradient w.r.t. values |
| `D` | `(B, H, N)` | float32 | HBM | Row-wise dot product O ⊙ dO |

#### In-Kernel (SRAM/Register) Tensors

| Tensor | Shape | Location | Purpose |
|---|---|---|---|
| `Q_block` | `(BLOCK_Q, D)` | SRAM | Tile of queries, loaded once |
| `K_block` | `(D, BLOCK_KV)` | SRAM | Tile of keys (transposed) |
| `V_block` | `(BLOCK_KV, D)` | SRAM | Tile of values |
| `O_block` | `(BLOCK_Q, D)` | Registers | Accumulator for output |
| `m_i` | `(BLOCK_Q,)` | Registers | Running row-wise max |
| `l_i` | `(BLOCK_Q,)` | Registers | Running row-wise sum |
| `QK_block` | `(BLOCK_Q, BLOCK_KV)` | Registers | Attention score tile |
| `P_block` | `(BLOCK_Q, BLOCK_KV)` | Registers | Softmax probability tile |

### 2.2 Memory Layout: Strides Explained

PyTorch stores tensors in **row-major (C-contiguous)** order by default. For a 4D tensor `Q` of shape `(B, H, N, D)`, the memory layout is:

```
Memory address of Q[b][h][n][d] = base + b*stride_batch + h*stride_head + n*stride_seq + d*stride_dim
```

For a contiguous tensor:

```
stride_batch = H * N * D    (jump over all heads, all tokens, all dims)
stride_head  = N * D        (jump over all tokens, all dims)
stride_seq   = D            (jump over all dims)
stride_dim   = 1            (adjacent elements)
```

**Concrete example** with `B=8, H=16, N=4096, D=64`:

```
stride_batch = 16 * 4096 * 64 = 4,194,304
stride_head  = 4096 * 64      = 262,144
stride_seq   = 64
stride_dim   = 1
```

**Why strides are passed into kernels**: Triton kernels operate on raw memory pointers. They don't understand PyTorch tensor objects. Strides provide the **address arithmetic** needed to navigate the 4D tensor from a flat memory pointer. This also allows the same kernel to work with non-contiguous tensors (e.g., transposed views).

### 2.3 Memory Access Visualization

```
HBM Layout for Q (contiguous):

Batch 0, Head 0:
┌──────────────────────────────────────────────────────┐
│ Token 0: [d0, d1, d2, ..., d63]                      │  ← stride_seq apart
│ Token 1: [d0, d1, d2, ..., d63]                      │
│ ...                                                   │
│ Token 4095: [d0, d1, d2, ..., d63]                   │
├──────────────────────────────────────────────────────┤  ← stride_head apart
│ Batch 0, Head 1:                                      │
│ Token 0: [d0, d1, d2, ..., d63]                      │
│ ...                                                   │
├──────────────────────────────────────────────────────┤
│ ...                                                   │  ← stride_batch apart
├──────────────────────────────────────────────────────┤
│ Batch 1, Head 0:                                      │
│ ...                                                   │
└──────────────────────────────────────────────────────┘
```

### 2.4 How Triton Reads Each Tensor

**Q**: Loaded once per program via `tl.make_block_ptr`. A contiguous `(BLOCK_Q, HEAD_DIM)` tile is loaded into SRAM and reused across all K/V iterations.

**K**: Loaded as `(HEAD_DIM, BLOCK_KV)` — note the **transposition**. This is because we compute `Q @ K^T`, and loading K in transposed form avoids an explicit transpose. Achieved by swapping strides: `strides=(stride_K_dim, stride_K_seq)`.

**V**: Loaded as `(BLOCK_KV, HEAD_DIM)` tiles, streaming through the inner loop.

**O**: Written once at the end of the kernel after all K/V blocks have been processed.

**M**: Written once per query token — a single float32 logsumexp value. Read during backward pass.

---

## 3. Triton Kernel Execution Model

### 3.1 Programs, Not Threads

Unlike CUDA where you think in terms of threads and thread blocks, Triton abstracts this into **programs**. Each Triton program is conceptually a single execution unit that processes one tile of the computation. The Triton compiler maps programs onto GPU warps and thread blocks automatically.

### 3.2 Program ID Mapping

The forward kernel uses a **2D grid** (with a dummy third dimension):

```python
grid = lambda args: (
    triton.cdiv(SEQ_LEN, args["BLOCK_SIZE_Q"]),  # program_id(0)
    BATCH_SIZE * NUM_HEADS,                        # program_id(1)
    1,                                             # program_id(2) — unused
)
```

| Program ID | Dimension | Iterates Over | Count |
|---|---|---|---|
| `tl.program_id(0)` | `block_index_q` | Sequence blocks of Q | `⌈N / BLOCK_Q⌉` |
| `tl.program_id(1)` | `index_batch_head` | Flattened (batch, head) pairs | `B × H` |
| `tl.program_id(2)` | — | Unused in forward | 1 |

### 3.3 Visual Grid Layout

```
For B=8, H=16, N=4096, BLOCK_Q=128:

program_id(0) — 32 blocks across sequence
program_id(1) — 128 batch-head pairs

Total programs = 32 × 128 = 4,096 programs launched in parallel

Grid visualization:

        block_index_q →
        0    1    2    3   ...  31
    ┌────┬────┬────┬────┬─────┬────┐
  0 │ P  │ P  │ P  │ P  │ ... │ P  │  ← Batch 0, Head 0
    ├────┼────┼────┼────┼─────┼────┤
  1 │ P  │ P  │ P  │ P  │ ... │ P  │  ← Batch 0, Head 1
    ├────┼────┼────┼────┼─────┼────┤
    │    ...                        │
    ├────┼────┼────┼────┼─────┼────┤
127 │ P  │ P  │ P  │ P  │ ... │ P  │  ← Batch 7, Head 15
    └────┴────┴────┴────┴─────┴────┘

Each 'P' is one Triton program that:
  - Loads BLOCK_Q rows of Q
  - Iterates over ALL K/V blocks
  - Produces BLOCK_Q rows of O
```

### 3.4 Extracting Batch and Head from Flattened Index

```python
index_batch_head = tl.program_id(1)
index_batch = index_batch_head // NUM_HEADS   # which batch
index_head  = index_batch_head % NUM_HEADS    # which head within that batch
```

Example: `index_batch_head = 35` with `NUM_HEADS = 16`:
- `index_batch = 35 // 16 = 2` → batch 2
- `index_head = 35 % 16 = 3` → head 3

### 3.5 Backward Kernel Grid

The backward kernels use a **3D grid**:

```python
grid = (SEQ_LEN // BLOCK_SIZE_MACRO, 1, BATCH_SIZE * NUM_HEADS)
```

| Program ID | Dimension | Purpose |
|---|---|---|
| `tl.program_id(0)` | Sequence block index | Which block of K/V (or Q) to process |
| `tl.program_id(1)` | Unused (=1) | — |
| `tl.program_id(2)` | Batch-head pair | Which (batch, head) to process |

### 3.6 Parallelism Count

For the test configuration `B=8, H=16, N=4096`:

| Kernel | Grid | Total Programs |
|---|---|---|
| Forward `_attn_fwd` | `(32, 128, 1)` | **4,096** |
| Preprocess `_attn_bwd_preprocess` | `(32, 128)` | **4,096** |
| dK/dV `_attn_bwd_dk_dv` | `(32, 1, 128)` | **4,096** |
| dQ `_attn_bwd_dq` | `(32, 1, 128)` | **4,096** |

All programs within a kernel launch execute **concurrently** (limited by GPU SM count and occupancy).

---

## 4. Pointer System in Triton

### 4.1 The qvk_offset: Isolating a Batch-Head Slice

```python
qvk_offset = (
    index_batch.to(tl.int64) * stride_Q_batch
    + index_head.to(tl.int64) * stride_Q_head
)
```

This computes the **byte offset** (in elements) from the base pointer of Q to the start of the `(N, D)` matrix for a specific batch and head. All block pointers are created relative to `Q + qvk_offset`, `K + qvk_offset`, etc.

```
Memory:
┌─────────────────────────────────────────────────────┐
│ Q[0][0]  Q[0][1]  ...  Q[0][15]  Q[1][0]  ...      │
│ ▲                                                    │
│ base                                                 │
│          ▲                                           │
│          base + 1*stride_head                        │
│                                    ▲                 │
│                                    base + 1*stride_batch
└─────────────────────────────────────────────────────┘

qvk_offset for batch=1, head=3:
  = 1 * stride_batch + 3 * stride_head
  = 1 * (H*N*D) + 3 * (N*D)
  = 16*4096*64 + 3*4096*64
  = 4,194,304 + 786,432
  = 4,980,736 elements from base
```

### 4.2 Block Pointers: `tl.make_block_ptr`

Triton provides `tl.make_block_ptr` as a high-level abstraction for accessing 2D tiles of memory. It creates a pointer to a rectangular block within a 2D logical array.

#### Q Block Pointer

```python
Q_block_ptr = tl.make_block_ptr(
    base=Q + qvk_offset,                          # start of this head's Q
    shape=(SEQ_LEN, HEAD_DIM),                     # logical 2D shape
    strides=(stride_Q_seq, stride_Q_dim),          # how to traverse rows/cols
    offsets=(block_index_q * BLOCK_SIZE_Q, 0),     # top-left corner of the block
    block_shape=(BLOCK_SIZE_Q, HEAD_DIM),           # tile size to load
    order=(1, 0),                                   # memory order (row-major)
)
```

```
Q for this (batch, head) — shape (N, D):

     dim 0    dim 1    dim 2   ...   dim D-1
    ┌────────┬────────┬────────┬─────┬────────┐
  0 │        │        │        │     │        │
  1 │        │        │        │     │        │
    │  ...   │  ...   │  ...   │ ... │  ...   │
    ├────────┼────────┼────────┼─────┼────────┤ ← block_index_q * BLOCK_Q
    │████████│████████│████████│█████│████████│
    │████████│████████│████████│█████│████████│  ← BLOCK_Q rows
    │████████│████████│████████│█████│████████│     × HEAD_DIM cols
    │████████│████████│████████│█████│████████│
    ├────────┼────────┼────────┼─────┼────────┤ ← (block_index_q+1) * BLOCK_Q
    │        │        │        │     │        │
    └────────┴────────┴────────┴─────┴────────┘

    █ = data loaded by Q_block_ptr
```

#### K Block Pointer (Transposed!)

```python
K_block_ptr = tl.make_block_ptr(
    base=K + qvk_offset,
    shape=(HEAD_DIM, SEQ_LEN),           # ← TRANSPOSED shape!
    strides=(stride_K_dim, stride_K_seq), # ← SWAPPED strides!
    offsets=(0, 0),
    block_shape=(HEAD_DIM, BLOCK_SIZE_KV),
    order=(0, 1),                         # ← Column-major order
)
```

**Why K is transposed**: We need to compute `Q @ K^T`. Instead of loading K as `(N, D)` and transposing it, we create a pointer that **views K's memory as if it were transposed** — shape `(D, N)`. This is done by swapping the strides:

```
K in memory:  shape (N, D), strides (stride_seq, stride_dim)
K as viewed:  shape (D, N), strides (stride_dim, stride_seq)  ← dimensions swapped

Result: K_block loaded as (HEAD_DIM, BLOCK_KV) = K^T tile
```

```
K^T logical view — shape (D, N):

         token 0  token 1  ...  token BLOCK_KV-1
        ┌────────┬────────┬─────┬────────┐
  dim 0 │        │        │     │        │
  dim 1 │        │        │     │        │    ← HEAD_DIM rows
  ...   │        │        │     │        │       × BLOCK_KV cols
  dim D │        │        │     │        │
        └────────┴────────┴─────┴────────┘
            ▲
            starts at offset 0, advances by BLOCK_KV each iteration
```

#### V Block Pointer

```python
V_block_ptr = tl.make_block_ptr(
    base=V + qvk_offset,
    shape=(SEQ_LEN, HEAD_DIM),
    strides=(stride_V_seq, stride_V_dim),
    offsets=(0, 0),
    block_shape=(BLOCK_SIZE_KV, HEAD_DIM),
    order=(1, 0),
)
```

V is loaded in natural orientation `(BLOCK_KV, HEAD_DIM)`, advancing down the sequence dimension alongside K.

#### O Block Pointer

```python
O_block_ptr = tl.make_block_ptr(
    base=O + qvk_offset,
    shape=(SEQ_LEN, HEAD_DIM),
    strides=(stride_O_seq, stride_O_dim),
    offsets=(block_index_q * BLOCK_SIZE_Q, 0),
    block_shape=(BLOCK_SIZE_Q, HEAD_DIM),
    order=(1, 0),
)
```

Same layout as Q — writes the final output tile to the corresponding rows.

### 4.3 The `order` Parameter

- `order=(1, 0)` — **Row-major**: adjacent elements in memory are along dimension 1 (columns). Standard for Q, V, O.
- `order=(0, 1)` — **Column-major**: adjacent elements in memory are along dimension 0 (rows). Used for K^T because the transposition swaps the natural access order.

### 4.4 Pointer Advancement: `tl.advance`

Inside the inner loop, K and V block pointers are advanced to the next tile:

```python
K_block_ptr = tl.advance(K_block_ptr, (0, BLOCK_SIZE_KV))   # slide right by BLOCK_KV columns
V_block_ptr = tl.advance(V_block_ptr, (BLOCK_SIZE_KV, 0))   # slide down by BLOCK_KV rows
```

```
K^T advancement:

  Iteration 0:        Iteration 1:        Iteration 2:
  ┌───┬───┬───┐      ┌───┬───┬───┐      ┌───┬───┬───┐
  │███│   │   │      │   │███│   │      │   │   │███│
  │███│   │   │  →   │   │███│   │  →   │   │   │███│
  │███│   │   │      │   │███│   │      │   │   │███│
  └───┴───┴───┘      └───┴───┴───┘      └───┴───┴───┘
   ▲                      ▲                      ▲
   BLOCK_KV cols     next BLOCK_KV cols    next BLOCK_KV cols

V advancement (same pattern but rows instead of columns)
```

### 4.5 Raw Pointer Arithmetic (Backward Kernels)

The backward kernels use **raw pointer arithmetic** instead of `make_block_ptr` because they need fine-grained offset arrays for masking:

```python
# Compute raw pointer to a 2D tile using offset arrays
Q_block = tl.load(Q + offs_q[:, None] * stride_seq + offs_dim[None, :] * stride_dim)
#                     ^^^^^^^^^^^^^^^^                ^^^^^^^^^^^^^^^^^^
#                     row offsets (column vector)     col offsets (row vector)
#                     shape: (BLOCK_Q, 1)             shape: (1, HEAD_DIM)
#
# Broadcasting produces shape: (BLOCK_Q, HEAD_DIM) — a grid of pointers
```

This is equivalent to:

```
For each (i, j) in the block:
    address = Q_base + offs_q[i] * stride_seq + offs_dim[j] * stride_dim
```

---

## 5. Forward Pass Breakdown (FlashAttention)

### 5.1 Stage Logic

The forward kernel uses a **stage** system to handle causal vs. non-causal attention:

| STAGE Value | Meaning | Used When |
|---|---|---|
| `1` | Process all K/V blocks (no masking) | Non-causal attention (full pass) |
| `2` | Process the diagonal block (with causal mask) | Causal: the block straddling the diagonal |
| `3` | Causal attention: runs stages 1 + 2 | Top-level causal flag |

When `STAGE = 3` (causal), the kernel runs `_attn_fwd_inner` **twice**:

```python
if STAGE == 1 or STAGE == 3:
    # First call with STAGE = 4 - STAGE = 1 (for causal) or 3 (for non-causal=1 → passes STAGE=3)
    # When causal (STAGE=3): 4-3=1 → process blocks LEFT of diagonal (no masking needed)
    O_block, l_i, m_i = _attn_fwd_inner(..., STAGE=4-STAGE, ...)

if STAGE == 3:
    # Second call with STAGE=2 → process the DIAGONAL block (with masking)
    O_block, l_i, m_i = _attn_fwd_inner(..., STAGE=2, ...)
```

**Why two passes for causal?** For blocks of K/V entirely to the left of the diagonal, no masking is needed — every element is valid. Only the block that straddles the diagonal needs the causal mask. Splitting avoids unnecessary mask comparisons on most iterations.

```
Attention matrix for causal (query blocks as rows, key blocks as columns):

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

STAGE 1: Full block, no masking needed (all below diagonal)
STAGE 2: Diagonal block, causal mask applied
skip:    Above diagonal, not computed (would be masked anyway)
```

### 5.2 Inside `_attn_fwd_inner` — Line by Line

#### Range Determination

```python
if STAGE == 1:
    lo, hi = 0, block_index_q * BLOCK_SIZE_Q
elif STAGE == 2:
    lo, hi = block_index_q * BLOCK_SIZE_Q, (block_index_q + 1) * BLOCK_SIZE_Q
    lo = tl.multiple_of(lo, BLOCK_SIZE_Q)  # compiler optimization hint
else:
    lo, hi = 0, SEQ_LEN  # non-causal: process everything
```

- **STAGE 1**: Process K/V from position 0 to just before the diagonal block.
- **STAGE 2**: Process only the diagonal block.
- **STAGE 3** (non-causal): Process all K/V positions.

#### Pointer Advancement to Start Position

```python
K_block_ptr = tl.advance(K_block_ptr, (0, lo))
V_block_ptr = tl.advance(V_block_ptr, (lo, 0))
```

Skip to the starting K/V position for this stage.

#### The Inner Loop

```python
for start_kv in range(lo, hi, BLOCK_SIZE_KV):
```

This iterates over K/V blocks within the range `[lo, hi)` with stride `BLOCK_SIZE_KV`.

#### Step 1: Compute QK^T (Attention Scores)

```python
K_block = tl.load(K_block_ptr)           # shape: (HEAD_DIM, BLOCK_KV)
QK_block = tl.dot(Q_block, K_block)      # (BLOCK_Q, HEAD_DIM) @ (HEAD_DIM, BLOCK_KV)
                                          # = (BLOCK_Q, BLOCK_KV)
```

This computes one tile of the attention score matrix: `S[q_start:q_end, kv_start:kv_end]`.

```
Q_block         K_block (K^T)      QK_block
(BLOCK_Q × D)   (D × BLOCK_KV)    (BLOCK_Q × BLOCK_KV)
┌───────────┐   ┌──────────┐      ┌──────────┐
│           │   │          │      │          │
│           │ × │          │  =   │   S tile │
│           │   │          │      │          │
└───────────┘   └──────────┘      └──────────┘
```

#### Step 2: Online Softmax Update

This is the **core algorithmic innovation** of FlashAttention.

**For STAGE 2 (diagonal block with masking):**

```python
mask = offs_q[:, None] >= (start_kv + offs_kv[None, :])
QK_block = QK_block * softmax_scale + tl.where(mask, 0, -1.0e6)
m_ij = tl.maximum(m_i, tl.max(QK_block, 1))
QK_block -= m_ij[:, None]
```

**For STAGE 1 or 3 (no masking):**

```python
m_ij = tl.maximum(m_i, tl.max(QK_block, 1) * softmax_scale)
QK_block = QK_block * softmax_scale - m_ij[:, None]
```

The **online softmax** maintains two running statistics per query row:

- **`m_i`**: Running maximum of attention scores (for numerical stability)
- **`l_i`**: Running sum of exponentiated scores (softmax denominator)

The update equations are:

```
For each new block j of attention scores:

  m_new = max(m_old, max(QK_block_j * scale))        ← new running max

  QK_shifted = QK_block_j * scale - m_new             ← shift for stability

  P_block = exp(QK_shifted)                            ← exponentiate

  α = exp(m_old - m_new)                               ← correction factor

  l_new = α * l_old + sum(P_block)                     ← update running sum

  O_new = α * O_old + P_block @ V_block                ← update output accumulator
```

**Why this works**: Traditional softmax requires two passes — one to find the max, one to compute exp and sum. The online algorithm folds both into a single streaming pass by **correcting previous results** whenever a new maximum is found.

#### Step 3: Compute Probabilities

```python
P_block = tl.math.exp(QK_block)    # shape: (BLOCK_Q, BLOCK_KV)
l_ij = tl.sum(P_block, 1)          # shape: (BLOCK_Q,) — row sums
```

These are **un-normalized** probabilities (they'll be normalized at the end by dividing by `l_i`).

#### Step 4: Correction Factor

```python
alpha = tl.math.exp(m_i - m_ij)    # shape: (BLOCK_Q,)
l_i = l_i * alpha + l_ij           # update running sum with correction
```

If the new max `m_ij` is larger than the old max `m_i`, then `alpha < 1`, which **scales down** all previous contributions. If the max didn't change, `alpha = 1` and nothing changes.

#### Step 5: Output Accumulation

```python
V_block = tl.load(V_block_ptr)      # shape: (BLOCK_KV, HEAD_DIM)
P_block = P_block.to(tl.float16)    # cast for efficient matmul

O_block = O_block * alpha[:, None]  # correct previous accumulation
O_block = tl.dot(P_block, V_block, O_block)  # O += P @ V (fused multiply-add)
```

**Why cast to float16?** The `tl.dot` (matrix multiply) is executed on **Tensor Cores**, which operate in float16/bfloat16. The accumulation (`O_block`) stays in float32 for precision. This is a **mixed-precision** pattern: inputs are float16, accumulator is float32.

The third argument to `tl.dot` (`O_block`) enables a **fused multiply-accumulate**: `O_block = P_block @ V_block + O_block` in a single operation.

```
Accumulation across iterations:

Iteration 0:
  O = P_0 @ V_0

Iteration 1:
  α_1 = exp(m_0 - m_1)
  O = α_1 * (P_0 @ V_0) + P_1 @ V_1
    = α_1 * O_old + P_1 @ V_1

Iteration 2:
  α_2 = exp(m_1 - m_2)
  O = α_2 * (α_1 * P_0@V_0 + P_1@V_1) + P_2 @ V_2
    = (α_2*α_1) * P_0@V_0 + α_2 * P_1@V_1 + P_2@V_2

After all iterations:
  O = Σ_j  (Π_{k>j} α_k) * P_j @ V_j
    = Σ_j  exp(m_j - m_final) * P_j @ V_j     ← correctly scaled!
```

#### Step 6: Epilogue (Final Normalization)

Back in `_attn_fwd`:

```python
m_i += tl.math.log(l_i)     # m_i becomes the logsumexp: log(Σ exp(scores))
O_block = O_block / l_i[:, None]   # normalize by softmax denominator
```

The logsumexp `m_i = m + log(l)` is stored for the backward pass. The output is normalized to get proper softmax probabilities.

```python
m_ptrs = M + index_batch_head * SEQ_LEN + offs_q
tl.store(m_ptrs, m_i)                              # write logsumexp to HBM
tl.store(O_block_ptr, O_block.to(O.type.element_ty))  # write output to HBM
```

---

## 6. Backward Pass System

### 6.1 Why Three Separate Kernels?

The backward pass computes gradients `dQ`, `dK`, `dV` from `dO` (the incoming gradient). It's split into three kernels for **memory access pattern** and **parallelism** reasons:

```
┌─────────────────────────┐
│  _attn_bwd_preprocess   │   Compute D = rowsum(O ⊙ dO)
│  (independent per row)  │
└────────────┬────────────┘
             │
     ┌───────┴───────┐
     ▼               ▼
┌────────────┐  ┌─────────────┐
│ _attn_bwd  │  │ _attn_bwd   │
│ _dk_dv     │  │ _dq         │
│            │  │             │
│ Fix K/V    │  │ Fix Q block │
│ block,     │  │ iterate     │
│ iterate    │  │ over all    │
│ over all   │  │ K/V blocks  │
│ Q blocks   │  │             │
└────────────┘  └─────────────┘
     │               │
     ▼               ▼
   dK, dV           dQ
```

**Why not one kernel?** Computing `dK/dV` and `dQ` have **opposite iteration patterns**:

- **dK/dV**: Fix a block of K/V, iterate over all Q blocks to accumulate gradients.
- **dQ**: Fix a block of Q, iterate over all K/V blocks to accumulate gradients.

Combining them in one kernel would either waste SRAM (needing to hold both K/V and Q blocks simultaneously) or require complex synchronization.

### 6.2 Mathematical Derivation

Starting from the forward computation:

$$
S = QK^T \cdot s \qquad P = \text{softmax}(S) \qquad O = PV
$$

Where `s` is `softmax_scale = 1/√d`.

The backward pass computes:

$$
dV = P^T \cdot dO
$$

$$
dP = dO \cdot V^T
$$

$$
dS = P \odot (dP - D) \quad \text{where } D_i = \sum_j P_{ij} \cdot dP_{ij} = \sum_j O_{ij} \cdot dO_{ij}
$$

$$
dQ = dS \cdot K \cdot s
$$

$$
dK = dS^T \cdot Q \cdot s
$$

The term `D = rowsum(O ⊙ dO)` appears because of the **softmax Jacobian**. When differentiating through softmax, the diagonal term `P ⊙ dP` minus the outer product term `P ⊙ (P^T dP)` simplifies to `P ⊙ (dP - D)` where `D` captures the "self-interaction" terms.

### 6.3 Preprocess Kernel: Computing D

```python
@triton.jit
def _attn_bwd_preprocess(O, dO, D, SEQ_LEN, BLOCK_SIZE_Q, HEAD_DIM):
```

This kernel computes:

$$
D_i = \sum_{j=1}^{D} O_{i,j} \cdot dO_{i,j}
$$

for every query position `i`. This is a **row-wise dot product** between O and dO.

```python
O_block = tl.load(...)     # (BLOCK_SIZE_Q, HEAD_DIM)
dO_block = tl.load(...)    # (BLOCK_SIZE_Q, HEAD_DIM)
D_block = tl.sum(dO_block * O_block, axis=1)   # (BLOCK_SIZE_Q,)
tl.store(D_block_ptrs, D_block)
```

**Why compute D separately?** `D` is needed by both the dK/dV and dQ kernels. Computing it once in a cheap preprocessing step avoids redundant computation.

Grid: `(SEQ_LEN // BLOCK_SIZE_MACRO, BATCH_SIZE * NUM_HEADS)` — one program per sequence block per head.

### 6.4 dK/dV Kernel: `_attn_bwd_dk_dv`

This kernel **fixes a block of K/V** and iterates over all Q blocks:

```python
# Fixed: K_block, V_block for this program's KV block
K_block = tl.load(...)   # (BLOCK_KV, HEAD_DIM)
V_block = tl.load(...)   # (BLOCK_KV, HEAD_DIM)

# Accumulators
dV_block = zeros(BLOCK_KV, HEAD_DIM)
dK_block = zeros(BLOCK_KV, HEAD_DIM)

for each Q block:
    # Recompute attention for this (Q_block, K_block) pair
    QK_T_block = scale * K_block @ Q_block^T     # (BLOCK_KV, BLOCK_Q) = P^T tile
    P_T_block = exp(QK_T_block - m)               # using stored logsumexp

    # Accumulate dV
    dV_block += P_T_block @ dO_block              # (BLOCK_KV, BLOCK_Q) @ (BLOCK_Q, D)

    # Compute dS^T
    dpT_block = V_block @ dO_block^T              # (BLOCK_KV, D) @ (D, BLOCK_Q)
    dS_T_block = P_T_block * (dpT_block - Di)     # element-wise

    # Accumulate dK
    dK_block += scale * dS_T_block @ Q_block      # (BLOCK_KV, BLOCK_Q) @ (BLOCK_Q, D)
```

**Key insight**: The attention matrix `P` is **recomputed** from Q, K, and the stored logsumexp `M`, rather than being stored from the forward pass. This is the core memory saving — we trade recomputation for reduced memory.

**Transposed computation**: Notice the kernel computes `P^T` (transposed attention) because the accumulation pattern is `dV += P^T @ dO`. Working with `P^T` directly avoids transposing later.

### 6.5 dQ Kernel: `_attn_bwd_dq`

This kernel **fixes a block of Q** and iterates over all K/V blocks:

```python
Q_block = tl.load(...)      # (BLOCK_Q, HEAD_DIM)
dO_block = tl.load(...)     # (BLOCK_Q, HEAD_DIM)
M_block = tl.load(...)      # (BLOCK_Q,) — logsumexp
Di = tl.load(...)           # (BLOCK_Q,) — D values

dQ_block = zeros(BLOCK_Q, HEAD_DIM)

for each KV block:
    K_T_block = tl.load(...)  # (HEAD_DIM, BLOCK_KV) — K transposed
    V_T_block = tl.load(...)  # (HEAD_DIM, BLOCK_KV) — V transposed

    # Recompute attention
    QK_block = scale * Q_block @ K_T_block        # (BLOCK_Q, BLOCK_KV)
    P_block = exp(QK_block - M_block)              # attention probabilities

    # Compute dS
    dP_block = dO_block @ V_T_block                # (BLOCK_Q, BLOCK_KV)
    dS_block = P_block * (dP_block - Di[:, None])  # softmax gradient

    # Accumulate dQ
    dQ_block += scale * dS_block @ K_T_block^T     # (BLOCK_Q, BLOCK_KV) @ (BLOCK_KV, D)
```

### 6.6 Block Size Asymmetry: MICRO vs MACRO

```python
BLOCK_SIZE_MICRO, BLOCK_SIZE_MACRO = 32, 128
```

| Kernel | Outer Block | Inner Block | Rationale |
|---|---|---|---|
| `_attn_bwd_dk_dv` | KV: MACRO (128) | Q: MICRO (32) | Large KV block stays in SRAM; small Q tiles stream through |
| `_attn_bwd_dq` | Q: MACRO (128) | KV: MICRO (32) | Large Q block stays in SRAM; small KV tiles stream through |

The **outer (fixed) block is large** to maximize SRAM reuse. The **inner (streaming) block is small** to fit alongside the fixed block in SRAM.

---

## 7. Masking Logic

### 7.1 Causal Masking in the Forward Pass

In causal attention, token `i` can only attend to tokens `j ≤ i`. In the tiled computation, masking is applied **within the diagonal block** (STAGE 2):

```python
if STAGE == 2:
    mask = offs_q[:, None] >= (start_kv + offs_kv[None, :])
    QK_block = QK_block * softmax_scale + tl.where(mask, 0, -1.0e6)
```

**Breaking this down:**

```
offs_q:   [q_start, q_start+1, ..., q_start+BLOCK_Q-1]     — shape (BLOCK_Q,)
offs_kv:  [0, 1, ..., BLOCK_KV-1]                           — shape (BLOCK_KV,)

mask[i, j] = (q_start + i) >= (start_kv + j)

For the diagonal block where q_start == start_kv:
  mask[i, j] = i >= j    ← lower-triangular!
```

```
mask for a diagonal block (BLOCK_Q=4, BLOCK_KV=4):

     kv0  kv1  kv2  kv3
q0 [  1    0    0    0  ]
q1 [  1    1    0    0  ]
q2 [  1    1    1    0  ]
q3 [  1    1    1    1  ]

1 = keep (query can attend to this key)
0 = mask (replace with -1e6)
```

**Why -1.0e6 instead of -inf?** Using `-inf` can cause NaN issues in some edge cases with the exp computation. `-1.0e6` is a large enough negative number that `exp(-1e6) ≈ 0` for all practical purposes, while being numerically safer.

### 7.2 Masking in the Backward Pass

In `_attn_bwd_dk_dv`:

```python
if STAGE == 3:
    mask_block = offs_q[None, :] >= offs_kv[:, None]  # (BLOCK_KV, BLOCK_Q)
    P_T_block = tl.where(mask_block, P_T_block, 0.0)
```

In `_attn_bwd_dq`:

```python
if STAGE == 3:
    offs_kv = curr_kv + tl.arange(0, BLOCK_KV)
    mask_block = offs_q[:, None] >= offs_kv[None, :]  # (BLOCK_Q, BLOCK_KV)
    P_block = tl.where(mask_block, P_block, 0.0)
```

**Key difference**: In the backward pass, masking uses `0.0` instead of `-1e6`. This is because the backward kernels recompute `P` from the stored logsumexp `M` (which was computed correctly during forward). The recomputed `P` values for masked positions will be tiny (`exp(-large)`) but not exactly zero. Setting them to `0.0` ensures no gradient flows through masked positions.

### 7.3 Stage-Based Masking Optimization

For causal attention, the **full block below the diagonal doesn't need any masking** — all entries are valid. Only the diagonal block needs the mask. This optimization saves the cost of mask computation and comparison for the majority of blocks.

```
Savings: For a sequence with T/B blocks (T=SEQ_LEN, B=BLOCK_SIZE):
  - Blocks needing masks:  T/B (one diagonal block per Q block)
  - Total blocks computed: ~(T/B)² / 2 (lower triangle)
  - Fraction masked:       ~2B/T << 1 for large sequences
```

---

## 8. Autotuning System

### 8.1 Configuration Space

```python
@triton.autotune(
    [
        triton.Config(
            {"BLOCK_SIZE_Q": BLOCK_SIZE_Q, "BLOCK_SIZE_KV": BLOCK_SIZE_KV},
            num_stages=num_stages,
            num_warps=num_warps,
        )
        for BLOCK_SIZE_Q in [64, 128]
        for BLOCK_SIZE_KV in [32, 64]
        for num_stages in [3, 4, 7]
        for num_warps in [2, 4]
    ],
    key=["SEQ_LEN", "HEAD_DIM"],
)
```

This generates **2 × 2 × 3 × 2 = 24 configurations** to benchmark.

### 8.2 Parameter Meanings

| Parameter | Values | Effect |
|---|---|---|
| `BLOCK_SIZE_Q` | 64, 128 | Number of query rows per program. Larger = more SRAM, more reuse. |
| `BLOCK_SIZE_KV` | 32, 64 | Number of K/V positions per inner loop iteration. Larger = fewer iterations but more SRAM. |
| `num_stages` | 3, 4, 7 | **Software pipelining depth**. Higher = more memory loads overlapped with computation, but uses more SRAM for buffering. |
| `num_warps` | 2, 4 | Number of warps per program. Each warp = 32 GPU threads. More warps = more thread-level parallelism, but divides SRAM. |

### 8.3 How Autotuning Works

```
First call with new (SEQ_LEN, HEAD_DIM):
┌──────────────────────────────────────────────────┐
│ For each of 24 configs:                          │
│   1. Compile kernel with that config             │
│   2. Run kernel on actual data (warmup)          │
│   3. Run kernel multiple times (benchmark)       │
│   4. Record median execution time                │
│                                                   │
│ Select config with lowest median time             │
│ Cache result keyed by (SEQ_LEN, HEAD_DIM)        │
└──────────────────────────────────────────────────┘

Subsequent calls with same (SEQ_LEN, HEAD_DIM):
  → Use cached best config immediately
```

The `key=["SEQ_LEN", "HEAD_DIM"]` means autotuning is re-triggered whenever these values change, since optimal block sizes depend on the problem dimensions.

### 8.4 Why These Specific Values?

**BLOCK_SIZE_Q: 64 or 128**
- Must be a power of 2 for efficient memory access.
- 128 rows × 64 dims × 2 bytes = 16 KB for Q_block alone.
- 256+ would exceed SRAM limits on most GPUs.

**BLOCK_SIZE_KV: 32 or 64**
- Smaller than BLOCK_SIZE_Q because K and V blocks are loaded repeatedly in the inner loop.
- `BLOCK_SIZE_KV ≤ HEAD_DIM` is asserted: `tl.static_assert(BLOCK_SIZE_KV <= HEAD_DIM)`.
- Smaller blocks = more iterations but less SRAM per iteration.

**num_stages: Software Pipelining**
- Stage 3: While computing on block N, prefetch block N+1 and N+2.
- Stage 7: Deeper pipeline, more prefetching. Better for memory-bound kernels but uses more SRAM for buffers.

**num_warps: Thread Parallelism**
- 2 warps = 64 threads: Better when SRAM is the bottleneck (smaller blocks).
- 4 warps = 128 threads: Better when compute is the bottleneck (larger blocks).

---

## 9. GPU Memory Flow

### 9.1 Memory Hierarchy in This Kernel

```
┌──────────────────────────────────────────────────────────────┐
│                    GPU Memory Hierarchy                       │
│                                                               │
│  ┌─────────────────────────────────┐                         │
│  │       Registers (per thread)     │  ← m_i, l_i, alpha    │
│  │       ~256 KB total per SM       │  ← O_block accumulator │
│  │       ~0 latency                 │                         │
│  └──────────────┬──────────────────┘                         │
│                 │                                             │
│  ┌──────────────▼──────────────────┐                         │
│  │      Shared Memory (SRAM)       │  ← Q_block (loaded once)│
│  │      ~192 KB per SM             │  ← K_block, V_block     │
│  │      ~5 cycle latency           │    (loaded each iter)   │
│  │      ~19 TB/s bandwidth         │  ← QK_block, P_block   │
│  └──────────────┬──────────────────┘                         │
│                 │                                             │
│  ┌──────────────▼──────────────────┐                         │
│  │      L2 Cache                   │  ← May cache frequently │
│  │      ~40 MB                     │    accessed blocks       │
│  │      ~20 cycle latency          │                         │
│  └──────────────┬──────────────────┘                         │
│                 │                                             │
│  ┌──────────────▼──────────────────┐                         │
│  │      HBM (Global Memory)        │  ← Q, K, V, O, M      │
│  │      40-80 GB                   │  ← All input/output     │
│  │      ~400 cycle latency         │    tensors              │
│  │      ~2 TB/s bandwidth          │                         │
│  └─────────────────────────────────┘                         │
└──────────────────────────────────────────────────────────────┘
```

### 9.2 Data Movement Per Program (Forward)

For one program processing `BLOCK_Q=128` query rows with `N/BLOCK_KV` inner iterations:

```
SRAM Resident (loaded once):
  Q_block:  BLOCK_Q × HEAD_DIM × 2 bytes = 128 × 64 × 2 = 16 KB

Streamed through SRAM (each iteration):
  K_block:  HEAD_DIM × BLOCK_KV × 2 bytes = 64 × 64 × 2 = 8 KB per iter
  V_block:  BLOCK_KV × HEAD_DIM × 2 bytes = 64 × 64 × 2 = 8 KB per iter

Register Resident:
  O_block:  BLOCK_Q × HEAD_DIM × 4 bytes = 128 × 64 × 4 = 32 KB (float32)
  m_i:      BLOCK_Q × 4 bytes = 512 bytes
  l_i:      BLOCK_Q × 4 bytes = 512 bytes

Total SRAM per program: ~32 KB (fits easily)
Total registers per program: ~33 KB
```

### 9.3 HBM Read/Write Budget (Forward)

```
Reads from HBM:
  Q:  B × H × N × D × 2 bytes   (each Q block read once)
  K:  B × H × N × D × 2 bytes   (each K block read N/BLOCK_Q times across programs)
  V:  B × H × N × D × 2 bytes   (each V block read N/BLOCK_Q times)

BUT: Since each program reads ALL K/V blocks but only ONE Q block:
  Total K reads = (N/BLOCK_Q) programs × N × D = N²·D / BLOCK_Q
  Total V reads = same

Writes to HBM:
  O:  B × H × N × D × 2 bytes   (each output block written once)
  M:  B × H × N × 4 bytes       (logsumexp, written once)
```

### 9.4 Why Q Stays in SRAM

```python
Q_block = tl.load(Q_block_ptr)  # Loaded ONCE, used in every inner loop iteration
```

Q is the **outer loop** variable. Each program loads its Q block once and reuses it across all `N/BLOCK_KV` inner loop iterations. This gives a **reuse factor** of `N/BLOCK_KV`.

For `N=4096, BLOCK_KV=64`: Q is reused **64 times**, saving 63 redundant HBM reads.

### 9.5 Bandwidth Reduction vs. Naive Attention

```
Naive attention HBM traffic:
  Read Q, K:          2 × B×H×N×D
  Write S (N×N):      B×H×N²          ← HUGE
  Read S for softmax: B×H×N²
  Write P:            B×H×N²          ← HUGE
  Read P, V:          B×H×N² + B×H×N×D
  Write O:            B×H×N×D
  Total ≈ 3×B×H×N² + 4×B×H×N×D

FlashAttention HBM traffic:
  Read Q:             B×H×N×D         (once per block)
  Read K:             B×H×N×D × (N/BLOCK_Q)
  Read V:             B×H×N×D × (N/BLOCK_Q)
  Write O:            B×H×N×D
  Write M:            B×H×N
  Total ≈ 2×B×H×N²×D/BLOCK_Q + 2×B×H×N×D

For N=4096, D=64, BLOCK_Q=128:
  Naive N² terms:  3 × N² ≈ 50M elements
  Flash:           2 × N × D × N/BLOCK_Q ≈ 4M elements
  Reduction: ~12.5×
```

---

## 10. Computational Complexity

### 10.1 FLOP Count

Both naive and FlashAttention perform the **same FLOPs**:

```
Forward pass:
  Q @ K^T:    2 × B × H × N × N × D   FLOPs  (matmul)
  P @ V:      2 × B × H × N × N × D   FLOPs  (matmul)
  Softmax:    ~5 × B × H × N × N       FLOPs  (exp, sum, div)
  Total:      ~4 × B × H × N² × D      FLOPs

For B=8, H=16, N=4096, D=64:
  Total = 4 × 8 × 16 × 4096² × 64 ≈ 5.5 × 10¹¹ FLOPs = 550 GFLOP
```

### 10.2 Memory Comparison

| | Naive | FlashAttention |
|---|---|---|
| **Extra memory** | `O(B·H·N²)` for S, P | `O(B·H·N)` for M |
| **For B=8, H=16, N=4096** | 32 GB (float16) | 2 MB (float32) |
| **Reduction factor** | — | **~16,000×** |

### 10.3 Arithmetic Intensity

```
Arithmetic Intensity = FLOPs / Bytes transferred

Naive:
  FLOPs ≈ 4·B·H·N²·D
  Bytes ≈ 3·B·H·N²·2 (dominated by N² matrices)
  AI ≈ 4D/6 ≈ 42 FLOP/byte

FlashAttention:
  FLOPs ≈ 4·B·H·N²·D
  Bytes ≈ 2·B·H·N²·D·2/BLOCK_Q
  AI ≈ 4·BLOCK_Q/4 = BLOCK_Q ≈ 128 FLOP/byte

Higher arithmetic intensity → more compute-bound → better GPU utilization
```

---

## 11. Numerical Stability

### 11.1 The Logsumexp Trick

Standard softmax is numerically unstable because `exp(x)` overflows for large `x`:

```python
# UNSTABLE:
softmax(x)_i = exp(x_i) / Σ_j exp(x_j)    # exp(1000) = inf!

# STABLE:
m = max(x)
softmax(x)_i = exp(x_i - m) / Σ_j exp(x_j - m)    # exp(0) = 1, no overflow
```

### 11.2 Online Logsumexp in Tiled Computation

The challenge: in tiled attention, we don't see all of `x` at once. The **online algorithm** handles this:

```
After processing blocks 0..j, we have:
  m_j = max over all blocks seen so far
  l_j = Σ exp(x_k - m_j) for all elements k seen so far

When we see block j+1:
  m_{j+1} = max(m_j, max(x_{j+1}))

  # Correction: all previous exp() values need to be rescaled
  α = exp(m_j - m_{j+1})    # ≤ 1 if new max is larger

  l_{j+1} = α · l_j + Σ exp(x_{j+1} - m_{j+1})
  O_{j+1} = α · O_j + softmax_tile @ V_tile
```

**Correctness proof sketch**: At any point, `O_j / l_j` equals the correctly normalized attention output for all blocks seen so far. The correction factor `α` ensures that when a new maximum is discovered, all previous contributions are properly rescaled.

### 11.3 Storing Logsumexp for Backward

```python
m_i += tl.math.log(l_i)
```

After the forward pass, `m_i` is converted to the full logsumexp:

$$
\text{LSE}_i = m_i + \log(l_i) = \log\!\left(\sum_j \exp(s_{ij})\right)
$$

This is stored in tensor `M` and used during backward to **recompute** the attention probabilities:

```python
# In backward kernels:
P_block = tl.math.exp(QK_block - M_block)    # M_block contains LSE
```

This recomputation is exact: `exp(s_{ij} - LSE_i) = softmax(s)_{ij}`.

### 11.4 Mixed Precision Strategy

```
Computation  │  Precision  │  Reason
─────────────┼─────────────┼──────────────────────────────────
Q, K, V load │  float16    │  Matches input dtype, saves bandwidth
QK matmul    │  float16→32 │  Tensor Cores input f16, accumulate f32
m_i, l_i     │  float32    │  Running statistics need full precision
exp()        │  float32    │  Avoid overflow/underflow
P_block      │  float32→16 │  Computed in f32, cast to f16 for next matmul
PV matmul    │  float16→32 │  Tensor Cores again
O_block      │  float32    │  Accumulator in full precision
O output     │  float16    │  Cast back for storage
```

---

## 12. Kernel Scheduling and Parallelism

### 12.1 GPU Occupancy

**Occupancy** = (active warps per SM) / (max warps per SM). Higher occupancy generally means better latency hiding.

For an A100 GPU:
- Max warps per SM: 64
- Max thread blocks per SM: 32
- Shared memory per SM: 192 KB

With `num_warps=4` (128 threads per program):
- Each program uses 1 thread block with 4 warps
- SRAM per program: ~32 KB
- Max programs per SM: min(192/32, 64/4, 32) = min(6, 16, 32) = **6 programs per SM**
- Active warps: 6 × 4 = 24 out of 64 → **37.5% occupancy**

With `num_warps=2` (64 threads per program):
- SRAM per program: ~32 KB (same)
- Max programs per SM: min(6, 32, 32) = **6 programs per SM**
- Active warps: 6 × 2 = 12 out of 64 → **18.75% occupancy**

Lower occupancy with `num_warps=2` but each warp does more work. Autotuning determines which is better.

### 12.2 Parallelism Dimensions

```
Level 1: SM-level parallelism
  Programs are distributed across SMs (108 SMs on A100)
  4,096 programs / 6 per SM ≈ 683 waves (fully saturates all SMs)

Level 2: Warp-level parallelism (within a program)
  4 warps execute concurrently within one program
  Warps collaboratively compute the matrix multiplications

Level 3: Instruction-level parallelism (within a warp)
  Software pipelining (num_stages) overlaps:
    - Memory loads for block N+1
    - Computation on block N
    - Memory loads for block N+2 (if stages > 2)

Level 4: Thread-level parallelism (within a warp)
  32 threads in a warp execute in SIMT fashion
  Each thread processes a subset of the tile elements
```

### 12.3 Load Balancing

All programs do approximately the **same amount of work**, except for causal attention where:

- Programs with small `block_index_q` process fewer K/V blocks (only below diagonal).
- Programs with large `block_index_q` process more K/V blocks.

```
Work per program (causal):

block_index_q:  0     1     2     3    ...   31
KV iterations:  1     2     3     4    ...   32

This creates load imbalance — first programs finish quickly, last ones take longest.
The GPU scheduler handles this by starting new programs on freed SMs.
```

---

## 13. Full Dataflow Walkthrough

### 13.1 Setup

```
Parameters:
  B=1, H=1, N=8, D=4, BLOCK_Q=4, BLOCK_KV=4
  softmax_scale = 1/√4 = 0.5

Q (8×4):                    K (8×4):                    V (8×4):
┌──────────────────┐       ┌──────────────────┐       ┌──────────────────┐
│ 0.1  0.2  0.3  0.4│       │ 0.5  0.6  0.7  0.8│       │ 0.9  1.0  1.1  1.2│
│ 0.2  0.3  0.4  0.5│       │ 0.6  0.7  0.8  0.9│       │ 1.0  1.1  1.2  1.3│
│ 0.3  0.4  0.5  0.6│       │ 0.7  0.8  0.9  1.0│       │ 1.1  1.2  1.3  1.4│
│ 0.4  0.5  0.6  0.7│       │ 0.8  0.9  1.0  1.1│       │ 1.2  1.3  1.4  1.5│
├──────────────────┤       ├──────────────────┤       ├──────────────────┤
│ 0.5  0.6  0.7  0.8│       │ 0.9  1.0  1.1  1.2│       │ 1.3  1.4  1.5  1.6│
│ 0.6  0.7  0.8  0.9│       │ 1.0  1.1  1.2  1.3│       │ 1.4  1.5  1.6  1.7│
│ 0.7  0.8  0.9  1.0│       │ 1.1  1.2  1.3  1.4│       │ 1.5  1.6  1.7  1.8│
│ 0.8  0.9  1.0  1.1│       │ 1.2  1.3  1.4  1.5│       │ 1.6  1.7  1.8  1.9│
└──────────────────┘       └──────────────────┘       └──────────────────┘
```

### 13.2 Grid Launch

```
grid = (ceil(8/4), 1*1, 1) = (2, 1, 1)

Program 0: block_index_q=0, processes Q rows [0,1,2,3]
Program 1: block_index_q=1, processes Q rows [4,5,6,7]
```

### 13.3 Program 0 Execution (Non-Causal, STAGE=1)

#### Initialization

```
Q_block = Q[0:4, :]       (4×4 tile, loaded into SRAM, stays there)
m_i = [-inf, -inf, -inf, -inf]
l_i = [1.0, 1.0, 1.0, 1.0]
O_block = zeros(4, 4)
```

#### Iteration 0: KV block [0:4]

```
Step 1: Load K and V blocks
  K_block = K^T[:, 0:4]   (4×4 tile, K transposed)
  V_block = V[0:4, :]     (4×4 tile)

Step 2: Compute attention scores
  QK_block = Q_block @ K_block    (4×4) @ (4×4) = (4×4)

  QK_block ≈:
  ┌─────────────────────────────────┐
  │ q0·k0  q0·k1  q0·k2  q0·k3    │
  │ q1·k0  q1·k1  q1·k2  q1·k3    │
  │ q2·k0  q2·k1  q2·k2  q2·k3    │
  │ q3·k0  q3·k1  q3·k2  q3·k3    │
  └─────────────────────────────────┘

Step 3: Online softmax update
  row_max = max(QK_block, dim=1) * scale
  m_ij = max(m_i, row_max) = row_max    (since m_i = -inf)

  QK_block = QK_block * scale - m_ij[:, None]    (shift for stability)
  P_block = exp(QK_block)                         (un-normalized probs)
  l_ij = sum(P_block, dim=1)                      (row sums)

  alpha = exp(m_i - m_ij) = exp(-inf - m_ij) = [0, 0, 0, 0]
  l_i = l_i * alpha + l_ij = l_ij                (first iteration)

Step 4: Accumulate output
  O_block = O_block * alpha[:, None] + P_block @ V_block
          = 0 + P_block @ V_block
          = P_block @ V_block                     (4×4) @ (4×4) = (4×4)
  m_i = m_ij
```

#### Iteration 1: KV block [4:8]

```
Step 1: Load next K and V blocks
  K_block = K^T[:, 4:8]
  V_block = V[4:8, :]

Step 2: QK_block = Q_block @ K_block

Step 3: Online softmax update
  row_max_new = max(QK_block, dim=1) * scale
  m_ij = max(m_i, row_max_new)    ← may or may not update

  alpha = exp(m_i_old - m_ij)     ← correction factor

  If new max > old max:
    alpha < 1 → scales down all previous contributions ✓
  If new max ≤ old max:
    alpha = 1 → no change to previous contributions ✓

  l_i = l_i * alpha + l_ij       ← accumulate denominator

Step 4:
  O_block = O_block * alpha[:, None] + P_block @ V_block
  m_i = m_ij
```

#### Epilogue

```
After all iterations:
  m_i += log(l_i)               ← convert to logsumexp
  O_block = O_block / l_i[:, None]   ← normalize

  Store m_i → M[0, 0, 0:4]     ← logsumexp for backward
  Store O_block → O[0, 0, 0:4, :]   ← final output
```

### 13.4 Program 1 Execution

Same process but for Q rows [4:8]. Executes **in parallel** with Program 0.

### 13.5 Causal Variant

If causal, Program 0 (`block_index_q=0`) only processes KV block [0:4] (diagonal block with mask):

```
STAGE 1 (left of diagonal): lo=0, hi=0 → no iterations
STAGE 2 (diagonal block):   lo=0, hi=4 → 1 iteration with mask:

  mask = [[1,0,0,0],
          [1,1,0,0],
          [1,1,1,0],
          [1,1,1,1]]

  QK_block = QK_block * scale + where(mask, 0, -1e6)
```

Program 1 (`block_index_q=1`) processes:
- STAGE 1: KV block [0:4] (fully below diagonal, no mask)
- STAGE 2: KV block [4:8] (diagonal block with mask)

---

## 14. End-to-End Execution Timeline

### 14.1 Full Runtime Pipeline

```
Time ─────────────────────────────────────────────────────────────────────→

Phase 1: PyTorch Setup (~microseconds)
├── Allocate output tensor O = torch.empty_like(Q)
├── Allocate logsumexp tensor M
├── Compute grid dimensions
└── Prepare kernel arguments

Phase 2: Forward Kernel Launch (~nanoseconds for launch, ~milliseconds for execution)
├── Triton compiler checks cache for compiled kernel
├── (First run: compile + autotune → benchmarks 24 configs → ~seconds)
├── Submit kernel to GPU command queue
└── GPU executes:
    │
    │  ┌──── SM 0 ────────────────────────────────────┐
    │  │ Program (block_q=0, batch_head=0)             │
    │  │  ├─ Load Q_block[0:128] from HBM → SRAM      │
    │  │  ├─ Loop over 32 KV blocks:                   │
    │  │  │   ├─ Load K_block from HBM → SRAM          │
    │  │  │   ├─ Load V_block from HBM → SRAM          │
    │  │  │   ├─ QK = Q @ K^T  (Tensor Core)           │
    │  │  │   ├─ Online softmax update (ALU)            │
    │  │  │   ├─ O += P @ V    (Tensor Core)            │
    │  │  │   └─ Advance pointers                       │
    │  │  ├─ Normalize O_block                          │
    │  │  ├─ Write O_block to HBM                       │
    │  │  └─ Write m_i to HBM                           │
    │  └──────────────────────────────────────────────┘
    │
    │  ┌──── SM 1 ────────────────────────────────────┐
    │  │ Program (block_q=0, batch_head=1)             │
    │  │  └─ (same as above, different head)            │
    │  └──────────────────────────────────────────────┘
    │
    │  ... (4,096 programs across 108 SMs) ...
    │
    └── All programs complete → cudaStreamSynchronize

Phase 3: PyTorch saves for backward
├── ctx.save_for_backward(Q, K, V, O, M)
└── Return O to user

════════════════════════════════════════════════════════════════

Phase 4: Backward - triggered by loss.backward()
│
├── Phase 4a: Preprocess Kernel
│   ├── Grid: (32, 128) = 4,096 programs
│   ├── Each program: D[block] = rowsum(O[block] ⊙ dO[block])
│   └── Barrier (implicit: next kernel launch waits)
│
├── Phase 4b: dK/dV Kernel
│   ├── Grid: (32, 1, 128) = 4,096 programs
│   ├── Each program:
│   │   ├── Fix KV block (128 rows), keep in SRAM
│   │   ├── Loop over all Q blocks (32 iterations of 32 rows each):
│   │   │   ├── Recompute P from Q, K, M
│   │   │   ├── dV += P^T @ dO
│   │   │   ├── dS = P * (dP - D)
│   │   │   └── dK += scale * dS^T @ Q
│   │   ├── Write dK block to HBM
│   │   └── Write dV block to HBM
│   └── Barrier
│
├── Phase 4c: dQ Kernel
│   ├── Grid: (32, 1, 128) = 4,096 programs
│   ├── Each program:
│   │   ├── Fix Q block (128 rows), keep in SRAM
│   │   ├── Loop over all KV blocks (128 iterations of 32 rows each):
│   │   │   ├── Recompute P from Q, K, M
│   │   │   ├── dS = P * (dP - D)
│   │   │   └── dQ += scale * dS @ K
│   │   └── Write dQ block to HBM
│   └── Barrier
│
└── Return dQ, dK, dV
```

### 14.2 Timing Breakdown (Approximate for B=8, H=16, N=4096, D=64 on A100)

```
Component              │  Time (approx)  │  Bottleneck
───────────────────────┼─────────────────┼────────────────────
Forward kernel         │  ~2-5 ms        │  HBM bandwidth
Backward preprocess    │  ~0.1-0.3 ms    │  HBM bandwidth
Backward dK/dV         │  ~3-7 ms        │  Compute + HBM
Backward dQ            │  ~3-7 ms        │  Compute + HBM
───────────────────────┼─────────────────┼────────────────────
Total                  │  ~8-19 ms       │

Naive attention:       │  ~30-60 ms      │  HBM bandwidth
                       │  + OOM risk     │  for N > 8K
```

---

## 15. Final Summary

### 15.1 What This Implements

This code is a **complete FlashAttention implementation** in Triton, providing:

- **Forward pass**: Tiled, fused attention with online softmax
- **Backward pass**: Gradient computation via recomputation (no stored attention matrix)
- **Causal masking**: Efficient stage-based masking that avoids unnecessary computation
- **Autotuning**: Automatic selection of optimal tile sizes and GPU parameters

### 15.2 GPU Optimizations Used

| Optimization | Mechanism | Benefit |
|---|---|---|
| **Tiling** | Process attention in SRAM-sized blocks | Avoids N² HBM traffic |
| **Kernel fusion** | QK, softmax, PV all in one kernel | Eliminates intermediate HBM writes |
| **Online softmax** | Streaming max/sum with correction | Enables tiled softmax without materializing full row |
| **SRAM reuse** | Q block loaded once, reused N/BLOCK times | Reduces HBM reads by ~64× |
| **Mixed precision** | float16 for matmul, float32 for accumulation | Leverages Tensor Cores while maintaining accuracy |
| **Software pipelining** | `num_stages` overlaps loads with compute | Hides memory latency |
| **Recomputation** | P recomputed in backward from M (logsumexp) | Trades ~33% more FLOPs for ~16,000× less memory |
| **Causal optimization** | Skip fully-masked blocks, only mask diagonal | Reduces causal overhead to O(N/BLOCK) blocks |
| **Autotuning** | Benchmark 24 configs per problem size | Adapts to specific GPU and problem |

### 15.3 How Triton Expresses GPU Kernels

Triton provides a **middle ground** between CUDA and PyTorch:

```
PyTorch:    High-level, automatic, no control over memory
               ↑
Triton:     Block-level programming, explicit memory management,
            automatic thread mapping and instruction scheduling
               ↑
CUDA:       Thread-level programming, manual everything
```

Key Triton abstractions used in this code:

- **`tl.program_id()`**: Maps work to GPU programs (≈ thread blocks)
- **`tl.make_block_ptr()`**: High-level 2D tile abstraction for memory access
- **`tl.load()` / `tl.store()`**: Explicit HBM ↔ SRAM data movement
- **`tl.dot()`**: Maps to Tensor Core matrix multiply
- **`tl.math.exp()`**: Vectorized math operations
- **`@triton.autotune`**: Automatic performance tuning

### 15.4 Why FlashAttention is Faster

```
┌─────────────────────────────────────────────────────────────────┐
│                    The Core Insight                               │
│                                                                   │
│  Naive attention is MEMORY-BOUND:                                │
│    GPU can compute 312 TFLOPS but only transfer 2 TB/s          │
│    Writing/reading N×N matrices wastes most of the GPU's time   │
│                                                                   │
│  FlashAttention makes attention COMPUTE-BOUND:                   │
│    By keeping data in fast SRAM and fusing operations,           │
│    the GPU spends its time on actual arithmetic                  │
│    instead of waiting for memory transfers                       │
│                                                                   │
│  Same math, less waiting → faster execution                      │
│  No N×N matrix → scales to long sequences                        │
└─────────────────────────────────────────────────────────────────┘
```

### 15.5 Key Equations Reference

**Forward:**
$$O = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d}}\right) V$$

**Online softmax (per tile $j$):**
$$m^{(j)} = \max(m^{(j-1)},\ \max(\mathbf{s}_j))$$
$$\alpha^{(j)} = e^{m^{(j-1)} - m^{(j)}}$$
$$\ell^{(j)} = \alpha^{(j)} \cdot \ell^{(j-1)} + \text{rowsum}(e^{\mathbf{s}_j - m^{(j)}})$$
$$\mathbf{O}^{(j)} = \alpha^{(j)} \cdot \mathbf{O}^{(j-1)} + e^{\mathbf{s}_j - m^{(j)}} \cdot V_j$$

**Final normalization:**
$$\mathbf{O}_{\text{final}} = \mathbf{O}^{(\text{last})} / \ell^{(\text{last})}$$

**Backward:**
$$D_i = \sum_j O_{ij} \cdot dO_{ij}$$
$$dS = P \odot (dO \cdot V^T - D)$$
$$dQ = s \cdot dS \cdot K, \quad dK = s \cdot dS^T \cdot Q, \quad dV = P^T \cdot dO$$

---

> **Document Version**: 1.0
> **Implementation**: Triton FlashAttention with forward + backward pass
> **Triton Version**: Compatible with Triton 2.x+


