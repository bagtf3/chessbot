# Neural Network

## Board Encoding (`xc0-bpa`)

Positions are encoded entirely in C++ (`pyfastchess`) from the perspective of the side to move (STM-as-white). Black positions are flipped vertically (`sq ^ 56`) so the model always sees its own pieces as the "white" side.

The active encoding is **`xc0-bpa`** (bit planes + attack counts), stored as a flat `uint8` vector of length **1,349** per position:

- **6 history frames** (current position + 5 prior plies, oldest padded if the game is younger), all frozen to the current STM orientation so squares stay spatially aligned across time.
- **Per-square bit planes & attack counts**: piece presence planes for both sides across history plus explicit per-square attack counts (STM and opponent), giving the stem direct tactical sightlines before the first conv runs.
- **Per-frame repetition flags & metadata scalars**: repetition indicators, castling rights, side to move, and halfmove clock.

Earlier token-index encodings (`xc0h`, 393 int64 tokens) are retired; `xc0-bpa` replaced them across pretraining, selfplay, and TensorRT inference.

## `m137_4g10t_d256s` Architecture

The active model is **`m137_4g10t_d256s`** (built by `build_pt_m137_franken` in `src/chessbot/model.py`): **27.6M parameters**, width `D = 256` expanding to `D2 = 512` at the head projection, trained in PyTorch under fp16 autocast with LayerNorm throughout (no BatchNorm, no global accumulator tokens, no SmartGate).

### Stem
A linear/pointwise projection maps the `xc0-bpa` per-square planes and metadata scalars into `[B, 256, 8, 8]`, with learned positional embeddings scaled by a learnable `pos_scale` added when flattening to the 64-square sequence.

### Conv Stack (4 End-Split Gated Blocks)
Four prenorm residual conv blocks operate on the 8×8 grid so local tactical geometry resolves before global attention:

- Each block is an **End-Split Gated Expandy Conv**: `LN → grouped 3×3 Conv (D → 2D) → PReLU → 1×1 Conv (2D → D) → grouped 3×3 Conv (D → 2D) → PReLU → 1×1 Conv (D → 2D)`, split into a linear update half `u` and a sigmoid gate half `g`, written back as `x + u * sigmoid(g)`.
- Every conv activation is a learnable per-channel `PReLU`, clamped to `[-0.5, 0.5]` in `project_params()` after every optimizer step.

### Transformer Trunk (10 SwiGLU + Smolgen Blocks)
Ten prenorm transformer blocks operate over the 64 square tokens (`[B, 64, 256]`):

- **Attention with Smolgen**: multi-head self-attention with a shared `Smolgen` attention-bias generator (`smol_gen`: `256 → 64×64`) producing dynamic position-dependent square-to-square attention biases at every layer.
- **Gated Attention**: each block gates its attention output with a learned per-token, per-channel sigmoid/linear gate.
- **SwiGLU Feed-Forward**: `down(SiLU(gate(n)) * up(n))` with dropout in training. The final trunk block widens the residual stream from `D = 256` to `D2 = 512` (`head_proj`).

### Value & Mate-Closeness Head (WDL + MCH)
A shared per-square MLP (`v_norm → v1 → v2 → v_out`) outputs **6 channels per square**:

- **3 WDL logits** + **1 WDL pooling gate** (sigmoid-weighted pool over the 64 squares + `v_bias` → 3-class STM-POV WDL softmax).
- **1 MCH (Mate-Closeness Head) logit** + **1 MCH pooling gate** (sigmoid-weighted pool over the 64 squares → scalar mate-closeness score in `[-1, 1]` via `tanh(2z)` at inference; training uses the pre-tanh logit `z` with fp32 BCE-with-logits).

MCH predicts signed proximity to a forced mate (`+1` for winning mate, `-1` for being mated, `0` for quiet positions) and feeds directly into C++ MCTS selection (`Q + mch`) and mate-scout gating.

### Policy Head
A residual MLP over the `512`-d square stream (`p_norm → p1 → p2`) splits into `256`-d **from** and **to** vectors per square:

- Both halves pass through parameter-free `LayerNorm` (`from_dot_norm`, `to_dot_norm`) so dot products are bounded to `±sqrt(256) = ±16` for fp16 stability.
- Move logits are the `64 × 64` from-to dot products plus per-piece promotion projections (`promo_from`, `promo_to` for Q/R/B underpromotions), gathered to the **1,858 sometimes-legal move slots** (`build_sometimes_legal_mask`).
- A learnable scalar `policy_scale` (clamped in `project_params()` to keep logits in `[±10, ±25]`) scales the gathered logits after the `bmm`.
- Policy training uses **masked policy cross-entropy** over legal moves only — SmartGate was retired once masking moved directly into the loss and C++ `build_priors`.

## ONNX Runtime + TensorRT Inference

Inference runs through ONNX Runtime with the TensorRT execution provider (`src/chessbot/infer_ort_trt.py`, backend `ort_trt`).

After each retrain (or model swap), `prepare_trt()` exports `models/player.pt` to ONNX (`enc_in: [B, 1349]` `uint8`) with three outputs: `(policy_logits [B, 1858], wdl [B, 3], mch [B, 1])`. Compiled fp16 TensorRT engines are cached on disk keyed by the ONNX SHA256 prefix so restarts load immediately without recompiling.

During selfplay, a shared **`xc0_server`** process (`infer_server.py`) hosts the TRT sessions and serves batched GPU inference to all `xc0` worker processes over IPC pipes, avoiding per-worker CUDA context duplication on an 8 GB GPU.

A separate distilled Leela TRT backend (`lc0_server.py`) serves teacher probes and `vs_leela` games over the same architecture — see [Selfplay Suite](training_pipeline.md) and [Rescoring & Retraining](evaluation_pipeline.md).
