# FAQ

## What is Xerces?

Xerces is an open-source chess engine built around Monte Carlo Tree Search and a custom-trained neural network. It is a personal project, built and trained on a single consumer GPU (RTX 2080, i9-9700K) by one person (so far).

---

## Is Xerces an Lc0 clone or fork?

No, I wrote the C++ and python myself from scratch. Interestingly though, the `chess-library` backend was provided by Disservin, the lead developer of Stockfish.

---

## Why build this instead of just using Stockfish or LC0?

I've been interested in chess and chess engines for a long time and the best way for me to see how
things work is to build it myself. It's also fun to be able to experiment with new ideas on my own project.

---

## How strong is it?

The latest `m137_4g10t_d256s` generation (`27.6M` params, `xc0-bpa` + MCH, pretrained with WSD + Muon + SWA) already crosses **~3420+ Elo** in paired validation against Stockfish 17 at depth 15 (`0.582` score across 256 paired UHO games) — even before decay lock-in and selfplay RL.

---

## How does it do against Stockfish?

Xerces is validated against Stockfish on a depth ladder in paired games from UHO openings (each position played as both colors, 256 games per batch, `validation_config.yaml` with 2,000+ sims and zero exploration noise). The current `m137_4g10t_d256s` model beats Stockfish 17 at depth 15 (`0.582`, 85W / 128D / 43L) out of pretraining and advances toward depth 16+.

---

## Why train on a single GPU instead of cloud compute?

That's intentional. Part of the appeal of the project is the constraint — figuring out how much strength you can get out of a limited hardware budget is more interesting than throwing resources at the problem. The design decisions throughout the stack (efficient board encoding, aggressive caching, adaptive early stopping, prior fudging) all exist because compute is tight.

---

## Do you use history planes?

Yes, as of the current primary architecture. Xerces started from the opposite hypothesis — that AlphaZero-style history planes are largely cargo cult, with the model learning to ignore most of them. That was tested head-to-head against a history-aware encoding, and stacking a short window of prior positions turned out to earn its keep, so it's now the primary encoding rather than a side experiment. The current scheme stacks the current position plus 5 prior frames (6 total), each in the same token-per-square style as the base encoding, alongside a per-frame repetition flag and a few metadata scalars (castling rights, side to move, halfmove clock). It's a lighter touch than the classic 8-ply AZ history stack — full board planes per frame — while still giving the model direct access to recent piece trajectories and repetitions instead of relying solely on the search tree for that signal.

---

## What's different about the board encoding?

Xerces uses **`xc0-bpa`** (bit planes + attack counts, `uint8[1349]`), built in C++ (`pyfastchess`) always from the side-to-move's perspective (black positions flipped via `sq ^ 56` so the model always plays as "white"):

- Stacks 6 history frames (current position + 5 prior plies), all frozen to the current STM orientation so trajectories stay spatially aligned.
- Includes explicit per-square attack counts for both sides alongside the piece planes, repetition flags, castling rights, side to move, and halfmove clock.

---

## How fast does it run?

On the RTX 2080, the `27.6M` parameter `m137_4g10t_d256s` network is served in fp16 through a shared ONNX Runtime + TensorRT server (`xc0_server`). With the C++ `MCTSForest` batching `xc0-bpa` leaf encoding, `FlatCache` priors caching, `MateTT` sticky-bound short-circuits, and `SFServer` managing Stockfish engines, validation sustains ~40,000–47,000 leaves per second across 3 workers and selfplay runs ~750–950 games per hour.

---

## Can I play against Xerces?

---

## Why the name Xerces?

Mostly because I think its cool!

---

## What's next for the project?
More selfplay. I think the `better data -> better search -> better model -> better data` loop is still progressing (slowly). Beyond that, the rescoring pipeline continues to be tuned as the model improves.

---

## What's the biggest thing you've learned building this?

1. Confidently wrong priors are much much worse than noisy but useful priors.
2. Managing side-to-move (STM) perspective flipping is the hardest part of the whole project.
3. Stockfish and Leela are hard to beat.

---
