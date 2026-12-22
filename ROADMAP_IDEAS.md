# Roadmap: Ideas

Less formed thoughts that are interesting but not on the agenda.

## Board-less nodes: DONE

Built in pyfastchess (`sticky_bounds`): one walk board per tree, nodes hold
no board, and each NN leaf's history tokens are written during its descent.
Tree CPU -19%, leaves/s +23%, node size -55% in the bench, with search
output byte-identical.

## Controller as an oracle, with non-blocking check-ins

- The controller owns each search's causal state; trees send check-in
  features as requests and read results when they need them.
- A check-in blocks only if its result could stop the search; otherwise the
  tree keeps searching and polls later.
- Run the controller on its own C++ thread so the queue drains while the
  worker waits on GPU inference.
- Costs: request queue, per-tree in-order application, a worker thread,
  cancelling on game end; the model would need per-search `shared_ptr`
  ownership to be reload-safe.

## Lc0Server and a vs_leela game mode: DONE

`lc0_server.py`: one process owns the lc0 model and cache and serves
search requests on a priority queue (vs_leela moves) and a normal queue
(blunder fixes, teacher probes), with a park throttle that batches
priority searches. `vs_leela` is a game type played like vs_stockfish.


## Dynamic game generation from recent games

- Look at recent games (e.g. the last 10k) and generate games that maximize
  learning: contested lines, under-explored lines, and lines where policy or
  value was miscalibrated.
