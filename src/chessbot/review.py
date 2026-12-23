import os, json, gzip, pathlib, time, asyncio, concurrent.futures
import pickle

# the retained list would otherwise grow for the life of the process; the
# counters carry the whole-run view, this is only for the last-50 line
RECENT_GAMES_CAP = 20000
# lc0 log smoothing: EMA span and max window, in lc0 logs, and the vs_leela
# move-time EMAs' starting values (s), looper side and lc0 server side
LC0_LOG_SPAN = 5
LC0_MOVE_EMA_SEED = 1.5
LC0_SRV_EMA_SEED = 1.0
# scout log smoothing over prints: span and starting values for mates found
# and calls per print, and us per call
SCOUT_LOG_SPAN = 8
SCOUT_FOUND_EMA_SEED = 283.0
SCOUT_CALLS_EMA_SEED = 30000.0
SCOUT_US_EMA_SEED = 38.0

# per-window counts, as opposed to the rates and gauges alongside them in the
# telemetry dict. Only these get scaled onto the print's span.
COUNTER_KEYS = (
    "n_groups", "s_collected", "s_fast", "s_terminals", "s_cached",
    "s_cached_clean", "s_leaves_clean",
    "s_fast_stops", "s_short", "s_mbs2", "s_mbs4", "s_mbs8", "s_mbs16", "s_blocked", "s_puct", "s_must_visit",
    "s_skipped", "s_pruned", "s_penalty", "s_depth", "s_sharp", "s_scout",
    "s_scout_found", "s_scout_us", "s_scout_nodes", "s_scout_depth",
    "s_scout_hit_ply", "n_preds",
)
from collections import defaultdict, deque

import io

import chess, chess.svg
from IPython.display import SVG, display, clear_output
import chess.engine
from PIL import Image

import pandas as pd
pd.set_option('display.width', None)
pd.set_option('display.max_columns', None)
import numpy as np

from chessbot import SF_LOC, console
from chessbot.engines import lc0_analyze
from chessbot.game_utils import reconcile_game_boards
from chessbot.layout import LineageLayout, read_pkl_zst
from chessbot.utils import (
    print_summary_from_stats, accumulate_game_stats,
    compact_count, compact_span, LOG_WIDTH, ema_step,
)
from chessbot.utils import (
    score_cp_stm_pov, score_cp_white_pov, score_clipped, rnd, scalar_to_wdl,
    calc_entropy, kl_divergence, load_json, save_pickle_atomic,
)


ANALYZE_PKL = "analyze_results_combined.pkl"
VISUALS_DIR = r"D:\Data\chessbot_data\visuals"

# default analysis params
DEPTH = 12
EQUIV_RANGE = 30


class GameViewer:
    def __init__(self, log_path, sf_df=None):
        self.path = pathlib.Path(log_path)
        if not self.path.exists():
            raise FileNotFoundError(f"log file not found: {self.path}")

        suffix = self.path.suffix.lower()
        name = self.path.name.lower()
        if suffix == ".json":
            with open(self.path, "r", encoding="utf-8") as f:
                self.log = json.load(f)
        elif name.endswith(".pkl.zst"):
            self.log = read_pkl_zst(str(self.path))
        elif name.endswith(".pkl.gz"):
            with gzip.open(self.path, "rb") as f:
                self.log = pickle.load(f)
        elif suffix in (".pkl", ".pickle"):
            with open(self.path, "rb") as f:
                self.log = pickle.load(f)
        else:
            raise Exception("log_path must be json, pkl, pkl.gz, or pkl.zst")

        self.log = GameViewer._normalize(self.log)
        self.init_from_log(self.log, sf_df)

    @staticmethod
    def _normalize(log):
        """Convert migrated {header, plies} format to the flat format GameViewer expects."""
        if 'header' not in log or 'plies' not in log:
            return log
        header = log['header']
        plies = log['plies']
        moves_played = [p['move_played'] for p in plies]
        tree_search_data = {
            str(i): {
                'best_wdl':          p.get('best_wdl'),
                'selection_method':  p.get('sel_method'),
                'xc0_move':          p.get('xc0_move'),
                'stop_reason':       p.get('stop_reason'),
                'sims':              p.get('sims'),
                'time':              p.get('time'),
                'expert_move_time':  p.get('expert_move_time'),
                'avg_depth':         p.get('avg_depth'),
                'max_depth':         p.get('max_depth'),
                'children_visited':  p.get('children_visited'),
                'total_children':    p.get('total_children'),
                'candidate_moves':   p.get('candidate_moves', []),
                'pv':                p.get('pv', []),
                'pv_played':         p.get('pv_played'),
                'sf_value':          p.get('sf_value'),
                'sf_wdl':            p.get('sf_wdl'),
                'mate_distance':     p.get('mate_distance'),
                'played_mate_distance': p.get('played_mate_distance'),
                'mate_distance_source': p.get('mate_distance_source'),
                'xc0_move_mate_distance': p.get('xc0_move_mate_distance'),
                'xc0_mate_distance': p.get('xc0_mate_distance'),
                'xc0_played_mate_distance': p.get('xc0_played_mate_distance'),
            }
            for i, p in enumerate(plies)
        }
        flat = dict(header)
        flat['moves_played'] = moves_played
        flat['tree_search_data'] = tree_search_data
        flat['_plies'] = plies
        return flat

    @classmethod
    def from_record(cls, row, sf_df=None):
        """Viewer over an already-loaded log dict. No file behind it, so
        self.path is None."""
        v = cls.__new__(cls)
        v.path = None
        v.log = row
        v.init_from_log(row, sf_df)
        return v

    def init_from_log(self, log, sf_df=None):
        self.start_fen = log.get("start_fen")
        self.moves_uci = log.get("moves_played", [])
        self.tree_data = {int(k): v for k, v in log.get("tree_search_data", {}).items()}
        self.result = log.get("result")
        self.game_id = log.get("game_id")

        self.sf_rows = None
        self._sf_by_ply = {}  # maps ply index -> row index into self.sf_rows
    
        if sf_df is not None and self.game_id is not None:
            try:
                g = sf_df[sf_df["game_id"] == self.game_id].copy()
                if not g.empty:
                    g['move_num_int'] = g['move_num'].astype(int)
                    g = g.sort_values('move_num_int', kind="stable")
                    g = g.reset_index(drop=True)
                    self.sf_rows = g
                    self.align_sf_rows_to_json()
            except Exception:
                self.sf_rows = None
                self._sf_by_ply = {}

        self.reset()

    def warmed_boards(self):
        return reconcile_game_boards(
            self.start_fen, self.log.get('history_uci'), self.moves_uci,
        )

    def reset(self):
        self.board_ch, self.board = self.warmed_boards()
        self.ply = 0  # 0 = before first move

    def goto(self, ply):
        ply = max(0, min(ply, len(self.moves_uci)))
        self.board_ch, self.board = self.warmed_boards()
        for u in self.moves_uci[:ply]:
            self.board.push_uci(u)
            self.board_ch.push(chess.Move.from_uci(u))
        self.ply = ply
        return self
    
    def turn(self):
        return self.board.white_to_move()
    
    def sf_row_for_ply(self, ply):
        if (not self._sf_by_ply) or (self.sf_rows is None):
            return None
        idx = self._sf_by_ply.get(ply)
        if idx is None:
            return None
        return self.sf_rows.iloc[idx]

    def run_stockfish_topk(self, depth=16, k=3):
        """
        Return list[(uci, san, cp_white_pov, pv)] for top-k moves.
        """
        out = []
        limit = chess.engine.Limit(depth=depth, time=10.0)
        with chess.engine.SimpleEngine.popen_uci(SF_LOC) as eng:
            sf_board = self.board_ch.copy()
            infos = eng.analyse(sf_board, limit=limit, multipv=k)
            if not isinstance(infos, list):
                infos = [infos]
            for info in infos:
                pv = info.get("pv", [])
                move_uci = pv[0].uci() if pv else None
                san = None
                if move_uci:
                    san = self.board.san(move_uci)
                score_obj = info.get("score")
                cp = None
                if score_obj is not None:
                    cp = score_clipped(score_obj.white())
                out.append((move_uci, san, cp, pv))
        return out

    def pv_to_san(self, pv, max_moves=5):
        """Convert a list of chess.Move to a readable SAN string (up to max_moves plies)."""
        board = chess.Board(self.board.fen())
        parts = []
        for i, move in enumerate(pv[:max_moves]):
            if board.turn == chess.WHITE:
                parts.append(f"{board.fullmove_number}.")
            elif i == 0:
                parts.append(f"{board.fullmove_number}...")
            parts.append(board.san(move))
            board.push(move)
        return " ".join(parts)
    
    def show_sf_overlay(self, token="sf"):
        """
        Modes:
          sf / sf<N>          - top-3 at depth N (default 16)
          sf <move> <depth>   - analyze specific move (UCI or SAN) at given depth
        """
        parts = token.split()
        depth = 16
        move_str = None

        # extract depth from "sfNN" prefix or from a numeric part
        try:
            if len(parts[0]) > 2:
                depth = int(parts[0][2:])
        except (ValueError, IndexError):
            pass
        for part in parts[1:]:
            try:
                depth = int(part)
            except ValueError:
                move_str = part

        if move_str is not None:
            # resolve move_str as UCI or SAN against current legal moves
            sf_board = self.board_ch.copy()
            root_move = None
            try:
                m = chess.Move.from_uci(move_str)
                if m in sf_board.legal_moves:
                    root_move = m
            except ValueError:
                pass
            if root_move is None:
                try:
                    root_move = sf_board.parse_san(move_str)
                except ValueError:
                    pass
            if root_move is None:
                print(f"Not a valid move in this position: {move_str}")
                return

            san = sf_board.san(root_move)
            sign = 1 if self.turn() else -1
            print(f"Running Stockfish (depth={depth}, time cap=10s, move={san})...")
            limit = chess.engine.Limit(depth=depth, time=10.0)
            with chess.engine.SimpleEngine.popen_uci(SF_LOC) as eng:
                info = eng.analyse(sf_board, limit=limit,
                                   root_moves=[root_move],
                                   info=chess.engine.INFO_ALL)
            score_obj = info.get("score")
            cp_stm = None
            if score_obj is not None:
                cp_w = score_clipped(score_obj.white())
                cp_stm = None if cp_w is None else int(cp_w * sign)
            cp_str = "mate" if cp_stm is None else str(cp_stm)
            pv = info.get("pv", [])
            print(f"  {san:<6}  cp={cp_str}")
            if pv:
                print(f"  {self.pv_to_san(pv)}")
            return

        print(f"Running Stockfish (depth={depth}, time cap=10s, multipv=3)...")
        topk = self.run_stockfish_topk(depth=depth, k=3)
        if not topk:
            print("No SF info (maybe engine failed).")
            return

        sign = 1 if self.turn() else -1
        print("SF top moves (STM-POV cp):")
        top_ucis = set()
        for i, (uci, san, cp, pv) in enumerate(topk, start=1):
            cp_stm = None if cp is None else int(cp * sign)
            cp_str = "mate" if cp_stm is None else str(cp_stm)
            print(f"  #{i}. {san:<6}  cp={cp_str}")
            if pv:
                print(f"      {self.pv_to_san(pv)}")
            if uci:
                top_ucis.add(uci)

        if self.ply < len(self.moves_uci):
            upcoming_uci = self.moves_uci[self.ply]
            upcoming_san = self.board.san(upcoming_uci)
            if upcoming_uci not in top_ucis:
                print(f"\nPlayed move {upcoming_san} not in SF top-3; computing cp...")
                limit = chess.engine.Limit(depth=depth, time=10.0)
                with chess.engine.SimpleEngine.popen_uci(SF_LOC) as eng:
                    sf_board = self.board_ch.copy()
                    info = eng.analyse(
                        sf_board, limit=limit,
                        root_moves=[chess.Move.from_uci(upcoming_uci)],
                        info=chess.engine.INFO_ALL
                    )
                score_obj = info.get("score")
                if score_obj is None:
                    print("  played move eval not available")
                else:
                    cp = score_clipped(score_obj.white())
                    print(f"  {upcoming_san:<6}  cp={int(cp * sign)}")
                pv = info.get("pv", [])
                if pv:
                    print(f"      {self.pv_to_san(pv)}")
            else:
                print(f"\nPlayed move {upcoming_san} is in SF top-3.")

    def run_lc0_topk(self, nodes=4000, k=5, engine_cfg=None):
        """Return top-k rows from lc0 (sorted by N) for the current position."""
        sf_board = self.board_ch.copy()
        rows = lc0_analyze(sf_board, nodes=nodes, engine_cfg=engine_cfg)
        return rows[:k]

    def show_lc0_overlay(self, token="lc0"):
        """Parse 'lc0' or 'lc0 N' and print lc0 top-5 vs xc0 comparison."""
        nodes = 4000
        parts = token.split()
        if len(parts) >= 2:
            try:
                nodes = int(parts[1])
            except ValueError:
                pass

        print(f"Running lc0 ({nodes} nodes)...")
        sf_board = self.board_ch.copy()
        try:
            all_rows = lc0_analyze(sf_board, nodes=nodes)
        except (chess.engine.EngineError, asyncio.CancelledError,
                asyncio.TimeoutError, concurrent.futures.CancelledError) as e:
            print(f"lc0 analysis failed: {e!r}")
            print("lc0 process likely crashed on startup (CUDA/driver "
                  "mismatch or GPU busy) -- run scripts/tools or check "
                  "lc0 stderr directly to confirm")
            return
        if not all_rows:
            print("No lc0 data returned.")
            return

        # lc0 reports castling in Chess960 UCI (e.g. e8h8 = king captures rook).
        # Normalize to standard king-destination UCI so san() and xc0 lookup work.
        castle_norm = {"e1h1": "e1g1", "e1a1": "e1c1", "e8h8": "e8g8", "e8a8": "e8c8"}
        for r in all_rows:
            r["move"] = castle_norm.get(r["move"], r["move"])

        # xc0 candidate lookup: uci -> candidate dict
        node, _, _ = self.node_who_chosen()
        cands = (node.get("candidate_moves") or []) if node else []
        xc0_map = {c["uci"]: c for c in cands}

        white_to_move = self.board.white_to_move()
        sign = 1 if white_to_move else -1

        # stats over all rows using the union of lc0 and xc0 moves
        all_ucis = list({r["move"] for r in all_rows} | set(xc0_map))
        lc0_visit_map = {r["move"]: r.get("N", 0) for r in all_rows}
        lc0_prior_map = {r["move"]: r.get("P_pct", 0.0) / 100.0 for r in all_rows}
        xc0_visit_map = {c["uci"]: c.get("visits", 0) for c in cands}
        xc0_prior_map = {c["uci"]: c.get("P", 0.0) for c in cands}

        lc0_vis_vec  = np.array([lc0_visit_map.get(u, 0)   for u in all_ucis],
                                dtype=np.float64)
        lc0_pri_vec  = np.array([lc0_prior_map.get(u, 0.0) for u in all_ucis],
                                dtype=np.float64)
        xc0_vis_vec  = np.array([xc0_visit_map.get(u, 0)   for u in all_ucis],
                                dtype=np.float64)
        xc0_pri_vec  = np.array([xc0_prior_map.get(u, 0.0) for u in all_ucis],
                                dtype=np.float64)

        lc0_ent_vis, lc0_pvis = self.compute_norm_entropy(lc0_vis_vec)
        lc0_ent_pri, lc0_ppri = self.compute_norm_entropy(lc0_pri_vec)
        xc0_ent_vis, xc0_pvis = self.compute_norm_entropy(xc0_vis_vec)
        xc0_ent_pri, xc0_ppri = self.compute_norm_entropy(xc0_pri_vec)
        lc0_kl_vp    = kl_divergence(lc0_vis_vec, lc0_pri_vec)
        kl_lpri_xpri = kl_divergence(lc0_pri_vec, xc0_pri_vec)
        kl_lvis_xvis = kl_divergence(lc0_vis_vec, xc0_vis_vec)

        hdr = (
            f"  {'SAN':<7}  {'N':>6}  {'P(lc0)':>7}  {'P(xc0)':>7}"
            f"  |  {'Q(lc0)':>7}  {'Q(xc0)':>7}  |  {'D':>5}"
        )
        sep = "  " + "-" * (len(hdr) - 2)
        to_move = "White" if white_to_move else "Black"
        print(f"\n  lc0 top moves ({nodes} nodes, {to_move} to move, Q=STM-pov):")
        print(hdr)
        print(sep)

        top_ucis = set()
        for r in all_rows[:5]:
            mv  = r["move"]
            san = self.board.san(mv)
            n     = r.get("N", 0)
            p_lc0 = r.get("P_pct", 0.0) / 100.0
            q_lc0 = r.get("Q", 0.0)
            d     = r.get("D", 0.0)

            xc0   = xc0_map.get(mv)
            p_xc0 = xc0["P"] if xc0 else float("nan")
            q_xc0 = xc0["Q"] * sign if xc0 else float("nan")

            print(
                f"  {san:<7}  {n:>6}  {p_lc0:>7.3f}  {p_xc0:>7.3f}"
                f"  |  {q_lc0:>+7.3f}  {q_xc0:>+7.3f}  |  {d:>5.3f}"
            )
            top_ucis.add(mv)

        print(sep)
        print(
            f"  {'ent (norm):':<16}  {'vis':>5}  {'pri':>5}  KL(vis||pri)"
        )
        print(
            f"  {'lc0':<16}  {lc0_ent_vis:>5.3f}  {lc0_ent_pri:>5.3f}"
            f"  {lc0_kl_vp:.3f}"
        )
        print(
            f"  {'cross KL:':<16}"
            f"  lc0_p||xc0_p={kl_lpri_xpri:.3f}"
            f"   lc0_v||xc0_v={kl_lvis_xvis:.3f}"
        )

        if self.ply < len(self.moves_uci):
            upcoming_uci = self.moves_uci[self.ply]
            upcoming_san = self.board.san(upcoming_uci)
            if upcoming_uci not in top_ucis:
                match = next((r for r in all_rows if r["move"] == upcoming_uci), None)
                if match:
                    q_lc0 = match.get("Q", 0.0)
                    n     = match.get("N", 0)
                    print(
                        f"\nPlayed {upcoming_san} not in top-5:"
                        f"  N={n}  Q(lc0)={q_lc0:+.3f}"
                    )
                else:
                    print(f"\nPlayed {upcoming_san} not visited by lc0.")
            else:
                print(f"\nPlayed {upcoming_san} is in lc0 top-5.")

    def align_sf_rows_to_json(self):
        self._sf_by_ply = {}
        if self.sf_rows is None:
            return
    
        seq = self.moves_uci or []
        j = 0  # cursor in JSON move list
        for ridx, r in self.sf_rows.iterrows():
            uci = r.get("played_move", "")
            if not uci:
                continue
    
            found = -1
            # requires the rows to be sorted by move_num correctly
            for k in range(j, len(seq)):
                if seq[k] == uci:
                    found = k
                    break
    
            if found >= 0:
                self._sf_by_ply[found] = ridx
                j = found + 1  # advance so next DF row maps to a later ply
            # else: no match; leave it unmapped (overlay will skip)
        
    def next(self):
        if self.ply < len(self.moves_uci):
            mv = self.moves_uci[self.ply]
            self.board.push_uci(mv)
            self.board_ch.push(chess.Move.from_uci(mv))
            self.ply += 1

    def prev(self):
        if self.ply > 0:
            self.ply -= 1
            self.board.unmake()
            self.board_ch.pop()
    
    def who_moved(self):
        mover = "White" if self.turn() else "Black"
        
        vs_stockfish = self.log.get("vs_stockfish", False)
        if not vs_stockfish:
            return f"{mover} (MCTS)"
        
        sf_color = self.log.get("stockfish_color", None)
        if sf_color is None:
            return f"{mover} (MCTS)"
        
        if (self.turn() and sf_color) or \
           (not self.turn() and not sf_color):
            return f"{mover} (stockfish)"
        return f"{mover} (MCTS)"

    def show_board(self, flipped=False):
        clear_output(wait=True)
        chess_board = chess.Board(self.board.fen())
        display(SVG(chess.svg.board(board=chess_board, flipped=flipped)))

    def to_gif(self, refresh=0.3, save_to=None, flipped=False):
        """Render the full game as an animated gif, one frame per ply."""
        if save_to is None:
            game_id = self.game_id or self.path.stem
            save_to = pathlib.Path(VISUALS_DIR) / f"{game_id}.gif"
        else:
            save_to = pathlib.Path(save_to)
        save_to.parent.mkdir(parents=True, exist_ok=True)

        import cairosvg

        board = chess.Board(self.start_fen) if self.start_fen else chess.Board()
        frames = []
        lastmove = None
        for i in range(len(self.moves_uci) + 1):
            svg_data = chess.svg.board(
                board=board, flipped=flipped, lastmove=lastmove,
            )
            png_bytes = cairosvg.svg2png(bytestring=svg_data.encode("utf-8"))
            frames.append(Image.open(io.BytesIO(png_bytes)).convert("RGB"))
            if i < len(self.moves_uci):
                move = chess.Move.from_uci(self.moves_uci[i])
                board.push(move)
                lastmove = move

        durations = [int(refresh * 1000)] * (len(frames) - 1) + [int(refresh * 3000)]
        frames[0].save(
            save_to, format="GIF", save_all=True, append_images=frames[1:],
            duration=durations, loop=0,
        )
        return save_to

    def node_who_chosen(self):
        """ conveniently return node, who move, what move was chosen """
        if self.ply >= len(self.moves_uci):
            return None, None, None

        chosen = self.moves_uci[self.ply]

        # very old games use the uci to index
        node = self.tree_data.get(chosen) or {}
        if not node:
            # try string
            node = self.tree_data.get(str(self.ply))
            
            # then int
        if not node:
            node = self.tree_data.get(self.ply)

        who = self.who_moved()

        return node, who, chosen        

    def show_pv(self, min_vis=1):
        """
        Print principal variation recorded in the tree data for the current ply,
        then the played line when the played move differs from Xerces's choice.
        Print all PV moves (subject to min_vis), marking with ' *' those moves
        that were actually played in the game at the corresponding ply.
        """
        if self.ply >= len(self.moves_uci):
            print("End of game.")
            return

        node, who, chosen = self.node_who_chosen()

        if not node:
            print("No PV available for this node.")
            return

        pv = node.get("pv") or []
        if not pv:
            print("No PV recorded.")
            return

        self.print_pv_block(pv, min_vis)
        pv_played = node.get("pv_played")
        if pv_played:
            print("\nplayed line:")
            self.print_pv_block(pv_played, min_vis)

    def print_pv_block(self, pv, min_vis):
        board_tmp = chess.Board(self.board.fen())
        sign = 1 if self.board.white_to_move() else -1
        rows = []
        for i, step in enumerate(pv):
            visits = int(step.get("visits", 0))
            if visits < min_vis:
                break
            uci = step.get("uci")
            if not uci:
                break

            idx = self.ply + i
            played = (idx < len(self.moves_uci) and self.moves_uci[idx] == uci)

            san = board_tmp.san(chess.Move.from_uci(uci))
            p = step.get("P", 0.0)
            q = step.get("Q", 0.0) * sign

            rows.append((i + 1, san, uci, visits, float(p), float(q), played))
            board_tmp.push_uci(uci)

        if not rows:
            print(f"No PV moves meet min_vis={min_vis}")
            return

        san_w = max(8, max(len(r[1]) for r in rows))
        uci_w = max(6, max(len(r[2]) for r in rows))

        to_move = "White" if sign > 0 else "Black"
        print(f"  (Q from {to_move}'s view, the side to move at this ply)")
        for no, san, uci, visits, p, q, played in rows:
            star = " *" if played else ""
            line = (f"{no:3d}. {san:<{san_w}}  uci={uci:<{uci_w}}  "
                    f"visits={visits:5d}  P={p:0.4f}  Q={q:+0.4f}{star}")
            print(line)

    def fpu_q(self, cands):
        """STM-POV Q that PUCT assigns an unvisited child: root Q, taken as
        the visit-weighted mean of child Q, minus fpu_reduction."""
        n = sum(c.get("visits", 0) for c in cands)
        if n == 0:
            return None
        sign = 1 if self.board.white_to_move() else -1
        q = sum(c.get("visits", 0) * c.get("Q", 0.0) for c in cands) / n
        return q * sign - self.log.get("fpu_reduction", 0.1)

    def print_header(self, show_rank=False):
        cols = [
            ("SAN", 7), ("N", 6), ("vs", 7),
            ("|", 1),
            ("Q", 7), ("Qe", 7), ("dS", 7), ("D", 6), ("MCH", 7),
            ("|", 1),
            ("P", 7), ("P_raw", 7), ("U", 7), ("PUCT", 8),
            ("|", 1),
            ("flags", 9),
        ]

        if show_rank:
            cols.append(("rank", 7))

        hdr_body = " ".join([f"{n:^{w}}" for n, w in cols])
        sep_body = " ".join(["-" * w if w > 1 else "|" for _, w in cols])

        indent = "  "
        hdr = indent + hdr_body
        sep = indent + sep_body

        full_width = len(hdr)

        print(indent + "-" * (full_width - len(indent)))
        print(hdr)
        print(sep)

    def print_row(
        self,
        c,
        mark=False,
        show_rank=False,
        rank_val=None,
        extra_flags=None,
        fpu_q=None,
    ):
        uci = c.get("uci", "")
        san = self.board.san(uci) if uci else "?"

        visits = c.get("visits", 0)
        visit_share = c.get("visit_share", 0.0)

        sign = 1 if self.board.white_to_move() else -1
        p = c.get("P", 0.0)
        p_raw_txt = f"{c['P_raw']:^7.3f}" if "P_raw" in c else f"{'':7}"
        u = c.get("U", 0.0)

        flags = []
        if mark:
            flags.append("<-SF")
        if extra_flags:
            flags += list(extra_flags)
        if c.get("is_terminal", False):
            flags.append("T")

        if visits > 0:
            q = c.get("Q", 0.0) * sign
            q_txt = f"{q:^+7.3f}"
            qema_txt = f"{c.get('Qema', 0.0) * sign:^+7.3f}"
            ds_txt = f"{c.get('Qdelta_sign', 0.0):^+7.3f}"
            draw_txt = f"{c.get('Q_draw', float('nan')):^6.3f}"
            if "mch" in c:
                mch_txt = f"{c['mch'] * sign:^+7.3f}"
                puct_txt = f"{q + c['mch'] * sign + u:^+8.3f}"
            elif "Qmm" in c:
                mch_txt = f"{c['Qmm'] * sign:^+7.3f}"
                puct_txt = f"{q + u:^+8.3f}"
            else:
                mch_txt = f"{'':7}"
                puct_txt = f"{q + u:^+8.3f}"
        else:
            q_txt = f"{fpu_q:^+7.3f}" if fpu_q is not None else f"{'':7}"
            qema_txt, ds_txt = f"{'':7}", f"{'':7}"
            draw_txt = f"{'':6}"
            mch_txt = f"{'':7}"
            puct_txt = (f"{fpu_q + u:^+8.3f}" if fpu_q is not None
                        else f"{'':8}")
            flags.append("FPU")

        flags_txt = ", ".join([f for f in flags if f])

        parts = [
            f"{san:<7}", f"{visits:^6}", f"{visit_share:^7.3f}",
            "|",
            q_txt, qema_txt, ds_txt, draw_txt, mch_txt,
            "|",
            f"{p:^7.3f}", p_raw_txt, f"{u:^+7.3f}", puct_txt,
            "|",
            f"{flags_txt:^9}",
        ]

        if show_rank:
            r = rank_val if rank_val is not None else ""
            parts.append(f"{r!s:<7}")

        print("  " + " ".join(parts))

    def show_moves(self, top_n=5):
        if self.ply >= len(self.moves_uci):
            print("End of game.")
            return

        node, who, chosen = self.node_who_chosen()

        try:
            chosen_san = self.board.san(chosen)
        except Exception:
            chosen_san = "?"

        print()
        print(f"Ply {self.ply+1}: {who} about to play {chosen_san}")
        print("=" * 60)

        if node is None:
            print("  (no candidate_moves in log)")
            return

        cands = node.get("candidate_moves") or []
        sims = node.get("sims", 0)
        t = node.get("time", 0.0)
        avg_d = node.get("avg_depth", 0.0)
        max_d = node.get("max_depth", 0)
        cv = node.get("children_visited", 0)
        tc = node.get("total_children", 0)
        stop = node.get("stop_reason") or "?"

        line = (
            f"  sims={sims}  stop={stop}  time={t:.2f}s  avg_depth={avg_d:.2f}  "
            f"max_depth={max_d} children visited={cv}/{tc}"
        )
        print(line)
        if "vscale_gate_q" not in self.log:
            print("  (log predates raw stats: Q, Qe, Qmm and PV Q are vscaled; "
                  "Best Q is raw)")
        print(f"  values are {'White' if self.turn() else 'Black'}'s view "
              f"(side to move); SF cp too")

        visits_list = [c.get("visits", 0) for c in cands]
        priors_list = [c.get("P", 0.0) for c in cands]
        raw_list = [c.get("P_raw", c.get("P", 0.0)) for c in cands]

        norm_vis, p_vis = self.compute_norm_entropy(visits_list)
        norm_pri, p_pri = self.compute_norm_entropy(priors_list)
        kl = kl_divergence(visits_list, raw_list)

        r_sf = self.sf_row_for_ply(self.ply)
        nn_wdl    = node.get('nn_wdl')
        nn_value  = node.get('nn_value')
        best_wdl  = node.get('best_wdl')
        sf_value  = node.get('sf_value')
        sf_wdl    = node.get('sf_wdl')
        is_white  = self.turn()
        sign      = 1 if is_white else -1

        is_sf_turn = ("stockfish" in str(who).lower())

        nn_wdl_stm = None
        if nn_wdl is not None:
            nw = np.array(nn_wdl if is_white else (nn_wdl[2], nn_wdl[1], nn_wdl[0]), dtype=np.float64)
            nn_wdl_stm = nw / nw.sum() if nw.sum() > 0 else nw

        # reconstruct Y matching rescore.py formulas exactly:
        #   SF move:     0.5*z + 0.5*sf_wdl, else scalar_to_wdl(sf_value)
        #                (fallback: pure z)
        #   Xerces move: 0.5*z + 0.5*best_wdl   (fallback: pure z)
        Y = None
        if nn_value is not None:
            z_stm = self.result * sign
            if z_stm > 0:
                z_wdl = np.array([1.0, 0.0, 0.0])
            elif z_stm < 0:
                z_wdl = np.array([0.0, 0.0, 1.0])
            else:
                z_wdl = np.array([0.0, 1.0, 0.0])

            if is_sf_turn:
                if sf_wdl is not None:
                    Y = 0.5 * z_wdl + 0.5 * np.asarray(sf_wdl, dtype=np.float64)
                elif sf_value is not None:
                    Y = 0.5 * z_wdl + 0.5 * scalar_to_wdl(sf_value)
                else:
                    Y = z_wdl.copy()
            else:
                if best_wdl is not None:
                    bw = np.array(best_wdl, dtype=np.float64)  # STM-POV
                    Y = 0.5 * z_wdl + 0.5 * bw
                else:
                    Y = z_wdl.copy()

        # source KL/CE/MSE from sf_df if available, else compute and mark with *
        if r_sf is not None and 'rescore_kl' in r_sf and not np.isnan(r_sf['rescore_kl']):
            kl_str = f"{r_sf['rescore_kl']:.3f} ({kl:.3f}*)"
        else:
            kl_str = f"{kl:.3f}*"

        if r_sf is not None and 'rescore_ce' in r_sf and not np.isnan(r_sf['rescore_ce']):
            ce_str = f"{r_sf['rescore_ce']:.3f}"
        elif Y is not None and nn_wdl_stm is not None:
            eps = 1e-7
            p_ce = np.clip(nn_wdl_stm, eps, 1 - eps)
            p_ce = p_ce / p_ce.sum()
            ce_str = f"{-float(np.dot(Y, np.log(p_ce))):.3f}*"
        else:
            ce_str = "n/a"

        if r_sf is not None and 'rescore_mse' in r_sf and not np.isnan(r_sf['rescore_mse']):
            mse_str = f"{r_sf['rescore_mse']:.3f}"
        elif Y is not None and nn_value is not None:
            nn_value_stm = np.clip(nn_value * sign, -1.0, 1.0)
            mse_str = f"{(nn_value_stm - (Y[0] - Y[2])) ** 2:.3f}*"
        else:
            mse_str = "n/a"

        print(
            f"  entropy (norm'd): visits = {norm_vis:.3f} "
            f" priors = {norm_pri:.3f}  KL = {kl_str}"
            f"  CE = {ce_str}  MSE = {mse_str}"
        )
        if nn_wdl_stm is not None or Y is not None:
            nn_wdl_str = (f"W = {nn_wdl_stm[0]:.3f}  D = {nn_wdl_stm[1]:.3f}  L = {nn_wdl_stm[2]:.3f}"
                          if nn_wdl_stm is not None else "n/a")
            tgt_wdl_str = (f"W = {Y[0]:.3f}  D = {Y[1]:.3f}  L = {Y[2]:.3f}"
                           if Y is not None else "n/a")
            print(f"  nn WDL (STM): {nn_wdl_str}  |  tgt WDL: {tgt_wdl_str}")

        cands_sorted = sorted(
            cands, key=lambda x: x.get("visits", 0), reverse=True
        )

        sf_best_uci = None
        if r_sf is not None:
            sf_best_uci = str(r_sf.get("best_move", "") or "")

        raw_xc0 = node.get("xc0_move")
        if (not is_sf_turn) and (not raw_xc0):
            xc0_move = chosen
        else:
            xc0_move = raw_xc0

        sampled = bool((not is_sf_turn) and raw_xc0 and (raw_xc0 != chosen))
        lc0_turn = node.get("sel_method") == "lc0"

        xc0_idx = None
        if xc0_move:
            for i, c in enumerate(cands_sorted):
                if c.get("uci") == xc0_move:
                    xc0_idx = i
                    break

        sf_best_idx = None
        if sf_best_uci:
            for i, c in enumerate(cands_sorted):
                if c.get("uci") == sf_best_uci:
                    sf_best_idx = i
                    break

        chosen_idx = None
        for i, c in enumerate(cands_sorted):
            if c.get("uci") == chosen:
                chosen_idx = i
                break

        if is_sf_turn:
            flagged = {chosen_idx}
        else:
            flagged = {xc0_idx, sf_best_idx, chosen_idx if sampled else None}
        overflow = sorted(i for i in flagged if i is not None and i >= top_n)
        need_rank = bool(overflow)

        def flags_for(uci):
            if is_sf_turn:
                return [], uci == chosen
            extra = []
            if xc0_move and uci == xc0_move:
                extra.append("<-Xc0, SF" if sf_best_uci and uci == sf_best_uci
                             else "<-Xc0")
            is_sf = bool(sf_best_uci and uci == sf_best_uci)
            if lc0_turn:
                is_samp = uci == chosen
                if is_samp:
                    extra.append("<-lc0, SF" if is_sf else "<-lc0")
            else:
                is_samp = sampled and uci == chosen and chosen != xc0_move
                if is_samp:
                    extra.append("<-SF,samp" if is_sf else "<-sampled")
            mark = bool(is_sf and uci != xc0_move and not is_samp)
            return extra, mark

        self.print_header(show_rank=need_rank)
        fq = self.fpu_q(cands)

        for i, c in enumerate(cands_sorted[:top_n]):
            uci = c.get("uci")
            extra, mark = flags_for(uci)
            self.print_row(
                c,
                mark=mark,
                show_rank=need_rank,
                rank_val=(i + 1) if need_rank else None,
                extra_flags=extra,
                fpu_q=fq,
            )

        prev = top_n - 1
        for i in overflow:
            if i != prev + 1:
                print("   ...")
            prev = i
            extra, mark = flags_for(cands_sorted[i].get("uci"))
            self.print_row(
                cands_sorted[i],
                mark=mark,
                show_rank=True,
                rank_val=i + 1,
                extra_flags=extra,
                fpu_q=fq,
            )

        wdl = node.get("best_wdl")
        this_q = (wdl[0] - wdl[2]) if wdl is not None else None
        if this_q is not None:
            print(f"\nBest Q={this_q:+.4f}")

        r = self.sf_row_for_ply(self.ply)
        if r is not None:
            stm_white = self.turn()

            best_uci = str(r.get("best_move", "") or "")
            played_uci = str(r.get("played_move", "") or "")

            best_cp_raw = r.get("best_cp", None)
            played_cp_raw = r.get("played_cp", None)

            def pov(cp):
                if cp is None or (isinstance(cp, float) and np.isnan(cp)):
                    return None
                return int(cp if stm_white else -cp)

            best_cp_pov = pov(best_cp_raw)
            played_cp_pov = pov(played_cp_raw)

            loss = r.get("clipped_loss", r.get("loss", None))
            if loss is None and best_cp_pov is not None and played_cp_pov is not None:
                loss = max(0, best_cp_pov - played_cp_pov)

            xc0_uci = node.get("xc0_move") if node else None
            cmp_uci = xc0_uci if (xc0_uci and xc0_uci != chosen) else chosen
            matched = ((best_uci == cmp_uci) if best_uci and cmp_uci else False)

            def to_san(uci):
                return self.board.san(uci)

            best_san = to_san(best_uci) if best_uci else "?"
            played_san = to_san(played_uci) if played_uci else "?"
            xc0_san = to_san(xc0_uci) if xc0_uci else "?"

            parts = []
            if loss is not None:
                parts.append(f"CPL={int(loss)}")

            if played_san != "?":
                if xc0_uci and xc0_uci != played_uci and xc0_san != "?":
                    parts.append(f"played={played_san}")
                    xc0_cp = f" ({played_cp_pov})" if played_cp_pov is not None else ""
                    parts.append(f"Xc0={xc0_san}{xc0_cp}")
                else:
                    played_cp = f" ({played_cp_pov})" if played_cp_pov is not None else ""
                    parts.append(f"played={played_san}{played_cp}")

            if best_san != "?":
                best_cp = f" ({best_cp_pov})" if best_cp_pov is not None else ""
                parts.append(f"SF best={best_san}{best_cp}")

            parts.append(f"played best: {'✓' if matched else '×'}")

            if parts:
                print("SF:", "  ".join(parts))

        print("=" * 60)

    def show_visits(self, uci_or_san):
        node, who, chosen = self.node_who_chosen()
        if node is None:
            print(f"No visit info available for {uci_or_san}")
            return

        cands = node.get("candidate_moves") or []
        scands = sorted(cands, key=lambda x: x["visits"], reverse=True)

        move = None
        rank = 0
        for c in scands:
            rank += 1
            if uci_or_san in [c["uci"], self.board.san(c["uci"])]:
                move = c
                break

        if move is None:
            print(f"No visit info available for {uci_or_san}")
            return

        is_sf_turn = ("stockfish" in str(who).lower())
        xc0_move = node.get("xc0_move") if node else None

        r = self.sf_row_for_ply(self.ply)
        sf_best_uci = None
        if r is not None:
            sf_best_uci = str(r.get("best_move", "") or "")

        uci = move.get("uci")

        sampled = bool(xc0_move and (xc0_move != chosen) and (not is_sf_turn))

        extra = []
        mark = False

        if is_sf_turn:
            if uci == chosen:
                mark = True
        else:
            if xc0_move and uci == xc0_move:
                if sf_best_uci and (uci == sf_best_uci):
                    extra.append("<-Xc0, SF")
                else:
                    extra.append("<-Xc0")

            if node.get("sel_method") == "lc0":
                if uci == chosen:
                    if sf_best_uci and (chosen == sf_best_uci):
                        extra.append("<-lc0, SF")
                    else:
                        extra.append("<-lc0")
            elif sampled and (uci == chosen) and (chosen != xc0_move):
                if sf_best_uci and (chosen == sf_best_uci):
                    extra.append("<-SF,samp")
                else:
                    extra.append("<-sampled")

            if sf_best_uci and (uci == sf_best_uci):
                mark = True

        print(f"  === Showing visit info for {uci_or_san} ===")
        self.print_header(show_rank=True)
        fq = self.fpu_q(cands)
        self.print_row(
            move,
            mark=mark,
            show_rank=True,
            rank_val=rank,
            extra_flags=extra,
            fpu_q=fq,
        )
        print(f"   Rank: {rank}\tShare: {100 * move['visits'] / node['sims']:.3f}%")

    def seek_cpl(self, threshold):
        if self.sf_rows is None:
            print("No SF data loaded for this game.")
            return
        for ply in range(self.ply + 1, len(self.moves_uci)):
            r = self.sf_row_for_ply(ply)
            if r is None:
                continue
            loss = r.get("clipped_loss", r.get("loss", None))
            if loss is not None and loss >= threshold:
                self.goto(ply)
                print(f"Found CPL={int(loss)} at ply {ply + 1}")
                return
        print(f"No move with CPL >= {threshold} found after ply {self.ply + 1}.")

    def seek_kl(self, threshold):
        for ply in range(self.ply + 1, len(self.moves_uci)):
            node = self.tree_data.get(ply) or {}
            cands = node.get("candidate_moves") or []
            if not cands:
                continue
            visits_list = [c.get("visits", 0) for c in cands]
            raw_list = [c.get("P_raw", c.get("P", 0.0)) for c in cands]
            kl = kl_divergence(visits_list, raw_list)
            if kl >= threshold:
                self.goto(ply)
                print(f"Found KL={kl:.3f} at ply {ply + 1}")
                return
        print(f"No move with KL >= {threshold} found after ply {self.ply + 1}.")

    SAC_MATERIAL = 2
    SAC_Q = 0.3
    SAC_HOLD_PLIES = 5

    def find_sac_ply(self, start_ply=0):
        """First ply at or after start_ply that gives up >= SAC_MATERIAL pts
        of material and still shows Q > SAC_Q for the sacrificer through
        SAC_HOLD_PLIES plies after it (the opponent's three replies plus the
        sacrificer's two follow-ups) -- long enough that a quick intermezzo
        exchange that gives the material right back doesn't qualify. Returns
        the ply index, or None.

        Read-only: does not touch self.ply/self.board. Shared by seek_sac()
        (jumps the viewer there) and contains_sac() (just wants the bool).
        """
        values = {
            chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
            chess.ROOK: 5, chess.QUEEN: 9,
        }

        def material_white(board):
            total = 0
            for pt, val in values.items():
                total += val * len(board.pieces(pt, chess.WHITE))
                total -= val * len(board.pieces(pt, chess.BLACK))
            return total

        def sac_q(ply, stm, sac_color):
            """best_wdl is STM-POV for the position searched at ply; turn it
            to the sacrificer's POV."""
            node = self.tree_data.get(ply) or self.tree_data.get(str(ply))
            wdl = node.get("best_wdl") if node else None
            if not wdl:
                return None
            return (wdl[0] - wdl[2]) * (1 if stm == sac_color else -1)

        def nbrq_count(board, color):
            return sum(
                len(board.pieces(pt, color))
                for pt in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
            )

        def stockfish_moved(is_white):
            if not self.log.get("vs_stockfish", False):
                return False
            sf_color = self.log.get("stockfish_color")
            if sf_color is None:
                return False
            return is_white == bool(sf_color)

        board, _ = self.warmed_boards()
        for u in self.moves_uci[:start_ply]:
            board.push(chess.Move.from_uci(u))

        n = len(self.moves_uci)
        for i in range(start_ply, n - self.SAC_HOLD_PLIES):
            sac_white = board.turn == chess.WHITE
            sign = 1 if sac_white else -1
            sac_color = chess.WHITE if sac_white else chess.BLACK

            if stockfish_moved(sac_white):
                board.push(chess.Move.from_uci(self.moves_uci[i]))
                continue

            # material must be roughly even (or better) going INTO this move --
            # otherwise i is just some later move played while already down,
            # not the move that actually creates the deficit
            pre_mat = material_white(board) * sign
            pre_nbrq = nbrq_count(board, sac_color)
            board.push(chess.Move.from_uci(self.moves_uci[i]))

            if pre_mat <= -self.SAC_MATERIAL:
                continue

            # material can't drop on your own move -- only the opponent's
            # reply actually removes a piece from the board, whether i put a
            # piece en prise or just left an existing one hanging. So the
            # deficit check starts at i+1 (the opponent's capture), not
            # right after i itself.
            ok = True
            probe = board.copy()
            for k in range(i + 1, i + 1 + self.SAC_HOLD_PLIES):
                probe.push(chess.Move.from_uci(self.moves_uci[k]))
                mat = material_white(probe) * sign
                # tree_data[k + 1] searched probe's position
                q = sac_q(k + 1, probe.turn, sac_color)
                if mat > -self.SAC_MATERIAL or q is None or q <= self.SAC_Q:
                    ok = False
                    break
            # net material was lost, but only counts as a sac if a piece
            # (not just pawns) actually left the board for it
            if ok and nbrq_count(probe, sac_color) < pre_nbrq:
                return i

        return None

    def seek_sac(self):
        ply = self.find_sac_ply(self.ply)
        if ply is None:
            print(f"No qualifying sacrifices found after ply {self.ply + 1}.")
            return
        self.goto(ply)

    def contains_sac(self):
        """True if this game has any qualifying sacrifice, anywhere. For
        scanning a bundle of games: gv.contains_sac() to find showcase
        material for review, without moving the viewer."""
        return self.find_sac_ply(0) is not None

    def show_options(self):
        # concise CLI help for replay mode commands
        print("Commands:")
        print("  [Enter] / Space      forward one move")
        print("  b<N>                 go back N moves, e.g. b5 goes back 5 moves")
        print("  b, back              previous move (same as b1)")
        print("  q, quit, exit        quit replay")
        print("  o, options, help     show this help text")
        print("  fen                  print FEN for current position")
        print("  sf                   stockfish overlay (uses default depth)")
        print("  sf<D>                stockfish eval to depth D, e.g. sf12")
        print("  lc0                  lc0 overlay (default 4000 nodes)")
        print("  lc0 <N>              lc0 eval with N nodes, e.g. lc0 8000")
        print("  visits <move>        show MCTS visits for specific move")
        print("  visits <N>           show visit info for N top moves")
        print("  pv                   show principal variation (min_vis=1)")
        print("  pv<N>                show principal variation filtered by")
        print("                       minimum visits, e.g. pv8")
        print("  cpl > <N>            seek next move with CPL >= N, e.g. cpl > 50")
        print("  kl > <N>             seek next move with KL >= N, e.g. kl > 1.5")
        print("  next sac             seek next sacrifice (>=2pt material, Q>0.3")
        print("                       held 5 plies)")
        print("  temp <T>             show priors temperature-scaled by T (read-only)")

    def replay(self):
        print(f"Replaying {self.log['scenario']}. Result {self.log['result']}")
        sf_color = self.log.get("stockfish_color", None)
        vs_stockfish = self.log.get("vs_stockfish", False)
        if vs_stockfish:
            flipped = sf_color if sf_color else False
        else:
            result = self.log.get("result", 0)
            flipped = result < 0
        print("Controls: Enter/Space=forward, b=back, q=quit, o=options")
        shown = False
        while True:
            if not shown:
                self.show_board(flipped=flipped)
                self.show_moves()
                shown = True
            cmd = input("[Enter]=fwd, b=back, q=quit, sf=stockfish eval, o=options > ")
            cmd = cmd.strip()
            cmd_cased = cmd
            cmd = cmd.lower()
            if cmd in ("q", "quit", "exit"):
                break
            elif cmd in ("o", "options", "help", "h", "?"):
                self.show_options()
            elif cmd == "fen":
                print(self.board.fen())
            elif cmd.startswith("pv"):
                # pv or pvN (e.g. pv8)
                if cmd == "pv":
                    n = 1
                else:
                    s = cmd[2:]
                    n = int(s) if s.isdigit() else 1
                self.show_pv(min_vis=n)
            elif cmd.startswith("sf"):
                self.show_sf_overlay(cmd_cased)
            elif cmd.startswith("lc0"):
                self.show_lc0_overlay(cmd)
            elif cmd.startswith("b"):
                # b, back, b5, b 5 all supported
                s = cmd[1:].strip()
                if not s:
                    n = 1
                elif s.isdigit():
                    n = int(s)
                else:
                    # fallback to single step back
                    n = 1
                # use goto to rebuild board safely and clamp bounds
                target = max(0, self.ply - n)
                shown = False
                self.goto(target)
            elif cmd.startswith("cpl"):
                parts = cmd.replace(">", " ").split()
                try:
                    threshold = float(parts[-1])
                    shown = False
                    self.seek_cpl(threshold)
                except (ValueError, IndexError):
                    print("Usage: cpl > <number>")
            elif cmd.startswith("kl"):
                parts = cmd.replace(">", " ").split()
                try:
                    threshold = float(parts[-1])
                    shown = False
                    self.seek_kl(threshold)
                except (ValueError, IndexError):
                    print("Usage: kl > <number>")
            elif cmd == "next sac":
                shown = False
                self.seek_sac()
            elif cmd.startswith("temp"):
                parts = cmd.split()
                try:
                    arg = parts[1]
                    if arg.startswith("e="):
                        self.show_temp(None, target_entropy=float(arg[2:]))
                    else:
                        self.show_temp(float(arg))
                except (IndexError, ValueError):
                    print("Usage: temp <T>  or  temp e=<0-1>")
            elif cmd.startswith("visits"):
                split = [c.strip() for c in cmd.split(" ") if c.strip()]
                # check to see if a int was given to show deeper visit info
                if split[-1].isdigit():
                    n = int(split[-1])
                    self.show_moves(top_n=n)
                else:
                    move_str = cmd_cased.replace(" ", "").replace("visits", "")
                    self.show_visits(move_str)
            else:
                # default: forward one move
                shown = False
                self.next()

    def temp_for_entropy(self, priors, target_norm_entropy, tol=1e-4):
        p = np.array(priors, dtype=np.float64)
        p = p / p.sum()

        def norm_entropy_at(t):
            scaled = p ** (1.0 / t)
            scaled /= scaled.sum()
            return calc_entropy(scaled, normed_only=True)

        lo, hi = 1e-6, 10.0
        steps = 0
        best = (lo + hi) / 2
        for _ in range(60):
            mid = (lo + hi) / 2
            steps += 1
            val = norm_entropy_at(mid)
            best = mid
            if val < target_norm_entropy:
                lo = mid
            else:
                hi = mid
            if abs(val - target_norm_entropy) < 0.05:
                break
        self._last_temp_steps = steps
        return best

    def show_temp(self, temp, target_entropy=None):
        node, who, chosen = self.node_who_chosen()
        if node is None:
            print("  (no candidate_moves in log)")
            return
        cands = node.get("candidate_moves") or []
        if not cands:
            print("  (no candidates)")
            return

        priors = np.array([c.get("P", 0.0) for c in cands], dtype=np.float64)
        ucis   = [c.get("uci", "?") for c in cands]

        if target_entropy is not None:
            temp = self.temp_for_entropy(priors, target_entropy)

        p_new = priors ** (1.0 / temp)
        s = p_new.sum()
        if s <= 0:
            print("  (priors are zero)")
            return
        p_new = p_new / s

        norm_orig, _ = self.compute_norm_entropy(priors)
        norm_temp, _ = self.compute_norm_entropy(p_new)

        steps_str = f"  ({self._last_temp_steps} steps)" if target_entropy is not None else ""
        print(f"\n  T={temp:.4f}  entropy (norm'd): original = {norm_orig:.3f}  temp-scaled = {norm_temp:.3f}{steps_str}")
        print(f"  {'move':<8}  {'prior':>8}  {'temp':>8}  {'delta':>8}")
        order = np.argsort(p_new)[::-1]
        for i in order:
            delta = p_new[i] - priors[i]
            print(f"  {ucis[i]:<8}  {priors[i]:>8.4f}  {p_new[i]:>8.4f}  {delta:>+8.4f}")

    def compute_norm_entropy(self, arr):
        """Return (normalized_entropy_bits, prob_vector)."""
        a = np.asarray(arr, dtype=np.float64)
        if a.size == 0:
            return 0.0, np.array([], dtype=np.float64)
        s = a.sum()
        if s <= 0.0:
            p = np.ones(a.size, dtype=np.float64) / a.size
        else:
            p = a / s
        
        ent, norm = calc_entropy(p)
        return norm, p


def load_game_index(path=None, run_num=None):
    """Load game index rows from:
      - an explicit .json file (game_index_runN.json or legacy game_index.json),
      - a lineage directory + run_num (loads only game_indices/game_index_run{run_num}.json),
      - a lineage directory (merges game_indices/game_index_run*.json in run order), or
      - a legacy run directory (loads run_dir/game_index.json).
    """
    if not path:
        return []
    if path.endswith(".json"):
        if not os.path.exists(path):
            return []
        rows = load_json(path)
        return [rows] if isinstance(rows, dict) else rows

    layout = LineageLayout(path)
    if run_num is not None:
        return load_game_index(layout.game_index_file(run_num))

    run_files = layout.all_game_index_files()
    if run_files:
        out = []
        for rf in run_files:
            rows = load_json(rf)
            if isinstance(rows, dict):
                out.append(rows)
            else:
                out.extend(rows)
        return out

    legacy = os.path.join(path, "game_index.json")
    if not os.path.exists(legacy):
        return []
    rows = load_json(legacy)
    return [rows] if isinstance(rows, dict) else rows


def load_analysis_df(run_dir, run_num=None, columns=None):
    """Load move-level SF analysis DataFrame from:
      - a lineage directory + run_num (analysis/df_run{run_num}.parquet),
      - a lineage directory (concatenates analysis/df_run*.parquet in run order), or
      - a legacy run directory (df_all.parquet, falling back to analyze_results_combined.pkl).
    """
    if not run_dir:
        return pd.DataFrame()
    layout = LineageLayout(run_dir)
    if run_num is not None:
        p = layout.analysis_run_file(run_num)
        return pd.read_parquet(p, columns=columns) if os.path.exists(p) else pd.DataFrame()

    run_files = layout.all_analysis_files()
    if run_files:
        parts = [pd.read_parquet(p, columns=columns) for p in run_files]
        return pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0]

    legacy_pq = os.path.join(run_dir, "df_all.parquet")
    if os.path.exists(legacy_pq):
        return pd.read_parquet(legacy_pq, columns=columns)

    legacy_pkl = os.path.join(run_dir, ANALYZE_PKL)
    if os.path.exists(legacy_pkl):
        with open(legacy_pkl, "rb") as f:
            df = pickle.load(f).get("df_all")
        if df is None:
            return pd.DataFrame()
        if columns is not None:
            cols = [c for c in columns if c in df.columns]
            return df[cols]
        return df

    return pd.DataFrame()


def analyze_with_rank(move, board, limit, eng):
    # Get Stockfish root best at this depth (white-POV score included in info)
    top3 = eng.analyse(board, limit=limit, info=chess.engine.INFO_ALL, multipv=3)
    best = [t for t in top3 if t['multipv'] == 1][0]
    
    best_move = best['pv'][0]
    best_cp   = score_cp_stm_pov(best["score"])
    best_abs  = score_cp_white_pov(best["score"])
    
    # default
    res = {}
    res['best_move'] = best_move
    res['best_cp'] = best_cp
    res['best_absolute'] = best_abs
    
    if move == best_move:
        res['played_cp'] = best_cp
        res['played_absolute'] = best_abs
        res['delta_signed'] = 0
        res['sf_rank'] = 1
        res['in_top3'] = True
        return res
    
    played = [t for t in top3 if t['pv'][0] == move]
    # if played move not in top3, need to check again
    if not played:
        in_top3 = False
        played = eng.analyse(
            board, limit=limit, root_moves=[move], info=chess.engine.INFO_ALL
        )
        
    else:
        played = played[0]
        in_top3 = True
    
    played_cp = score_cp_stm_pov(played['score'])
    played_abs = score_cp_white_pov(played["score"])
    delta = best_cp - played_cp

    # within equivalence range -> wash: treat as equal, loss=0 and mark both as best
    if abs(delta) <= EQUIV_RANGE:
        res['best_move'] = move # our move is also best
        res['played_cp'] = best_cp
        res['played_absolute'] = best_abs
        res['delta_signed'] = 0
        res['in_top3'] = True
        return res

    # If the played move appears better (delta negative beyond EQUIV_RANGE),
    # treat the played move as the best move (but keep delta_signed negative).
    if delta <= -EQUIV_RANGE:
        res['best_move'] = move
        res['best_cp'] = played_cp
        res['played_cp'] = played_cp
        res['best_absolute'] = played_abs
        res['played_absolute'] = played_abs
        res['delta_signed'] = delta
        res['in_top3'] = True
        return res
    
    # otherwise, our move is worse
    res['played_cp'] = played_cp
    res['played_absolute'] = played_abs
    res['delta_signed'] = delta
    res['in_top3'] = in_top3
    return res


def analyze_with_sf_core(game_data, eng, depth=None):
    if depth is None:
        depth = DEPTH
    limit = chess.engine.Limit(depth=depth)
    board, _ = reconcile_game_boards(
        game_data['start_fen'], game_data.get('history_uci'),
        game_data['moves_played'],
    )

    vs_stockfish = game_data['vs_stockfish']
    sf_color = game_data['stockfish_is_white']

    cpl_s = cpl_w = cpl_b = 0.0
    nw = nb = 0
    rows = []

    for i, mv in enumerate(game_data['moves_played']):
        move = chess.Move.from_uci(mv)

        # skip SF plies
        if vs_stockfish and (board.turn == sf_color):
            board.push(move)
            continue

        res = analyze_with_rank(move, board, limit, eng)

        loss_this = res['delta_signed']
        cpl_s += loss_this
        if board.turn:
            cpl_w += loss_this; nw += 1
        else:
            cpl_b += loss_this; nb += 1

        # append in_top3 flag into the row so it propagates into df
        rows.append([
            i, mv, str(res['best_move']), res['best_cp'], loss_this,
            res['played_cp'],
            res.get('in_top3', False),
            res['best_absolute'], res['played_absolute'],
            board.turn, loss_this
        ])
        board.push(move)

    cols = [
        'move_num','played_move','best_move','best_cp',
        'delta','played_cp','in_top3',
        'best_absolute','played_absolute','stm','loss'
    ]
    out_df = pd.DataFrame(rows, columns=cols)
    out_df["played_best_move"] = out_df["played_move"] == out_df["best_move"]
    
    # replace the three rate lines with this robust version
    mask_w = out_df["stm"] == True
    mask_b = out_df["stm"] == False
    
    overall_bmr = out_df["played_best_move"].mean() if len(out_df) else np.nan
    white_bmr = out_df.loc[mask_w, "played_best_move"].mean() if mask_w.any() else np.nan
    black_bmr = out_df.loc[mask_b, "played_best_move"].mean() if mask_b.any() else np.nan

    # compute in_top3 aggregate counts and rate for this game
    top3_cnt = int(out_df["in_top3"].sum())
    total_plies = len(out_df)
    not_in_top3_cnt = int(total_plies - top3_cnt)
    top3_rate = out_df["in_top3"].mean() if total_plies else np.nan
    
    out = {
        "plies": nw + nb,
        "overall_cpl": rnd(cpl_s/(nw+nb), 3) if (nw+nb) else np.nan,
        "white_cpl":   rnd(cpl_w/nw, 3)      if nw else np.nan,
        "black_cpl":   rnd(cpl_b/nb, 3)      if nb else np.nan,
        "overall_best_move_rate": overall_bmr,
        "best_move_rate_white":    white_bmr,
        "best_move_rate_black":    black_bmr,
        "plays_in_top3_cnt": top3_cnt,
        "not_in_top3_cnt": not_in_top3_cnt,
        "plays_in_top3_rate": top3_rate,
    }
    
    for key in ['game_id','scenario','stockfish_color','ts']:
        out[key] = game_data.get(key)
        out_df[key] = game_data.get(key)
    out['df'] = out_df
    return out


class RecordKeeper(object):    
    def __init__(self, n_retrains, every_sec=60):
        self.n_retrains = n_retrains
        self.every_sec = every_sec
        self._last_stats_log = time.time()
        self._run_start = time.time()
        # xc0 idle time (paused or retraining), set by the runner via set_idle
        self.tot_idle_s = 0.0
        self.idle_since = None

        self.total_plies = 0
        self.mcts_sims_total = 0
        self.mcts_plies_total = 0
        self.games_finished = 0
        self.white_wins = 0
        self.black_wins = 0
        self.draws = 0
        self.training_queue = 0
        self.primary_buffer_dir = None
        self.primary_buffer_trigger = 0

        # every stat the summary reports is a counter (N/W/L/D/plies_sum),
        # so the whole-run view accumulates in O(1) instead of re-scanning a
        # retained list. recent_games stays for the last-50 runtime line, but
        # is bounded: it would otherwise grow for the life of the process.
        self.recent_games = deque(maxlen=RECENT_GAMES_CAP)
        self.scenario_stats = defaultdict(
            lambda: {"N": 0, "W": 0, "L": 0, "D": 0, "plies_sum": 0})
        self.sf_overall = defaultdict(
            lambda: {"N": 0, "W": 0, "L": 0, "D": 0, "plies_sum": 0})
        self.telemetry = {}
        self.lc0_telemetry = {}
        # set by the runner: it owns the queue and sees the replies
        # {priority: (outstanding, done)} from the lc0 router; True is the
        # vs_leela lane, False the confirmation lane
        self.lc0_lanes = {True: (0, 0), False: (0, 0)}
        # (max, mean) seconds outstanding and the stale-resend count
        self.lc0_ages = (0.0, 0.0)
        self.lc0_resends = 0
        # per lc0 log: vs_leela move times (looper, server) and mean age as
        # EMAs over LC0_LOG_SPAN logs, max age as the max over the last
        # LC0_LOG_SPAN
        self.lc0_move_ema = LC0_MOVE_EMA_SEED
        self.lc0_srv_ema = LC0_SRV_EMA_SEED
        self.lc0_age_ema = None
        self.lc0_age_maxes = deque(maxlen=LC0_LOG_SPAN)
        self.scout_found_ema = SCOUT_FOUND_EMA_SEED
        self.scout_calls_ema = SCOUT_CALLS_EMA_SEED
        self.scout_us_ema = SCOUT_US_EMA_SEED
        self.scout_depth_ema = None
        self.scout_hit_ply_ema = None
        self.scout_nodes_ema = None
        self.scout_max_ply = 0
        self.lc0_held = 0
        self.lc0_probes_done = 0
        # set by the runner from the rescorer's own audit state each pass
        self.lc0_audit_ema = {}
        self.lc0_audit_n = 0
        self.lc0_confirm_n = 0
        self.lc0_confirm_ok = 0
        # set by the runner to the rescorer's live per-scenario quality rows,
        # so the scenario table can show CPL/TSL/CE/KL
        self.quality_rows = {}

    def ingest_recents(self, recent):
        meta = recent['meta']

        self.games_finished += 1
        self.total_plies += meta['plies']
        self.mcts_sims_total += meta['mcts_sims_total']
        self.mcts_plies_total += meta['mcts_plies']

        if meta['result'] > 0:
            self.white_wins += 1
        elif meta['result'] < 0:
            self.black_wins += 1
        else:
            self.draws += 1
        
        self.recent_games.append(meta)
        accumulate_game_stats(meta, self.scenario_stats, self.sf_overall)

    def ingest_telemetry(self, telemetry):
        # store the latest from each only. lc0 is kept apart so its throughput
        # never lands in the selfplay fleet's mps/lps.
        looper_id = telemetry['looper_id']
        info = telemetry['telemetry']

        # partial pushes carry partial_ts, not ts, so merging one cannot make
        # the rates underneath it look fresh to get_agg_metrics

        store = self.telemetry
        if telemetry.get('kind') == 'lc0':
            store = self.lc0_telemetry

        # update if existing, else create entry
        if looper_id in store.keys():
            store[looper_id].update(info)
        else:
            store[looper_id] = info
        if telemetry.get('kind') != 'lc0':
            mp = int(info.get("s_scout_max_ply", 0) or 0)
            if mp > self.scout_max_ply:
                self.scout_max_ply = mp

        self.maybe_log_results()

    def set_idle(self, idle):
        now = time.time()
        if idle and self.idle_since is None:
            self.idle_since = now
        elif not idle and self.idle_since is not None:
            self.tot_idle_s += now - self.idle_since
            self.idle_since = None

    def idle_s(self, now):
        if self.idle_since is None:
            return self.tot_idle_s
        return self.tot_idle_s + now - self.idle_since

    def get_agg_metrics(self, print_span=None):
        # three push windows of slack: at a 60s cadence a tighter filter drops
        # a worker that is merely a second late and under-reports mps/lps
        time_delta = time.time() - 180

        to_sum = [
            "mps", "lps", "n_active", "n_groups", "s_collected", "s_fast",
            "s_terminals", "s_cached", "s_cached_clean", "s_leaves_clean",
            "s_fast_stops", "s_short", "s_mbs2", "s_mbs4", "s_mbs8", "s_mbs16",
            "s_blocked", "s_puct", "preds_per_second", "calls_per_s",

            "s_must_visit",
            "s_skipped", "s_pruned", "s_penalty", "s_depth", "s_sharp",
            "s_scout", "s_scout_found", "s_scout_us", "s_scout_nodes",
            "s_scout_depth", "s_scout_hit_ply", "n_preds",

            # priors cache (per-worker) telemetry, aggregate across workers
            "cache_size", "cache_capacity", "cache_queries", "cache_hits"
        ]

        summed = defaultdict(float)
        sum_seen = set()

        to_avg = ["mbs", "batch_target", "apl", "infer_gap", "pred_wait",
                  "avg_ply", "spm", "npm", "nps", "cache_hit_ema", "n_active"]
        avged = defaultdict(list)
        avg_seen = set()

        for _, info in self.telemetry.items():
            if info.get("ts", 0) < time_delta:
                continue

            # a child's counts cover its own push window, which is not the
            # span since the last print. Scale each child onto the print's
            # span so a long or stale window reads at the right size.
            window = info.get("window_s") or 0.0
            scale = print_span / window if (print_span and window > 0) else 1.0

            for k in to_sum:
                v = info.get(k, 0)
                summed[k] += v * scale if k in COUNTER_KEYS else v
                sum_seen.add(k)

            for k in to_avg:
                avged[k].append(info.get(k, 0))
                avg_seen.add(k)

        summed_out = {k: summed[k] for k in sorted(sum_seen)}
        avg_out = {k: np.mean(avged[k]) for k in sorted(avg_seen)}

        return summed_out, avg_out

    def maybe_log_results(self, window=1500, force=False):
        now = time.time()
        if not force and (console.held
                          or now - self._last_stats_log < self.every_sec):
            return

        # span this print covers, read before the stamp moves
        print_span = now - self._last_stats_log
        self._last_stats_log = now

        # pull stats
        summed, avged = self.get_agg_metrics(print_span)
        avg_moves = (self.total_plies / max(1, self.games_finished))
        gph =  3600 * self.games_finished / (now - self._run_start)
        active_s = now - self._run_start - self.idle_s(now)
        gpah = 3600 * self.games_finished / active_s if active_s > 0 else 0.0

        console.out()
        console.out(f" Epoch {self.n_retrains} Logging ".center(LOG_WIDTH, "~"))
        
        mps, lps = summed.get("mps", 0), summed.get("lps", 0)
        console.out(f"[speed stats] mps={mps:.1f}  lps={lps:.1f}  gph={gph:.2f}  "
              f"gpah={gpah:.2f}  uptime={compact_span(now - self._run_start)}")

        console.out(
            f"[game stats]  finished={self.games_finished}  "
            f"W/D/L={self.white_wins}/{self.draws}/{self.black_wins}  "
            f"draw={100 * self.draws / max(1, self.games_finished):.2f}%  "
            f"avg plies={avg_moves:.1f}")
        console.out("-" * LOG_WIDTH)

        if not self.games_finished:
            console.out("(no games to break down)")
            console.out("~" * LOG_WIDTH)
            self.log_lc0_stats()
            self.log_loop_stats(summed, avged)
            return

        # counters cover the whole run, not the last `window` games
        print_summary_from_stats(self.scenario_stats, self.sf_overall,
                                 self.quality_rows)
        primary_count = (len(os.listdir(self.primary_buffer_dir))
                         if self.primary_buffer_dir else 0)
        console.out(
            f"live buffer: {self.training_queue}  "
            f"primary_buffer: {primary_count}/{self.primary_buffer_trigger}  "
            f"retrain number: {self.n_retrains}\n"
        )
        # chain log_loop_stats here as well
        self.log_lc0_stats()
        self.log_loop_stats(summed, avged)
        return

    def log_lc0_stats(self):
        """Throughput of the lc0 server, kept out of [speed stats] so the
        selfplay numbers stay comparable across runs that do and do not have
        one. REQUESTS splits the router's two lanes, vs_leela moves and blunder
        checks, counted in positions; the audit scores lc0 and xc0 on the same
        positions."""
        fresh = [i for i in self.lc0_telemetry.values()
                 if i.get("ts", 0) >= time.time() - 180]
        if not fresh:
            return

        mps = sum(i.get("mps", 0.0) for i in fresh)
        lps = sum(i.get("lps", 0.0) for i in fresh)
        pps = sum(i.get("preds_per_second", 0.0) for i in fresh)
        active = sum(i.get("n_active", 0) for i in fresh)

        spm = np.mean([i.get("spm", 0.0) for i in fresh])
        batch = np.mean([i.get("apl", 0.0) for i in fresh])
        rates = [i["cache_hit_ema"] for i in fresh if "cache_hit_ema" in i]
        hit = f"{100.0 * np.mean(rates):.1f}%" if rates else "--"

        (v_out, v_done), (c_out, c_done) = self.lc0_lanes[True], self.lc0_lanes[False]
        a = 2.0 / (LC0_LOG_SPAN + 1)
        # request out to move played, and the server's search time, over the
        # xc0 workers' last windows
        xc0 = [i for i in self.telemetry.values()
               if i.get("ts", 0) >= time.time() - 180]
        for key, attr in (("lc0_move", "lc0_move_ema"), ("lc0_srv", "lc0_srv_ema")):
            n = sum(i.get(f"{key}_n", 0) for i in xc0)
            if n:
                mv = sum(i[f"{key}_s"] * i[f"{key}_n"] for i in xc0
                         if i.get(f"{key}_n")) / n
                setattr(self, attr, getattr(self, attr) + a * (mv - getattr(self, attr)))
        age_max, age_mean = self.lc0_ages
        self.lc0_age_maxes.append(age_max)
        self.lc0_age_ema = (age_mean if self.lc0_age_ema is None
                            else self.lc0_age_ema + a * (age_mean - self.lc0_age_ema))
        # plies per finished chain; chains still in flight skew it slightly
        chains = self.lc0_probes_done
        avg = f"{c_done / chains:.2f}" if chains else "--"

        def pair(label, value):
            return f"{label:<16}{value:<10}"

        def lane(label, vs, checks):
            return f"  {label:<28}{vs:>10}{checks:>18}"

        lines = [
            " LC0 ".center(62, "="),
            "SERVER",
            "  " + pair("moves/sec", f"{mps:.2f}")
            + pair("moves/hour", f"{mps * 3600:.0f}")
            + pair("active games", f"{active}"),
            "  " + pair("leaves/sec", f"{lps:.0f}")
            + pair("net evals/sec", f"{pps:.0f}")
            + pair("cache hits", hit),
            "  " + pair("sims/move", f"{spm:.0f}") + pair("batch size", f"{batch:.0f}"),
            "",
            f"{'REQUESTS':<30}{'vs_leela':>10}{'blunder checks':>18}",
            lane("answered", compact_count(v_done), compact_count(c_done)),
            lane("waiting now", v_out, c_out),
            lane("positions per check", "", avg),
            "  " + pair("held by runner", f"{self.lc0_held}")
            + pair("resends", f"{self.lc0_resends}"),
            "  " + pair("oldest wait", f"{max(self.lc0_age_maxes):.0f}s")
            + pair("average wait", f"{self.lc0_age_ema:.0f}s"),
            f"  vs_leela move takes {self.lc0_move_ema:.2f}s, "
            f"{self.lc0_srv_ema:.2f}s of it searching",
        ]

        E = self.lc0_audit_ema
        if 'lc0' in E:
            lines += ["", f"{'AUDIT (lower is better)':<30}{'lc0':>10}{'xc0':>10}"
                          f"{'lc0 ahead by':>16}"]
            for name, lk, xk in (("CPL", 'lc0', 'xc0'), ("TSL", 'lc0_tsl', 'xc0_tsl')):
                if lk in E:
                    lines.append(f"  {name:<28}{E[lk]:>10.1f}{E[xk]:>10.1f}"
                                 f"{E[xk] - E[lk]:>16.1f}")
            lines.append(f"  positions audited: {self.lc0_audit_n} (ema 2k)")
            if self.lc0_confirm_n:
                pct = 100.0 * self.lc0_confirm_ok / self.lc0_confirm_n
                lines.append(f"  lc0 had a good move on {self.lc0_confirm_ok} of "
                             f"{self.lc0_confirm_n} xc0 blunders ({pct:.1f}%)")
        lines.append("=" * 62)
        for line in lines:
            console.out(line.rstrip())

    def log_loop_stats(self, summed, avged):
        n_groups = summed.get("n_groups", 0)
        if n_groups == 0:
            return

        s_collected = summed.get("s_collected", 0)
        s_terminals = summed.get("s_terminals", 0)
        s_cached = summed.get("s_cached", 0)
        s_cached_clean = summed.get("s_cached_clean", 0)
        s_leaves_clean = summed.get("s_leaves_clean", 0)
        s_fast_stops = summed.get("s_fast_stops", 0)
        s_short = summed.get("s_short", 0)
        s_blocked = summed.get("s_blocked", 0)
        s_puct = summed.get("s_puct", 0)
        s_depth = summed.get("s_depth", 0)

        s_must_visit = summed.get("s_must_visit", 0)
        s_sharp = summed.get("s_sharp", 0)
        s_scout = summed.get("s_scout", 0)
        s_scout_found = summed.get("s_scout_found", 0)
        s_scout_us = summed.get("s_scout_us", 0)
        s_scout_nodes = summed.get("s_scout_nodes", 0)
        s_scout_depth = summed.get("s_scout_depth", 0)
        s_scout_hit_ply = summed.get("s_scout_hit_ply", 0)

        s_skipped = summed.get("s_skipped", 0)
        s_pruned = summed.get("s_pruned", 0)

        avg_new = s_collected / n_groups

        total_overall = s_collected + s_terminals + s_cached
        if s_leaves_clean > 0:
            pct_cached_overall = 100.0 * s_cached_clean / s_leaves_clean
        else:
            pct_cached_overall = 100.0 * s_cached / max(1, total_overall)
        pct_term_overall = 100.0 * s_terminals / max(1, total_overall)

        fp_pct = 100.0 * s_fast_stops / n_groups
        short_pct = 100.0 * s_short / n_groups
        mbs_pct = [100.0 * summed.get(k, 0) / n_groups
                   for k in ("s_mbs2", "s_mbs4", "s_mbs8", "s_mbs16")]
        n_preds = summed.get("n_preds", 0)
        games_per_pass = n_groups / n_preds if n_preds else 0.0

        apl = avged["apl"]
        infer_gap = avged.get("infer_gap", 0.0)

        pred_wait = avged["pred_wait"]
        preds_per_sec = summed["preds_per_second"]

        duty_cycle = 0.0
        cycle_time = pred_wait + infer_gap
        if cycle_time:
            duty_cycle = pred_wait / cycle_time
        realized_preds_per_sec = duty_cycle * preds_per_sec

        per_leaf = 1.0 / total_overall if total_overall else 0.0
        puct_per_leaf = s_puct * per_leaf
        avg_depth = s_depth * per_leaf
        blocked_pct = 100.0 * s_blocked / max(1, s_blocked + s_collected)
        sharp_pct = 100.0 * s_sharp * per_leaf
        must_pct = 100.0 * s_must_visit * per_leaf

        tot_skip = s_skipped + s_pruned
        avoided_r = tot_skip / s_puct if s_puct else 0.0
        skip_to_prune = s_skipped / s_pruned if s_pruned else 0.0
        avoid_per_leaf = tot_skip * per_leaf

        # EMA of the live rate, not the run average: this should move when
        # validation or a hard probe changes what the search is doing
        sims_per_move = avged.get("spm", 0.0)
        new_per_move = avged.get("npm", 0.0)
        new_per_sim = avged.get("nps", 0.0)
        n_active = summed["n_active"]
        avg_ply = avged["avg_ply"]

        last50 = list(self.recent_games)[-50:]
        durations = [g.get("duration", 0.0) for g in last50]
        runtime = compact_span(np.mean(durations)) if sum(durations) > 0 else ""

        def row(tag, left, right=()):
            # (label, value) pairs; label/value widths per slot, left then right
            cells = [f"{k:<{kw}}{v:<{vw}}" for (k, v), kw, vw
                     in zip(left, (8, 12), (8, 8))]
            cells += [f"{k:<11}{v:<7}" for k, v in right]
            line = f"[{tag:<5}]  " + "".join(cells[:2]) + "| " + "".join(cells[2:])
            console.out(line.rstrip())

        console.out("-" * LOG_WIDTH)
        row("total", [("puct", compact_count(s_puct)),
                      ("leaves", compact_count(total_overall))],
            [("new leaves", compact_count(s_collected)),
             ("new/move", f"{new_per_move:.0f} ({new_per_sim:.2f})")])
        row("loop", [("calls/s", f"{summed.get('calls_per_s', 0.0):.0f}"),
                     ("games/pass", f"{games_per_pass:.1f}")],
            [("got/req", f"{avg_new:.2f} / {avged['mbs']:.2f}")])
        # % of calls at each mbs_schedule step (leaves asked): 2, 4, 8, 16+
        row("stops", [("short", f"{short_pct:.1f}%"), ("fp", f"{fp_pct:.2f}%")],
            [("2/4/8/16", "/".join(f"{x:.0f}" for x in mbs_pct))])
        self.scout_found_ema = ema_step(self.scout_found_ema, s_scout_found,
                                        SCOUT_LOG_SPAN)
        self.scout_calls_ema = ema_step(self.scout_calls_ema, s_scout, SCOUT_LOG_SPAN)
        if s_scout:
            self.scout_us_ema = ema_step(self.scout_us_ema, s_scout_us / s_scout,
                                         SCOUT_LOG_SPAN)
            d_val = s_scout_depth / s_scout
            nd_val = s_scout_nodes / s_scout
            self.scout_depth_ema = (d_val if self.scout_depth_ema is None
                                    else ema_step(self.scout_depth_ema, d_val, SCOUT_LOG_SPAN))
            self.scout_nodes_ema = (nd_val if self.scout_nodes_ema is None
                                    else ema_step(self.scout_nodes_ema, nd_val, SCOUT_LOG_SPAN))
        if s_scout_found:
            hp_val = s_scout_hit_ply / s_scout_found
            self.scout_hit_ply_ema = (hp_val if self.scout_hit_ply_ema is None
                                      else ema_step(self.scout_hit_ply_ema, hp_val, SCOUT_LOG_SPAN))
        found_ema, calls_ema = self.scout_found_ema, self.scout_calls_ema
        found_pct = 100.0 * found_ema / calls_ema if calls_ema else 0.0
        row("cache", [("cached", f"{pct_cached_overall:.1f}%"),
                      ("terminal", f"{pct_term_overall:.1f}%")],
            # EMAs over prints: mates found/scout calls, found %, us per call
            [("scout", f"{compact_count(found_ema)}/{compact_count(calls_ema)} "
                       f"{found_pct:.1f}% {self.scout_us_ema:.0f}us")])
        if s_scout or self.scout_max_ply:
            d_str = f"{self.scout_depth_ema:.1f}" if self.scout_depth_ema is not None else "-"
            hp_str = f"{self.scout_hit_ply_ema:.1f}" if self.scout_hit_ply_ema is not None else "-"
            nd_str = f"{self.scout_nodes_ema:.0f}" if self.scout_nodes_ema is not None else "-"
            row("scout", [("depth", d_str), ("hit_ply", hp_str)],
                [("max_ply", f"{self.scout_max_ply}"), ("nodes/c", nd_str)])
        row("pred", [("fill", f"{apl:.1f}"), ("duty", f"{duty_cycle * 100:.1f}%")],
            [("preds/s",
              f"{realized_preds_per_sec:.0f} / {preds_per_sec:.0f}")])
        row("pred", [("gap", f"{infer_gap:.3f}s"), ("wait", f"{pred_wait:.3f}s")])
        row("skip", [("avoid", f"{avoided_r:.2f}"),
                     ("skip:prune", f"{skip_to_prune:.0f}")],
            [("must_visit", f"{must_pct:.1f}%"),
             ("avoid/leaf", f"{avoid_per_leaf:.0f}")])
        row("puct", [("depth", f"{avg_depth:.1f}"),
                     ("evals/leaf", f"{puct_per_leaf:.0f}")],
            [("blocked", f"{blocked_pct:.1f}%"), ("sharp", f"{sharp_pct:.1f}%")])
        row("games", [("active", f"{n_active:.0f}"), ("avg_ply", f"{avg_ply:.1f}")],
            [("sims/move", f"{sims_per_move:.0f}")]
            + ([("last50", runtime)] if runtime else []))
        console.out("-" * LOG_WIDTH)
