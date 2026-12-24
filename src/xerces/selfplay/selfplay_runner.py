"""
Roundless selfplay orchestrator.

The run has one continuous lifetime instead of a sequence of rounds. Workers
spawn once and only come down at the end or to be replaced after a crash;
validation is a batch of specs dropped into the same queue everything else
uses, not a mode the whole fleet switches into.

Lives here rather than in scripts/ so it can be imported and exercised.
"""
import multiprocessing as mp
import os
import pickle
import queue
import random
import signal
import sys
import threading
import json
import time
import traceback
from collections import deque

from xerces import PX_DIR, SP_DIR, console
from xerces.config import Config
from xerces.inference.infer_ort_trt import prepare_trt, selfplay_trt_paths
from xerces.selfplay.game_utils import GameGenerator, GameSpec
from xerces.inference.infer_server import server_main
from xerces.layout import LineageLayout
from xerces.selfplay.looper import child_looper

from xerces.lc0.confirm import Lc0Confirmer
from xerces.lc0.replay import create_lc0_replay_config
from xerces.lc0.server import lc0_mode_configs, lc0_server_main
from xerces.selfplay.request_router import RequestRouter

from xerces.analysis.rescore import Rescorer
from xerces.training.retrain_worker import RETRAIN_SLOTS, run_retrain_worker
from xerces.analysis.sf_server import SFServer, PRIO_VAL, PRIO_VS, PRIO_RESCORE
from xerces.analysis.review import RecordKeeper
from xerces.utils import (
    format_time, make_jsonable, next_model_epoch, SCORE_EMA_START,
)

from xerces.analysis.validation import (
    build_validation_summary_from_rows, create_validation_config,
    find_last_history_entry_for_run, print_validation_info
)

import xerces.training.replay_buffer as rb

GAME_QUEUE_MIN = 36
GAME_QUEUE_TARGET = GAME_QUEUE_MIN * 2
# vs_stockfish specs waiting for the SF worker. Kept small: that worker drains
# sf_q before game_q, so this is how far it lags joining a validation batch.
SF_QUEUE_TARGET = GAME_QUEUE_MIN
# adaptive vs_stockfish depth: the recorder's score EMA (utils.SCORE_EMA_SPAN),
# mapped to how many plies below the validation depth SF plays
SF_DEPTH_BANDS = ((0.45, 0), (0.35, 1))
SF_DEPTH_MAX_DROP = 2
# vs_stockfish results a new drop holds before it may change again
SF_DEPTH_COOLDOWN = 10
WORKER_PAUSE_SETTLE_S = 10.0
# longest the runner holds a retrain waiting on the fleet to drop its GPU
# sessions; kept under the retrain worker's own GO_TIMEOUT_S
RETRAIN_RELEASE_TIMEOUT_S = 90.0
# playxerces (the website's engine) shares the GPU. Around a retrain the
# runner creates PX_PAUSE_FLAG in PX_DIR; playxerces frees its VRAM and
# answers with PX_RELEASED_FLAG. A PX_HEARTBEAT older than
# PX_HEARTBEAT_STALE_S means it is not running and is not waited on.
PX_PAUSE_FLAG = "playxerces_pause.flag"
PX_RELEASED_FLAG = "playxerces_released.flag"
PX_HEARTBEAT = "playxerces_heartbeat"
# the operator's playxerces pause, shared with playxerces' pausectl.py
PX_EXTERNAL_FLAG = "playxerces_external.flag"
PX_HEARTBEAT_STALE_S = 10.0
RESPAWN_COOLDOWN_S = 30.0
STOP_DRAIN_S = 5.0
WORKER_KINDS = ("xc0", "lc0")
# kinds that carry holds: the two fleets plus retraining
HOLD_KINDS = WORKER_KINDS + ("retrain",)
# operator pause targets; a bare pause covers HOLD_KINDS, never the website
PAUSE_KINDS = HOLD_KINDS + ("px",)
PAUSE_ALIASES = {"retraining": "retrain", "playxerces": "px"}
# why a kind is held. Each code path clears only its own reason, so the
# operator's hold outlives every retrain and respawn hold.
EXTERNAL, RETRAIN, RESPAWN = "external", "retrain", "respawn"
# longest the runner waits on the xc0 inference server to load or release
SERVER_WAIT_S = 300.0
# unsent and unfinished teacher probes saved at shutdown, reloaded and
# started over on the next start
LC0_BACKLOG_FILE = "lc0_backlog.pkl"
# an lc0 request unanswered this long is sent again; crash recovery resends
# at once, so this only catches one lost without a server death
LC0_REQUEST_TIMEOUT_S = 1800.0
# the router client id for requests the runner itself makes
LC0_RUNNER_CLIENT = "runner"


def drain_queue(q):
    out = []
    if q is None:
        return out
    while True:
        try:
            out.append(q.get_nowait())
        except Exception:
            return out


def pull_pkl(to_process):
    """Metas arrive nested from recent_q and flat from the unprocessed
    backlog the rescorer recovers off disk."""
    if 'meta' in to_process:
        return to_process['meta']['pkl_file']
    return to_process['pkl_file']


def close_proc(p, registry):
    p.close()
    try:
        registry.remove(p)
    except ValueError:
        pass


def log_worker_death(w, crash_log_path=None):
    """Unexpected exit. On Windows a native crash surfaces only as a large
    negative exitcode (e.g. -1073741819 == 0xC0000005), never a traceback,
    so this is the sole signal for that case."""
    p = w["p"]
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] worker {w['id']} died unexpectedly, exitcode={p.exitcode}"
    console.out(f"[worker-death] {line}", flush=True)
    if crash_log_path:
        with open(crash_log_path, "a") as f:
            f.write(line + '\n')


def check_and_reap_procs(procs, registry, request_stop=False, grace_s=5.0,
                         term_s=2.0, crash_log_path=None):
    """Join exited procs; escalate stop -> terminate -> kill for the rest."""
    now = time.monotonic()
    kept = []
    for w in procs:
        p = w["p"]
        if not p.is_alive():
            p.join(timeout=0)
            # exitcode 0 only happens on a graceful path (drain_and_stop),
            # which never sets stop_sent_at
            if w["stop_sent_at"] is None and p.exitcode != 0:
                log_worker_death(w, crash_log_path)
            close_proc(p, registry)
            continue

        if request_stop and w["stop_sent_at"] is None:
            w["stop_ev"].set()
            w["stop_sent_at"] = now

        if w["stop_sent_at"] is not None:
            if w["term_sent_at"] is None:
                if (now - w["stop_sent_at"]) >= grace_s:
                    p.terminate()
                    w["term_sent_at"] = now
            elif w["kill_sent_at"] is None:
                if (now - w["term_sent_at"]) >= term_s:
                    if hasattr(p, "kill"):
                        p.kill()
                    else:
                        p.terminate()
                    w["kill_sent_at"] = now
        kept.append(w)
    return kept


HELP_TEXT = """[cmd] commands:
  stop                  finish up, save data, exit
  stop now              hard kill
  no new games          drain what is in flight
  pause [kind] [secs]   kind is xc0, lc0, retrain or px; bare pause holds
                        xc0+lc0+retrain. An operator hold outlives every
                        retrain and respawn hold; only unpause clears it
                        xc0: workers park, the inference server frees VRAM
                        lc0: probes back up in the runner, lc0 workers torn down
                        retrain: selfplay and rescore run on, shards pile up
                        px: the website's engine stops (same flag as pausectl)
  unpause [kind]        releases the operator hold on that kind
  add sf worker         one more SF rescore thread
  kill sf worker        retire the newest SF thread after its current game
  respawn lc0           pause, tear down and rebuild the lc0 fleet from yaml
  respawn xc0           pause, tear down and rebuild the xc0 fleet from yaml
  end validation        adjudicate in-flight validation games after their
                        next move, as at max_game_length
  full clear            drop all pauses, sf back to the config count
  save training data N  snapshot N live-buffer samples
  status                fleets, sf threads, pause state, backlog
  help                  this"""


def parse_kinds_and_dur(args):
    """(kinds, duration) for a pause/unpause argument list.

    A bare command addresses every kind. Returns (None, None) on an
    unrecognised kind so the caller can complain rather than silently
    pausing everything.
    """
    kinds, dur = set(), None
    for a in args:
        a = PAUSE_ALIASES.get(a, a)
        if a.isdigit():
            dur = int(a)
        elif a in PAUSE_KINDS:
            kinds.add(a)
        else:
            return None, None
    return (kinds or set(HOLD_KINDS)), dur


def stdin_listener(controls, worker_procs):
    """Operator console. Takes the Controls it drives rather than reaching
    for module globals, so the listener and the runner provably share one
    set of flags.
    """
    for line in sys.stdin:
        cmd = line.strip().lower()
        if not cmd:
            continue
        parts = cmd.split()

        if cmd == 'stop':
            console.out("[cmd] stopping -- saving data and exiting", flush=True)
            controls.stop.set()

        elif cmd == 'stop now':
            console.out("[cmd] hard stop", flush=True)
            for w in worker_procs:
                try:
                    w.kill()
                except Exception:
                    pass
            os._exit(1)

        elif cmd == 'no new games':
            console.out("[cmd] no new games -- draining what is in flight",
                  flush=True)
            controls.no_new_games.set()

        elif parts[0] == 'pause':
            kinds, dur = parse_kinds_and_dur(parts[1:])
            if kinds is None:
                console.out(f"[cmd] unknown pause kind: {' '.join(parts[1:])!r}",
                      flush=True)
                continue
            suffix = f" for {dur}s" if dur else ""
            console.out(f"[cmd] pausing {'+'.join(sorted(kinds))}{suffix}",
                  flush=True)
            controls.pause_kinds |= kinds
            controls.pause.set()
            if dur:
                def auto_unpause(d=dur, k=set(kinds)):
                    time.sleep(d)
                    console.out("[cmd] auto-unpause", flush=True)
                    controls.unpause_kinds |= k
                    controls.unpause.set()
                threading.Thread(target=auto_unpause, daemon=True).start()

        elif parts[0] == 'unpause':
            kinds, _ = parse_kinds_and_dur(parts[1:])
            if kinds is None:
                console.out(f"[cmd] unknown pause kind: {' '.join(parts[1:])!r}",
                      flush=True)
                continue
            console.out(f"[cmd] unpausing {'+'.join(sorted(kinds))}", flush=True)
            controls.unpause_kinds |= kinds
            controls.unpause.set()

        elif ' '.join(parts[:3]) == 'add sf worker':
            controls.add_sf_n += 1
            console.out("[cmd] add sf worker requested", flush=True)

        elif ' '.join(parts[:3]) == 'kill sf worker':
            controls.kill_sf_n += 1
            console.out("[cmd] kill sf worker requested", flush=True)

        elif cmd == 'respawn lc0':
            controls.respawn_lc0.set()
            console.out("[cmd] respawn lc0 requested", flush=True)

        elif cmd == 'respawn xc0':
            controls.respawn_xc0.set()
            console.out("[cmd] respawn xc0 requested", flush=True)

        elif cmd == 'end validation':
            controls.end_validation.set()
            console.out("[cmd] end validation requested", flush=True)

        elif cmd == 'full clear':
            console.out("[cmd] full clear -- dropping pauses, sf back to config",
                  flush=True)
            controls.full_clear.set()

        elif cmd in ('help', '?'):
            console.out(HELP_TEXT, flush=True)

        elif parts[0] == 'save' and ' '.join(parts[1:3]) == 'training data':
            n = int(parts[3]) if len(parts) > 3 else None
            controls.save_training_data_n = n
            controls.save_training_data.set()
            console.out(f"[cmd] save training data requested"
                  f"{f' (n={n})' if n else ''}", flush=True)

        elif cmd == 'status':
            controls.status.set()

        else:
            console.out(f"[cmd] unknown command: {cmd!r}", flush=True)


class Controls:
    """Operator flags, set by the stdin listener and read by the runner."""

    def __init__(self):
        self.stop = threading.Event()
        self.pause = threading.Event()
        self.unpause = threading.Event()
        self.no_new_games = threading.Event()
        self.save_training_data = threading.Event()
        self.save_training_data_n = None
        self.status = threading.Event()
        self.full_clear = threading.Event()
        self.respawn_lc0 = threading.Event()
        self.respawn_xc0 = threading.Event()
        self.end_validation = threading.Event()

        # kinds accumulate rather than overwrite, so two commands typed inside
        # one loop pass do not lose the first one
        self.pause_kinds = set()
        self.unpause_kinds = set()

        # counts, not flags: repeated commands stack
        self.add_sf_n = 0
        self.kill_sf_n = 0


class SelfPlayRunner:
    """
    Owns every piece of long-lived state for the run. Phase methods take no
    arguments and read self, which is the point: the free functions this
    replaced took up to 8 parameters and the bugs came from passing the
    wrong value.
    """

    def __init__(self, run_tag, base_cfg, yaml_path, val_yaml_path, controls=None):
        self.run_tag = run_tag
        self.base_cfg = base_cfg
        self.yaml_path = yaml_path
        self.val_yaml_path = val_yaml_path
        self.controls = controls or Controls()

        self.cfg = None            # live working config, reloaded at retrain
        self.val_cfg = None        # ladder config; owns sf_validation_depth

        self.rescorer = None
        self.recorder = None
        self.game_gen = None
        self.sf_server = None

        self.ctx = mp.get_context()
        self.game_q = None
        self.sf_q = None
        # teacher probes from the rescorer, held while validation is out or
        # lc0 is paused by the operator, then chained through the server
        self.lc0_hold = []
        self.lc0_confirmer = None
        self.recent_q = None
        self.telemetry_q = None
        self.procs = []
        self.worker_procs = []
        self.lc0_cfg = None
        # search config per lc0 request mode, and the router to the lc0 server
        self.lc0_modes = None
        self.lc0_router = None

        self.current_epoch = 0
        self.games_at_start = 0
        self.total_games = 0
        self.total_queued = 0
        self.finished_games = deque()

        # validation batch state. val_pending counts paired_validation metas
        # still owed; the deadline is the backstop for one that never lands.
        self.val_pending = 0
        self.val_rows = []
        self.val_batch_started_at = None
        self.val_batch_epoch = None
        self.last_validated_epoch = None
        self.val_draining_to_workers = False
        self.quick_val_started = False
        self.quick_val_done = False

        self.retrain_worker = None
        self.retrain_failed_at_shards = None
        # why each kind is held. A kind is paused while its set is non-empty,
        # and each path adds and clears only its own reason (see EXTERNAL).
        self.holds = {k: set() for k in HOLD_KINDS}
        # fleets actually sent "pause", so nothing is ever sent twice
        self.paused_kinds = set()
        # xc0 inference server and its worker slots, when infer_server_threads
        self.xc0_server = None
        self.xc0_slots = []
        self.retrain_slots = []
        self.last_server_start = 0.0
        # drain_and_stop goes to the xc0 fleet first; the lc0 server keeps
        # answering their vs_leela moves and gets its own once they are gone
        self.stop_signal_sent = False
        self.lc0_stop_sent = False
        self.started_at = None
        self.next_worker_id = 0
        self.last_respawn_at = 0.0

        self.sf_game_q = None
        self.sf_res_q = None

    @property
    def is_quick_val(self):
        return bool(getattr(self.cfg or self.base_cfg, "quick_validation", False))

    def setup(self):
        """One-time startup: SF threads, rescorer, buffers, epoch counter."""
        cfg = self.base_cfg

        self.sf_game_q = sf_game_q = queue.Queue()
        self.sf_res_q = sf_res_q = queue.Queue()
        n_sf = max(1, cfg.rescore_n_sf_workers)
        self.sf_server = SFServer(self.ctx, cfg, sf_game_q, sf_res_q, n_workers=n_sf)
        self.sf_server.start()
        console.out(
            f"[sf] started unified SFServer ({n_sf} base workers; "
            f"val>rescore>vs while val active, else vs>rescore)",
            flush=True,
        )

        self.layout = LineageLayout.from_config(cfg)
        self.layout.ensure_dirs()
        self.rescorer = Rescorer(cfg, sf_game_q, sf_res_q)
        if self.is_quick_val:
            self.finished_games = deque()
            console.out(
                "[runner] QUICK VALIDATION MODE: validation batch + rescoring only "
                "(no selfplay, lc0, or retrain); will stop once validation & rescoring complete",
                flush=True,
            )
        else:
            self.finished_games = self.rescorer.get_unprocessed()
            # two unrelated startup chores: adopt the previous process's
            # untrained samples and top the replay buffer up from historic
            self.load_live_buffer()
            rb.seed_replay_buffer(self.layout.historic_dir, self.layout.replay_buffer_dir)

        self.current_epoch = next_model_epoch(self.layout.eval_overall_csv)
        # an epoch already in this lineage's history is never validated again
        last_val = find_last_history_entry_for_run(self.layout.root)
        if last_val is not None:
            self.last_validated_epoch = last_val.get("model_epoch")
        self.recorder = RecordKeeper(self.current_epoch, every_sec=60.0)
        self.recorder.training_queue = self.rescorer.training_data_size
        self.recorder.primary_buffer_dir = self.layout.primary_buffer_dir
        self.recorder.primary_buffer_trigger = rb.PRIMARY_TRIGGER_SHARDS
        self.recorder.quality_rows = self.rescorer.stats.report_rows

        self.reload_config()
        self.val_cfg = create_validation_config(
            self.cfg, self.val_yaml_path, verbose=False)
        self.crash_log_path = self.layout.worker_crash_log

        # credit games already on disk against the completed counter.
        self.games_at_start = self.games_already_completed()
        self.total_games = self.games_at_start
        self.total_queued = self.games_at_start
        if self.games_at_start:
            budget_str = (f"epoch {self.current_epoch}/{self.cfg.n_epochs}"
                          if self.cfg.n_epochs else f"epoch {self.current_epoch} (continuous)")
            console.out(f"[runner] resuming: {self.games_at_start:,} staged games, {budget_str}",
                  flush=True)

        self.game_gen = GameGenerator(self.cfg)
        self.sf_drop = None
        self.sf_drop_n = 0
        self.sync_sf_depth()
        self.started_at = time.time()

    def games_already_completed(self):
        """Games this run has already finished, counted off the on-disk index.

        The budget is a property of the run, not of one process, so a restart
        resumes against it instead of starting the count over.
        """
        path = self.layout.game_index_staging_file
        if not os.path.exists(path):
            return 0
        with open(path, "r", encoding="utf-8") as f:
            return sum(1 for line in f if line.strip())

    def load_live_buffer(self):
        """Adopt the untrained samples the previous process left behind."""
        path = rb.find_live_buffer(self.layout.root)
        if not path:
            return

        rs = self.rescorer
        flushed = rs.load_buffered_records(rb.read_live_buffer(path))
        console.out(f"[runner] loaded from {os.path.basename(path)}: "
              f"{len(rs.live_buffer)} live samples after flushing "
              f"{len(flushed)} shards",
              flush=True)
        self.save_buffers()
        canonical = self.layout.live_buffer_file
        if os.path.abspath(path) != os.path.abspath(canonical):
            os.remove(path)

    def save_buffers(self):
        return rb.sync_live_buffer(self.layout.root, self.rescorer.buffered_records())

    def reload_config(self):
        """Re-read the run yaml and rebuild the TRT engine for it.

        One engine covers everything: validation shares the selfplay batch
        shapes exactly, and its search params travel per-game on the spec's
        own cfg, so there is no separate val_trt build.
        """
        self.cfg = Config.from_yaml(self.yaml_path)
        if getattr(self.base_cfg, "quick_validation", False):
            self.cfg.quick_validation = True
        if self.cfg.inference_backend == 'ort_trt':
            trt_dir, model_name, _ = selfplay_trt_paths(self.cfg)
            self.cfg = prepare_trt(self.cfg, trt_dir, model_name)
        if self.rescorer is not None:
            self.rescorer.set_config(self.cfg)
        # the generator holds a config reference and reads it live, so
        # re-pointing it here is what makes a yaml edit take effect
        if self.game_gen is not None:
            self.game_gen.config = self.cfg
        # the lc0 server takes its mode configs at spawn, so a yaml edit
        # reaches it on the next respawn ("respawn lc0")
        if self.lc0_cfg is not None:
            self.lc0_cfg = create_lc0_replay_config(self.cfg)
            self.lc0_modes = lc0_mode_configs(self.cfg)
            self.rescorer.lc0.cfg = self.lc0_cfg

    def spawn_worker(self):
        """Start one worker off the current config, so a replacement picks
        up the latest TRT engine without any extra plumbing. Ids come from a
        monotonic counter rather than the fleet index: a respawn must not
        reuse the dead worker's name or the crash log stops making sense."""
        c = self.cfg.copy()
        # workers never resolve or summarise from their own copy; each game
        # carries its drawn names in cfg.sampled_params
        c.sampleable = None
        c.id = f"w{self.next_worker_id}"
        remote = None
        if self.server_enabled():
            remote = self.take_xc0_slot(c.id)
            if remote is None:
                return None
        self.next_worker_id += 1
        stop_ev = self.ctx.Event()
        release_ev = self.ctx.Event()
        msg_q = self.ctx.Queue()
        # the first worker spawned while nobody holds sf_q becomes the SF worker
        sf_owner = self.sf_q is not None and self.sf_owner() is None
        lc0_link = None
        if self.lc0_router is not None:
            lc0_link = (c.id, self.lc0_router.in_q,
                        self.lc0_router.add_client(c.id))
        sf_link = None
        if self.sf_server is not None:
            sf_link = (c.id, self.sf_server.in_q,
                       self.sf_server.add_client(c.id))
        p = self.ctx.Process(
            target=child_looper,
            args=(c, stop_ev, self.recent_q, self.telemetry_q, msg_q,
                  self.game_q, release_ev, self.sf_q if sf_owner else None,
                  remote, lc0_link, sf_link),
            daemon=True,
        )
        p.start()
        self.worker_procs.append(p)
        self.procs.append({
            "id": c.id, "p": p, "stop_ev": stop_ev, "msg_q": msg_q,
            "release_ev": release_ev, "sf_owner": sf_owner,
            "kind": "xc0", "stop_sent_at": None, "term_sent_at": None,
            "kill_sent_at": None,
        })
        if sf_owner:
            console.out(f"[runner] {c.id} is the vs_stockfish worker", flush=True)
        return c.id

    def sf_owner(self):
        return next((w for w in self.procs_of("xc0") if w.get("sf_owner")), None)

    def check_sf_owner(self):
        """After each retrain: the SF worker must still be alive. If it is
        gone, the next respawn picks up sf_q (see spawn_worker)."""
        if self.sf_q is not None and self.sf_owner() is None:
            console.out("[runner] WARNING no live vs_stockfish worker; the next "
                  "respawned worker takes sf_q", flush=True)

    def sync_sf_depth(self):
        """vs_stockfish depth: validation depth minus 0-2 from the score EMA
        the recorder keeps for the console line, never above validation depth.
        Called after each finished vs_stockfish game and each ladder rebuild.
        The drop holds for SF_DEPTH_COOLDOWN vs_stockfish results after it is
        set, the first setting at startup included."""
        o = self.recorder.sf_overall.get("vs_stockfish", {})
        ema = o.get("ema", SCORE_EMA_START)
        n = o.get("N", 0)
        drop = next((d for lo, d in SF_DEPTH_BANDS if ema >= lo),
                    SF_DEPTH_MAX_DROP)
        if self.sf_drop is None or (
                drop != self.sf_drop and n - self.sf_drop_n >= SF_DEPTH_COOLDOWN):
            self.sf_drop, self.sf_drop_n = drop, n
        depth = max(1, self.val_cfg.sf_validation_depth - self.sf_drop)
        if depth != self.game_gen.sf_depth:
            console.out(f"[runner] vs_stockfish depth -> {depth} "
                  f"(score ema {ema:.3f})", flush=True)
        self.game_gen.sf_depth = depth

    def spawn_lc0_server(self):
        """Start the lc0 server on the router's queues, then hand it every
        request still outstanding.

        Lives in self.procs so it inherits pause, reap and respawn, but never
        reads game_q: the two fleets would steal each other's specs.
        """
        modes = {k: v.copy() for k, v in self.lc0_modes.items()}
        wid = f"lc0s{self.next_worker_id}"
        for c in modes.values():
            c.id = wid
        self.next_worker_id += 1
        stop_ev = self.ctx.Event()
        release_ev = self.ctx.Event()
        msg_q = self.ctx.Queue()
        r = self.lc0_router
        p = self.ctx.Process(
            target=lc0_server_main,
            args=(modes, stop_ev, self.telemetry_q, msg_q, r.priority_q,
                  r.normal_q, r.reply_in, release_ev),
            daemon=True,
        )
        p.start()
        self.worker_procs.append(p)
        self.procs.append({
            "id": wid, "p": p, "stop_ev": stop_ev, "msg_q": msg_q,
            "release_ev": release_ev,
            "kind": "lc0", "stop_sent_at": None, "term_sent_at": None,
            "kill_sent_at": None,
        })
        n = r.resend_outstanding()
        if n:
            console.out(f"[runner] {wid} took over {n} outstanding lc0 requests",
                  flush=True)
        return wid

    def procs_of(self, kind):
        return [w for w in self.procs if w["kind"] == kind]

    def lc0_wanted(self):
        return 1 if self.lc0_router is not None else 0

    def spawn_workers(self):
        """One queue to every selfplay worker. There is no designated
        validator: whoever has capacity picks up whatever spec is next, and
        validation is told apart by spec.meta, not by which process pulled it.
        """
        self.recent_q = self.ctx.Queue()
        self.telemetry_q = self.ctx.Queue()
        self.game_q = self.ctx.Queue()
        self.sf_q = self.ctx.Queue()

        # the router comes first: every xc0 worker is spawned as its client
        if self.cfg.lc0_server and not self.is_quick_val:
            self.lc0_router = RequestRouter(self.ctx, "lc0", LC0_REQUEST_TIMEOUT_S)
            self.lc0_router.start()
            self.lc0_confirmer = Lc0Confirmer(self.lc0_router, LC0_RUNNER_CLIENT)
            self.lc0_confirmer.start()
            self.game_gen.vs_leela_on = True
            self.lc0_cfg = create_lc0_replay_config(self.cfg)
            self.lc0_modes = lc0_mode_configs(self.cfg)
            # handing the rescorer the config is what turns on the teacher path
            self.rescorer.lc0.cfg = self.lc0_cfg

        if self.server_enabled():
            self.start_xc0_server()
        for _ in range(max(1, self.cfg.n_workers)):
            self.spawn_worker()
        console.out(f"[runner] spawned {len(self.procs)} workers", flush=True)

        if self.lc0_router is not None:
            self.load_lc0_backlog()
            self.spawn_lc0_server()
            console.out(f"[runner] spawned lc0 server "
                  f"({self.lc0_cfg.lc0_distill_model_name})", flush=True)

    def lc0_backlog_path(self):
        return self.layout.lc0_backlog_file

    def load_lc0_backlog(self):
        path = self.lc0_backlog_path()
        if not os.path.exists(path):
            return
        with open(path, "rb") as f:
            specs = pickle.load(f)
        self.lc0_hold.extend(GameSpec(**s, cfg=self.lc0_cfg) for s in specs)
        os.remove(path)
        console.out(f"[runner] reloaded {len(specs)} lc0 probes from "
              f"{LC0_BACKLOG_FILE}", flush=True)

    def save_lc0_backlog(self):
        """Held probes and unfinished chains, after the lc0 server has
        exited. A chain cut short starts over from ply 0 next time. Plain
        dicts, so the file does not depend on where our classes live; the
        config is the current one at load."""
        specs = [{"fen": s.fen, "moves": s.moves, "meta": s.meta}
                 for s in self.lc0_hold + self.lc0_confirmer.unfinished_specs()]
        if not specs:
            return
        with open(self.lc0_backlog_path(), "wb") as f:
            pickle.dump(specs, f, protocol=pickle.HIGHEST_PROTOCOL)
        self.lc0_hold = []
        console.out(f"[runner] saved {len(specs)} lc0 probes to "
              f"{LC0_BACKLOG_FILE}", flush=True)

    def drain_lc0_specs(self):
        """Start a confirmation chain for each staged teacher probe. Nothing
        starts while a validation batch is out or the operator holds lc0; a
        draining run sends whatever is held so no probe is stranded."""
        if self.lc0_confirmer is None:
            return 0
        self.lc0_hold.extend(self.rescorer.lc0.take_specs())

        held_for_val = self.val_pending and not self.stop_signal_sent
        held = held_for_val or EXTERNAL in self.holds["lc0"]
        sent = 0
        if not held:
            for spec in self.lc0_hold:
                self.lc0_confirmer.submit(spec)
            sent = len(self.lc0_hold)
            self.lc0_hold = []
        self.recorder.lc0_lanes = self.lc0_router.lane_counts()
        self.recorder.lc0_ages = self.lc0_router.ages()
        self.recorder.lc0_resends = self.lc0_router.resends
        self.recorder.lc0_held = len(self.lc0_hold)
        self.recorder.lc0_paused = "lc0" in self.paused_kinds
        return sent

    def ingest_lc0_chains(self):
        if self.lc0_confirmer is None:
            return
        for meta in self.lc0_confirmer.take_done():
            self.rescorer.ingest_lc0_replay(meta)
            self.recorder.lc0_probes_done += 1

    def epoch_budget_reached(self):
        return bool(self.cfg.n_epochs) and self.current_epoch >= self.cfg.n_epochs

    def fleet_wanted(self):
        """True while the lineage still wants workers running."""
        if (self.stop_signal_sent
                or self.controls.stop.is_set()
                or self.controls.no_new_games.is_set()):
            return False
        if (self.is_quick_val and self.quick_val_started
                and self.game_q is not None and self.game_q.empty()):
            return False
        return not self.epoch_budget_reached()

    def maybe_respawn_workers(self):
        """Backfill the fleet after a crash.

        Nothing else replaces a dead worker: without this a long run loses
        them one by one and exits with budget left.
        """
        if not self.fleet_wanted():
            return 0

        now = time.monotonic()
        if now - self.last_respawn_at < RESPAWN_COOLDOWN_S:
            return 0

        # one per pass, so a fleet that lost several workers refills over
        # several cooldowns rather than storming the GPU at once
        for kind, target, spawn in (
            ("xc0", max(1, self.cfg.n_workers), self.spawn_worker),
            ("lc0", self.lc0_wanted(), self.spawn_lc0_server),
        ):
            # a fresh worker starts unpaused and would contend for the GPU
            # with whatever the pause was protecting; wait for the unpause
            if kind in self.paused_kinds or self.holds[kind]:
                continue
            if len(self.procs_of(kind)) >= target:
                continue
            self.last_respawn_at = now
            wid = spawn()
            if wid is None:
                return 0
            console.out(f"[runner] respawned {kind} worker {wid} "
                  f"(fleet {len(self.procs_of(kind))}/{target})", flush=True)
            return 1
        return 0

    def broadcast(self, cmd, kinds=None):
        for w in self.procs:
            if kinds is None or w["kind"] in kinds:
                w["msg_q"].put(cmd)

    def pause_workers(self, why, kinds=None):
        """Pause the named fleets (None = both), idempotently.

        Only kinds that are actually running are sent anything. An unpause
        delivered to a running worker is not a no-op -- the looper buffers it
        as unpause_queued and skips the *next* pause, playing straight through
        a retrain -- so state is tracked here and never re-sent. Callers go
        through hold/release; this is the sender underneath.
        """
        kinds = set(WORKER_KINDS) if kinds is None else set(kinds)
        todo = kinds - self.paused_kinds
        if not todo:
            return False
        self.broadcast("pause", todo)
        self.paused_kinds |= todo
        console.out(f"[runner] paused {'+'.join(sorted(todo))} ({why})", flush=True)
        return True

    def unpause_workers(self, why, kinds=None, epoch=None):
        """Release the named fleets (None = both). The message carries the
        model epoch, so workers tag games from the runner's count rather than
        counting pauses themselves."""
        kinds = set(WORKER_KINDS) if kinds is None else set(kinds)
        todo = kinds & self.paused_kinds
        if not todo:
            return False
        if epoch is None:
            epoch = self.current_epoch
        self.broadcast({"cmd": "unpause", "epoch": epoch}, todo)
        self.paused_kinds -= todo
        console.out(f"[runner] unpaused {'+'.join(sorted(todo))} ({why})", flush=True)
        return True

    def hold(self, kinds, reason):
        for k in kinds:
            self.holds[k].add(reason)
        self.reconcile(reason)

    def release(self, kinds, reason, epoch=None):
        for k in kinds:
            self.holds[k].discard(reason)
        self.reconcile(reason, epoch=epoch)

    def reconcile(self, why, epoch=None):
        """Bring the fleets and the xc0 server in line with the holds. A kind
        runs only once every reason on it is gone, which is what lets an
        operator hold outlive a retrain, and a retrain hold outlive an
        operator unpause typed while it trains."""
        held = {k for k in WORKER_KINDS if self.holds[k]}
        self.pause_workers(why, held)
        self.unpause_workers(why, set(WORKER_KINDS) - held, epoch=epoch)
        if EXTERNAL in self.holds["lc0"] and self.procs_of("lc0"):
            self.tear_down_fleet("lc0")
            console.out("[runner] lc0 workers torn down, probes held in the runner",
                  flush=True)
        self.sync_xc0_server()

    def xc0_idle(self):
        """True while the xc0 fleet is held or paused, or a retrain is in
        flight; one flag, so overlapping windows count once."""
        return (self.retrain_worker is not None or bool(self.holds["xc0"])
                or "xc0" in self.paused_kinds)

    def describe_holds(self, kind):
        return "+".join(sorted(self.holds[kind])) or "none"

    def tear_down_fleet(self, kind):
        """Terminate a fleet's processes so all of their GPU memory, CUDA
        context included, goes back. Queued specs stay on the runner's queue;
        only games in flight are lost. maybe_respawn_workers rebuilds the
        fleet once the kind is unpaused."""
        for w in self.procs_of(kind):
            w["stop_ev"].set()
            try:
                w["p"].terminate()
            except Exception:
                pass
        self.procs = [w for w in self.procs if w["kind"] != kind]

    def respawn_lc0_workers(self, why="operator"):
        """Pause, tear down and rebuild the lc0 server from a fresh read of
        lc0_replay_config.yaml -- the only way its search params take effect
        without a full run restart. Outstanding requests go to the new
        server. Any other hold on lc0 survives: the rebuilt server comes up
        when that clears."""
        if self.lc0_router is None:
            console.out("[runner] respawn lc0: no lc0 server configured", flush=True)
            return
        self.hold({"lc0"}, RESPAWN)
        self.tear_down_fleet("lc0")
        self.lc0_cfg = create_lc0_replay_config(self.cfg)
        self.lc0_modes = lc0_mode_configs(self.cfg)
        self.rescorer.lc0.cfg = self.lc0_cfg
        self.holds["lc0"].discard(RESPAWN)
        if self.holds["lc0"]:
            console.out(f"[runner] lc0 rebuilt from yaml, still held "
                  f"({self.describe_holds('lc0')}); it comes up on release",
                  flush=True)
            return
        # torn down, so there is nothing to unpause: the fleet starts fresh
        self.paused_kinds.discard("lc0")
        self.spawn_lc0_server()
        console.out(f"[runner] respawned lc0 server ({why})", flush=True)

    def respawn_xc0_workers(self, why="operator"):
        """Pause, tear down and rebuild the xc0 fleet and its inference server
        from a fresh read of the run yaml -- the only way spawn-time params
        like batch size, encoding or the net take effect without a full run
        restart. Any other hold on xc0 survives, as for lc0."""
        self.hold({"xc0"}, RESPAWN)
        self.tear_down_fleet("xc0")
        self.stop_xc0_server()
        self.reload_config()
        self.holds["xc0"].discard(RESPAWN)
        if self.holds["xc0"]:
            # sync_xc0_server brings server and fleet up on release
            console.out(f"[runner] xc0 rebuilt from yaml, still held "
                  f"({self.describe_holds('xc0')}); it comes up on release",
                  flush=True)
            return
        self.paused_kinds.discard("xc0")
        if self.server_enabled():
            self.start_xc0_server()
        for _ in range(max(1, self.cfg.n_workers)):
            self.spawn_worker()
        console.out(f"[runner] respawned xc0 fleet ({why})", flush=True)

    def server_enabled(self):
        return bool(self.cfg.infer_server_threads)

    def server_load_cmd(self):
        # reload_config's prepare_trt points these at the current engine
        return {"cmd": "load", "onnx": self.cfg.onnx_path,
                "model_name": self.cfg.trt_model_name,
                "trt_dir": self.cfg.trt_cache}

    def server_send(self, cmd):
        try:
            self.xc0_server["ctrl"].send(cmd)
        except OSError:
            # a dead server; check_xc0_server picks it up
            pass

    def start_xc0_server(self):
        """Spawn the server on the current engine and wait for its slots.
        The runner keeps only the worker-side pipe ends (for respawns), so a
        dead server breaks every worker's pipe and they exit, not hang."""
        cfg = self.cfg
        # one slot per worker plus the retrain worker's
        n = max(1, cfg.n_workers) + RETRAIN_SLOTS
        reqs = [self.ctx.Pipe(duplex=False) for _ in range(n)]
        reps = [self.ctx.Pipe(duplex=False) for _ in range(n)]
        ctrl_r, ctrl_w = self.ctx.Pipe(duplex=False)
        ready_q = self.ctx.Queue()
        ready_ev, release_ev = self.ctx.Event(), self.ctx.Event()
        spec = {"max_bs": cfg.macro_batch, "n_threads": cfg.infer_server_threads}
        p = self.ctx.Process(
            target=server_main,
            args=(spec, self.server_load_cmd(), [r for r, _ in reqs],
                  [w for _, w in reps], ctrl_r, ready_q, ready_ev, release_ev),
            daemon=True,
        )
        p.start()
        self.worker_procs.append(p)
        for r, _ in reqs:
            r.close()
        for _, w in reps:
            w.close()
        ctrl_r.close()

        deadline = time.monotonic() + SERVER_WAIT_S
        while True:
            try:
                descs = ready_q.get(timeout=1.0)
                break
            except queue.Empty:
                if not p.is_alive() or time.monotonic() > deadline:
                    p.terminate()
                    raise RuntimeError(
                        f"[runner] xc0 server never came up "
                        f"(exitcode={p.exitcode})")
        self.xc0_server = {"p": p, "ctrl": ctrl_w, "ready_ev": ready_ev,
                           "release_ev": release_ev, "loaded": True}
        self.xc0_slots = [{**d, "req": rq[1], "rep": rp[0], "owner": None}
                          for d, rq, rp in zip(descs, reqs, reps)]
        self.retrain_slots = self.xc0_slots[-RETRAIN_SLOTS:]
        del self.xc0_slots[-RETRAIN_SLOTS:]
        console.out(f"[runner] xc0 server up, {cfg.infer_server_threads} sessions, "
              f"{n - RETRAIN_SLOTS} worker slots + {RETRAIN_SLOTS} retrain", flush=True)

    def stop_xc0_server(self):
        s = self.xc0_server
        if s is None:
            return
        self.server_send({"cmd": "stop"})
        s["p"].join(timeout=30)
        if s["p"].is_alive():
            s["p"].terminate()
            s["p"].join(timeout=5)
        if not s["p"].is_alive():
            close_proc(s["p"], self.worker_procs)
        for slot in self.xc0_slots + self.retrain_slots:
            slot["req"].close()
            slot["rep"].close()
        s["ctrl"].close()
        self.xc0_server = None
        self.xc0_slots = []
        self.retrain_slots = []

    def take_xc0_slot(self, wid):
        """A slot with no live owner. Its last reply, if the owner died
        mid-call, is ignored by the new worker's seq check."""
        if self.xc0_server is None:
            return None
        live = {w["id"] for w in self.procs_of("xc0") if w["p"].is_alive()}
        for slot in self.xc0_slots:
            if slot["owner"] not in live:
                slot["owner"] = wid
                return {k: v for k, v in slot.items() if k != "owner"}
        console.out("[runner] no free inference-server slot (n_workers grew?); "
              "respawn xc0 to resize", flush=True)
        return None

    def retrain_remote(self):
        """The retrain worker's slots, or None when the server is not serving."""
        s = self.xc0_server
        if s is None or not s["p"].is_alive() or not s["loaded"] or self.holds["xc0"]:
            return None
        return [{k: v for k, v in slot.items() if k != "owner"}
                for slot in self.retrain_slots]

    def xc0_parked(self):
        return all(w["release_ev"].is_set() for w in self.procs_of("xc0")
                   if w["p"].is_alive())

    def sync_xc0_server(self):
        """Server sessions follow the xc0 holds. Held: release once every live
        xc0 worker has parked -- a worker blocked on a reply never reaches
        its pause check if the sessions are already gone. Unheld: load, or
        bring server and fleet back after a crash or a held respawn."""
        if not self.server_enabled():
            return
        s = self.xc0_server
        if self.holds["xc0"]:
            if s is not None and s["loaded"] and self.xc0_parked():
                self.server_send({"cmd": "release"})
                s["loaded"] = False
            return
        if s is None:
            now = time.monotonic()
            if now - self.last_server_start < RESPAWN_COOLDOWN_S:
                return
            self.last_server_start = now
            try:
                self.start_xc0_server()
            except RuntimeError as e:
                console.out(f"{e}; retrying in {RESPAWN_COOLDOWN_S:.0f}s", flush=True)
                return
            missing = max(1, self.cfg.n_workers) - len(self.procs_of("xc0"))
            for _ in range(missing):
                self.spawn_worker()
        elif not s["loaded"]:
            self.server_send(self.server_load_cmd())
            s["loaded"] = True

    def wait_xc0_server_released(self, timeout_s=SERVER_WAIT_S):
        s = self.xc0_server
        if s is None or not s["p"].is_alive():
            return True
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            self.sync_xc0_server()
            if s["release_ev"].is_set():
                return True
            time.sleep(0.1)
        console.out("[runner] xc0 server did not release in time", flush=True)
        return False

    def check_xc0_server(self):
        """A dead server takes the fleet with it: workers' pipes break and
        they exit. Clear both; sync_xc0_server restarts them once unheld."""
        s = self.xc0_server
        if s is None or s["p"].is_alive():
            return
        console.out(f"[runner] xc0 server died (exitcode={s['p'].exitcode}), "
              f"restarting it and the xc0 fleet", flush=True)
        self.tear_down_fleet("xc0")
        self.stop_xc0_server()
        # the fleet is gone, so there is nothing to unpause
        self.paused_kinds.discard("xc0")
        self.sync_xc0_server()

    def top_up_queue(self, target=None):
        """Keep the queue shallow. Depth is what keeps validation batches
        from queueing behind selfplay -- see GAME_QUEUE_TARGET. The startup
        fill passes a deeper target so the fleet reaches capacity at once
        instead of over several loop passes."""
        if self.stop_signal_sent or self.controls.no_new_games.is_set() or self.is_quick_val:
            return 0
        if self.val_draining_to_workers:
            if not self.game_q.empty():
                return 0
            self.val_draining_to_workers = False

        if self.epoch_budget_reached():
            console.out(f"[runner] epoch budget {self.cfg.n_epochs} reached, draining",
                  flush=True)
            self.broadcast("drain_and_stop", {"xc0"})
            self.stop_signal_sent = True
            return 0

        target = GAME_QUEUE_TARGET if target is None else target
        added = 0
        while self.game_q.qsize() < target:
            spec = self.game_gen.next_game()
            # vs_stockfish goes to the SF worker; with sf_q full, redraw
            while spec is not None and spec.meta.get("vs_stockfish") and (
                    self.sf_q.qsize() >= SF_QUEUE_TARGET):
                spec = self.game_gen.next_game()
            if spec is None:
                break
            (self.sf_q if spec.meta.get("vs_stockfish") else self.game_q).put(spec)
            added += 1

        self.total_queued += added
        return added

    def maybe_start_validation(self):
        """Fire on the retrain cadence. A batch is a discrete, non-overlapping
        set: the ladder counts runs, not games, so overlapping windows would
        advance depth roughly twice as fast."""
        if self.stop_signal_sent:
            return
        if self.is_quick_val:
            if self.quick_val_started:
                return
            self.quick_val_started = True
        else:
            every = self.cfg.validate_every_n_retrains
            if not every or self.current_epoch % every:
                return
            if self.last_validated_epoch == self.current_epoch:
                return
            if (self.current_epoch == 0
                    and self.total_games < self.cfg.validation_warmup_games):
                return
        if self.val_pending:
            self.close_partial_validation_batch("superseded by next cadence")

        n_pairs = max(1, self.cfg.validation_games_per_batch // 2)
        specs = self.game_gen.validation_games(
            cfg=self.val_cfg, n_pairs=n_pairs)
        if not specs:
            console.out("[validation] no specs generated, skipping", flush=True)
            return

        # validation starts on a clean TT across the SFServer pool
        self.sf_server.clear_hash()
        for spec in specs:
            self.game_q.put(spec)

        # validation counts against the games budget the same as selfplay,
        # so the two sides of total_queued/total_games agree
        self.total_queued += len(specs)
        self.val_pending = len(specs)
        self.val_draining_to_workers = True
        self.val_rows = []
        self.val_batch_started_at = time.monotonic()
        # a retrain can land mid-batch, so the stamp is taken here, not at
        # finish, and every row in the batch belongs to this epoch
        self.val_batch_epoch = self.current_epoch
        self.last_validated_epoch = self.current_epoch
        console.out(f"[validation] batch of {len(specs)} queued at epoch "
              f"{self.current_epoch}, sf_depth "
              f"{self.val_cfg.sf_validation_depth}",
              flush=True)
        print_validation_info(self.val_cfg)

    def finish_validation_batch(self):
        """Complete batch only. Writes one history row, then rebuilds the
        validation config so a bump actually reaches the next batch -- the
        bump is recorded to history, never onto the live cfg."""
        rows, self.val_rows = self.val_rows, []
        self.val_pending = 0
        self.val_batch_started_at = None

        build_validation_summary_from_rows(
            rows, self.val_cfg, model_epoch=self.val_batch_epoch)
        self.val_cfg = create_validation_config(
            self.cfg, self.val_yaml_path, verbose=False)
        self.sync_sf_depth()
        if self.is_quick_val:
            console.out("[validation] quick_validation complete -- stopping", flush=True)
            self.broadcast("drain_and_stop", {"xc0"})
            self.stop_signal_sent = True
            self.quick_val_done = True

    def close_partial_validation_batch(self, why):
        """Summarise whatever came back. The batch is colour-imbalanced, so
        score is biased and consec_over_50 may be reset by a truncated
        result -- accepted rather than losing the reading entirely. Nothing
        came back at all means there is nothing to summarise."""
        console.out(f"[validation] closing partial batch ({why}), "
              f"{self.val_pending} never returned, "
              f"summarising {len(self.val_rows)}", flush=True)
        if not self.val_rows:
            self.val_pending = 0
            self.val_batch_started_at = None
            return
        self.finish_validation_batch()

    def maybe_expire_validation(self):
        if not self.val_pending or self.val_batch_started_at is None:
            return
        elapsed = time.monotonic() - self.val_batch_started_at
        if elapsed >= self.cfg.validation_max_minutes * 60:
            self.close_partial_validation_batch(
                f"timed out after {elapsed / 60:.0f} min")

    def drain_results(self):
        """Route finished games. Validation metas are counted here: the
        validation config pins min_game_length to 1, so they cannot vanish
        through the looper's short-game filter and a plain counter is
        honest."""
        for msg in drain_queue(self.telemetry_q):
            self.recorder.ingest_telemetry(msg)

        for game in drain_queue(self.recent_q):
            meta = game["meta"]
            scenario = meta.get("scenario")

            self.recorder.ingest_recents(game)
            if not self.is_quick_val:
                self.update_game_index(meta)
            self.finished_games.append(game)
            self.total_games += 1
            if scenario == "vs_stockfish":
                self.sync_sf_depth()

            # only collect while a batch is actually live, so a straggler
            # arriving after one closed cannot land in the next one's buffer
            if scenario == "paired_validation" and self.val_pending:
                self.val_rows.append(meta)
                self.val_pending -= 1
                if self.val_pending == 0:
                    self.finish_validation_batch()

        self.recorder.lc0_audit_ema = self.rescorer.lc0.audit_ema
        self.recorder.lc0_audit_n = self.rescorer.lc0.audit_n
        self.recorder.lc0_confirm_n = self.rescorer.lc0.confirm_n
        self.recorder.lc0_confirm_ok = self.rescorer.lc0.confirm_ok
        self.recorder.maybe_log_results()

    def update_game_index(self, game):
        game["beat_sf"] = False
        if game.get("vs_stockfish"):
            result = game["result"]
            sf_white = game["stockfish_color"]
            game["beat_sf"] = bool(
                (result > 0 and not sf_white) or (result < 0 and sf_white))

        game = make_jsonable(game)
        idx_file = self.layout.game_index_staging_file
        os.makedirs(os.path.dirname(idx_file), exist_ok=True)
        with open(idx_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(game, ensure_ascii=False) + '\n')

    def tick_rescorer(self):
        while self.finished_games:
            self.rescorer.submit(pull_pkl(self.finished_games.popleft()))
        self.rescorer.tick()
        self.scale_sf()
        self.recorder.training_queue = self.rescorer.training_data_size

    def scale_sf(self):
        """Sync rescorer backlog & movetime with unified SFServer."""
        backlog = len(self.rescorer.intake) + len(self.rescorer.pending)
        self.sf_server.set_rescore_backlog(backlog)
        self.rescorer.current_movetime_ms = self.sf_server.movetime_ms

    def check_retrain(self):
        self.maybe_launch_retrain()
        self.poll_retrain()

    def maybe_launch_retrain(self):
        if self.is_quick_val:
            return
        if self.retrain_worker is not None:
            return
        # an operator retrain or xc0 hold blocks retraining, and with it
        # validation, which hangs off poll_retrain. An lc0 hold does not.
        if EXTERNAL in self.holds["retrain"] | self.holds["xc0"]:
            return
        # the validation batch finishes on the model it started on
        if self.val_pending:
            return
        primary = rb.list_shard_files(self.layout.primary_buffer_dir)
        if len(primary) < rb.PRIMARY_TRIGGER_SHARDS:
            return
        if (self.retrain_failed_at_shards is not None
                and len(primary) <= self.retrain_failed_at_shards):
            return

        msg_q = self.ctx.Queue()
        result_q = self.ctx.Queue()
        p = self.ctx.Process(
            target=run_retrain_worker,
            args=(self.layout.root, msg_q, result_q, self.current_epoch,
                  self.retrain_remote()),
            daemon=True,
        )
        p.start()
        # both up front; the worker consumes them in order
        msg_q.put({"cmd": "preload"})
        msg_q.put({"cmd": "start"})
        self.retrain_worker = {
            "p": p, "msg_q": msg_q, "result_q": result_q,
            "go_wait_since": None, "launch_shards": len(primary),
        }
        console.out(f"[retrain] launched at {len(primary)}/"
              f"{rb.PRIMARY_TRIGGER_SHARDS}", flush=True)
        # lc0 gives up its compute to the prediction pass; xc0 plays on
        self.hold({"lc0"}, RETRAIN)
        self.rescorer.reset_writer()

    def px_path(self, name):
        os.makedirs(PX_DIR, exist_ok=True)
        return os.path.join(PX_DIR, name)

    def pause_playxerces(self):
        with open(self.px_path(PX_PAUSE_FLAG), "w"):
            pass

    def unpause_playxerces(self):
        try:
            os.remove(self.px_path(PX_PAUSE_FLAG))
        except FileNotFoundError:
            pass

    def px_external(self):
        return os.path.exists(self.px_path(PX_EXTERNAL_FLAG))

    def set_px_external(self, on):
        """The operator's playxerces pause. Same file pausectl.py writes,
        so either tool sets or clears it; the retrain flag is separate."""
        path = self.px_path(PX_EXTERNAL_FLAG)
        if on:
            with open(path, "w"):
                pass
        else:
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
        console.out(f"[cmd] playxerces {'paused' if on else 'released'} "
              f"(external)", flush=True)

    def playxerces_holds_gpu(self):
        try:
            age = time.time() - os.path.getmtime(self.px_path(PX_HEARTBEAT))
        except OSError:
            return False
        return (age < PX_HEARTBEAT_STALE_S
                and not os.path.exists(self.px_path(PX_RELEASED_FLAG)))

    def maybe_send_retrain_go(self):
        """Let the paused retrain allocate once every live worker and
        playxerces have dropped their GPU sessions, or after
        RETRAIN_RELEASE_TIMEOUT_S regardless."""
        rw = self.retrain_worker
        since = rw["go_wait_since"]
        if since is None:
            return
        self.sync_xc0_server()
        held = [w["id"] for w in self.procs
                if w["p"].is_alive() and not w["release_ev"].is_set()]
        srv = self.xc0_server
        if (srv is not None and srv["p"].is_alive()
                and not srv["release_ev"].is_set()):
            held.append("xc0_server")
        if self.playxerces_holds_gpu():
            held.append("playxerces")
        waited = time.monotonic() - since
        if held and waited < RETRAIN_RELEASE_TIMEOUT_S:
            return
        if held:
            console.out(f"[retrain] {', '.join(held)} still holding the GPU after "
                  f"{waited:.0f}s, training anyway", flush=True)
        else:
            console.out(f"[retrain] fleet released GPU in {waited:.1f}s", flush=True)
        rw["msg_q"].put({"cmd": "go"})
        rw["go_wait_since"] = None

    def poll_retrain(self):
        if self.retrain_worker is None:
            return
        self.maybe_send_retrain_go()
        p = self.retrain_worker["p"]
        try:
            result = self.retrain_worker["result_q"].get_nowait()
        except queue.Empty:
            if p.is_alive():
                return
            # dead with nothing queued: a native crash, fail it so workers unpause
            try:
                result = self.retrain_worker["result_q"].get(timeout=2.0)
            except queue.Empty:
                result = {"cmd": "retrain_done", "ok": False,
                          "error": f"worker died, exitcode={p.exitcode}"}
        if result is None:
            return

        if result["cmd"] == "retrain_ready":
            # worker-side validation is done and predictions are on disk;
            # playxerces, then both fleets (the xc0 server releases once its
            # workers park); it trains on "go"
            self.pause_playxerces()
            self.hold(WORKER_KINDS, RETRAIN)
            console.hold()
            now_mono = time.monotonic()
            self.retrain_worker["go_wait_since"] = now_mono
            self.retrain_worker["paused_at"] = now_mono
            return

        if result["cmd"] != "retrain_done":
            return

        ok = result.get("ok")
        err = result.get("error")
        console.out(f"[retrain] done ok={ok}" + (f" error={err}" if err else ""), flush=True)
        p.join(timeout=15.0)
        if p.is_alive():
            p.terminate()
            console.out("[retrain] worker did not exit, terminated", flush=True)

        if ok:
            self.retrain_failed_at_shards = None
            # reload_config deletes and rebuilds the .engine file, so the fleet
            # and the xc0 server must have dropped their sessions first.
            if not all(RETRAIN in self.holds[k] for k in WORKER_KINDS):
                self.hold(WORKER_KINDS, RETRAIN)
                time.sleep(WORKER_PAUSE_SETTLE_S)
            self.wait_xc0_server_released()

            self.reload_config()
            self.sf_server.update_config(self.cfg)
            self.rescorer.current_movetime_ms = self.sf_server.movetime_ms
            self.check_sf_owner()

            self.release(WORKER_KINDS, RETRAIN, epoch=self.current_epoch + 1)
            paused_at = self.retrain_worker.get("paused_at")
            if paused_at is not None:
                paused_s = time.monotonic() - paused_at
                console.out(f"[retrain] players paused {paused_s:.1f}s "
                            f"(retrain + TRT reload)", flush=True)
            self.unpause_playxerces()
        else:
            self.retrain_failed_at_shards = self.retrain_worker.get("launch_shards")
            # Weights did not change on a failed retrain: skip TRT rebuild and
            # just release any holds if retrain_ready had already paused the fleet.
            if any(RETRAIN in self.holds[k] for k in WORKER_KINDS):
                self.release(WORKER_KINDS, RETRAIN, epoch=self.current_epoch)
            self.unpause_playxerces()
            console.out(f"[retrain] failed: {result.get('error')} -- epoch stays "
                  f"{self.current_epoch}, no csv rows written "
                  f"(waiting for >{self.retrain_failed_at_shards} primary shards to retry)",
                  flush=True)

        # disk is the one source of truth for the epoch
        self.current_epoch = next_model_epoch(self.layout.eval_overall_csv)
        self.recorder.n_retrains = self.current_epoch
        self.retrain_worker = None
        console.release()

        self.save_buffers()
        self.maybe_start_validation()
        if self.epoch_budget_reached() and not self.stop_signal_sent and not self.validation_active:
            console.out(f"[runner] epoch budget {self.cfg.n_epochs} reached, draining",
                  flush=True)
            self.broadcast("drain_and_stop", {"xc0"})
            self.stop_signal_sent = True

    def handle_commands(self):
        c = self.controls
        if c.no_new_games.is_set():
            c.no_new_games.clear()
            if not self.stop_signal_sent:
                self.broadcast("drain_and_stop", {"xc0"})
                self.stop_signal_sent = True
                dropped = len(drain_queue(self.game_q))
                console.out(f"[cmd] no new games -- dropped {dropped} queued, "
                      f"queue frozen", flush=True)

        if c.pause.is_set():
            c.pause.clear()
            kinds, c.pause_kinds = c.pause_kinds, set()
            if "px" in kinds:
                kinds.discard("px")
                self.set_px_external(True)
            already = {k for k in kinds & set(WORKER_KINDS)
                       if k in self.paused_kinds}
            if kinds:
                self.hold(kinds, EXTERNAL)
            for k in sorted(already):
                console.out(f"[cmd] {k} already paused, operator hold added "
                      f"(now {self.describe_holds(k)})", flush=True)
            if "retrain" in kinds:
                note = (" (the one in flight finishes)"
                        if self.retrain_worker is not None else "")
                console.out(f"[cmd] retraining held{note}", flush=True)

        # cleared whether or not anything was paused: left set it would latch
        # and cancel the next pause on the following pass
        if c.unpause.is_set():
            c.unpause.clear()
            kinds, c.unpause_kinds = c.unpause_kinds, set()
            if "px" in kinds:
                kinds.discard("px")
                self.set_px_external(False)
            if kinds:
                self.release(kinds, EXTERNAL)
            if "retrain" in kinds:
                console.out("[cmd] retraining released", flush=True)
            # only the operator's reason goes; anything else keeps it held
            for k in sorted(kinds & set(WORKER_KINDS)):
                if self.holds[k]:
                    console.out(f"[cmd] {k} operator hold dropped, still held by "
                          f"{self.describe_holds(k)}", flush=True)

        if c.respawn_lc0.is_set():
            c.respawn_lc0.clear()
            self.respawn_lc0_workers("operator")

        if c.respawn_xc0.is_set():
            c.respawn_xc0.clear()
            self.respawn_xc0_workers("operator")

        if c.end_validation.is_set():
            c.end_validation.clear()
            if self.val_pending:
                self.broadcast("end_validation", kinds={"xc0"})
                console.out(f"[validation] wrapping up {self.val_pending} pending "
                      f"games", flush=True)
            else:
                console.out("[validation] no batch live", flush=True)

        if c.full_clear.is_set():
            c.full_clear.clear()
            self.full_clear()

        while c.add_sf_n > 0:
            c.add_sf_n -= 1
            self.sf_server.add_worker("operator")

        while c.kill_sf_n > 0:
            c.kill_sf_n -= 1
            self.sf_server.retire_worker("operator")

        if c.save_training_data.is_set():
            c.save_training_data.clear()
            self.save_training_snapshot()

        if c.status.is_set():
            c.status.clear()
            self.report()

    def full_clear(self):
        """Drop every operator hold and return the SF fleet to the config.

        A retrain in flight owns its own pause; releasing that would put the
        workers back on the GPU underneath it, so the hold is dropped and the
        unpause is left to the retrain's own completion path.
        """
        held = {k for k in HOLD_KINDS if EXTERNAL in self.holds[k]}
        self.release(held, EXTERNAL)
        for k in sorted(set(WORKER_KINDS) & held):
            if self.holds[k]:
                console.out(f"[cmd] full clear: {k} still held by "
                      f"{self.describe_holds(k)}", flush=True)

        self.sf_server.reset_workers("full clear")

    def save_training_snapshot(self):
        data = list(self.rescorer.buffered_records())
        n = self.controls.save_training_data_n
        if n and n < len(data):
            data = random.sample(data, n)
        name = f"training_snapshot_{int(time.time())}.pkl"
        with open(os.path.join(self.layout.root, name), "wb") as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
        console.out(f"[cmd] saved {len(data)} samples to {name}", flush=True)

    def run(self):
        self.setup()
        self.spawn_workers()
        self.initial_fill()
        try:
            # the run is over only once the budget is spent, every game has
            # been played, the rescorer has nothing left, and no retrain is in
            # flight. Staying in the loop for the backlog is what lets a
            # retrain that comes due during the final drain still fire; a dead
            # SF thread surfaces as a raise out of tick, not a hang.
            while (self.procs
                   or self.fleet_wanted()
                   or self.retrain_worker is not None
                   or self.rescore_outstanding()):
                if self.controls.stop.is_set():
                    self.procs = check_and_reap_procs(
                        self.procs, self.worker_procs, request_stop=True)
                    break

                self.recorder.set_idle(self.xc0_idle())
                self.handle_commands()
                self.procs = check_and_reap_procs(
                    self.procs, self.worker_procs,
                    crash_log_path=self.crash_log_path)
                self.tend_lc0_router()
                self.check_xc0_server()
                self.sync_xc0_server()
                self.maybe_respawn_workers()

                self.top_up_queue()
                self.drain_lc0_specs()
                self.ingest_lc0_chains()
                self.drain_results()
                self.maybe_expire_validation()
                self.tick_rescorer()
                self.check_retrain()
                if self.current_epoch == 0 and self.last_validated_epoch != 0:
                    self.maybe_start_validation()
                time.sleep(0.05)
            return 0 if not self.controls.stop.is_set() else 1
        finally:
            self.shutdown()

    def tend_lc0_router(self):
        """Drop reply queues of workers that have exited, and resend any
        request past LC0_REQUEST_TIMEOUT_S. On a draining run, the lc0 server
        is told to drain once the last xc0 worker has exited."""
        r = self.lc0_router
        if r is None:
            return
        if (self.stop_signal_sent and not self.lc0_stop_sent
                and not self.procs_of("xc0")):
            self.broadcast("drain_and_stop", {"lc0"})
            self.lc0_stop_sent = True
        live = {w["id"] for w in self.procs_of("xc0")} | {LC0_RUNNER_CLIENT}
        r.prune_clients(live)
        n = r.resend_stale()
        if n:
            console.out(f"[runner] resent {n} stale lc0 requests", flush=True)

    def initial_fill(self):
        """Seed the queue in priority order: probes, validation, selfplay.

        The queue is FIFO, so this order is the only thing deciding what the
        workers see first. Probes lead because they are single-move -- workers
        churn them fast, so the SF rescore threads have work from the first
        seconds instead of idling until full games land. Validation follows,
        which also staggers the Stockfish engines: workers reach the first
        validation game at slightly different times rather than all spinning
        one up at once.

        Selfplay fills deeper than the steady-state target: every worker slot
        is empty right now, so the shallow target would take several loop
        passes to bring the fleet up to capacity.
        """
        self.maybe_start_validation()
        if not self.is_quick_val:
            self.top_up_queue(
                target=self.cfg.n_workers * self.cfg.games_at_once
                + GAME_QUEUE_TARGET
            )

    def report(self):
        elapsed = time.time() - self.started_at
        # rate is this process's own games; total_games is seeded from disk,
        # so using it would divide a whole run's output by one session's clock
        this_run = self.total_games - self.games_at_start
        gph = 3600 * this_run / elapsed if elapsed else 0.0
        epoch_str = (f"epoch {self.current_epoch}/{self.cfg.n_epochs}"
                     if self.cfg.n_epochs else f"epoch {self.current_epoch}")
        console.out(f"[runner] {format_time(elapsed)} | {this_run:,} games this "
              f"session ({gph:.1f}/hr) | {self.total_games:,} total | {epoch_str}", flush=True)

        fleets = []
        for kind, target in (("xc0", max(1, self.cfg.n_workers)),
                             ("lc0", self.lc0_wanted())):
            state = "paused" if kind in self.paused_kinds else "running"
            if self.holds[kind]:
                state += f"({self.describe_holds(kind)})"
            fleets.append(f"{kind} {len(self.procs_of(kind))}/{target} {state}")
        if self.xc0_server is not None:
            loaded = "loaded" if self.xc0_server["loaded"] else "released"
            fleets.append(f"xc0 server {loaded}")
        px = "paused(external)" if self.px_external() else "free"
        fleets.append(f"px {px}")
        console.out(f"[status]  {' | '.join(fleets)}", flush=True)

        backlog = len(self.rescorer.intake) + len(self.rescorer.pending)
        st = self.sf_server.stats()
        o = st["outstanding"]
        d = st["done"]
        console.out(
            f"[status]  sf {st['workers']} unified at {self.rescorer.current_movetime_ms}ms | "
            f"out v={o[PRIO_VAL]}/vs={o[PRIO_VS]}/rs={o[PRIO_RESCORE]} | "
            f"done v={d[PRIO_VAL]}/vs={d[PRIO_VS]}/rs={d[PRIO_RESCORE]} | "
            f"retries={st['retries']} fail={st['failures']} | backlog {backlog}",
            flush=True,
        )

        if self.retrain_worker is not None:
            retrain = "in flight"
        elif EXTERNAL in self.holds["retrain"] | self.holds["xc0"]:
            retrain = "blocked by operator pause"
        else:
            retrain = "idle"
        console.out(f"[status]  retrain {retrain} | epoch {self.current_epoch}",
              flush=True)

    def shutdown(self):
        if self.retrain_worker is not None and self.retrain_worker["p"].is_alive():
            self.retrain_worker["p"].terminate()
        # never leave the website paused behind a run that has exited
        self.unpause_playxerces()
        if self.val_pending:
            self.close_partial_validation_batch("shutdown")

        # Only on a stop. The run loop will not exit on its own until
        # rescore_outstanding() is zero, so draining the natural path again
        # here would always be a no-op.
        if self.controls.stop.is_set():
            self.drain_rescorer(STOP_DRAIN_S)

        self.ingest_lc0_chains()
        self.rescorer.push_analyzed()
        # after the drain, never before: pending only empties as these threads
        # return results
        if self.sf_server is not None:
            self.sf_server.close()
        if not self.is_quick_val:
            n = self.rescorer.training_data_size
            if n:
                path = self.save_buffers()
                console.out(f"[runner] saved {n} samples to "
                      f"{os.path.basename(path)}",
                      flush=True)
            self.rescorer.close()
        self.stop_workers()
        self.report()

    def rescore_outstanding(self):
        """Games still owed a Stockfish pass, anywhere in the pipeline."""
        return (len(self.finished_games) + len(self.rescorer.intake)
                + len(self.rescorer.pending))

    def drain_rescorer(self, timeout_s=STOP_DRAIN_S):
        """Finish the SF work already in flight before exiting.

        The rescorer never signals "done" -- it is drained when the four
        collections below are empty. pending only empties as the SF threads
        return results, so a dead thread would spin here forever: hence the
        deadline, which reports what it gave up on rather than hanging.
        """
        deadline = time.monotonic() + timeout_s
        while True:
            self.tick_rescorer()
            outstanding = self.rescore_outstanding()
            if not outstanding:
                return True
            if time.monotonic() > deadline:
                console.out(f"[runner] rescore drain timed out, {outstanding} "
                      f"games unfinished", flush=True)
                return False
            time.sleep(0.1)

    def stop_workers(self, max_wait_s=15.0):
        deadline = None if max_wait_s is None else time.monotonic() + max_wait_s
        self.procs = check_and_reap_procs(
            self.procs, self.worker_procs, request_stop=True)
        while self.procs and (deadline is None or time.monotonic() < deadline):
            self.procs = check_and_reap_procs(
                self.procs, self.worker_procs, request_stop=True)
            time.sleep(0.05)

        for w in self.procs:
            if w["p"].is_alive():
                w["p"].terminate()
        for w in list(self.procs):
            w["p"].join(timeout=2.0)
            if not w["p"].is_alive():
                close_proc(w["p"], self.worker_procs)
        self.procs = [w for w in self.procs if w["p"].is_alive()]
        self.stop_xc0_server()

        if self.lc0_confirmer is not None:
            self.save_lc0_backlog()
        for q in (self.recent_q, self.telemetry_q, self.game_q, self.sf_q):
            if q is not None:
                q.cancel_join_thread()
                q.close()


def parse_paths(run_tag):
    run_dir = os.path.join(SP_DIR, run_tag)
    if not os.path.isdir(run_dir):
        raise Exception(f"[error] run dir not found: {run_dir}")

    yaml_path = None
    for nm in ("config.yaml", "config.yml"):
        candidate = os.path.join(run_dir, nm)
        if os.path.exists(candidate):
            yaml_path = candidate
            break
    if yaml_path is None:
        raise Exception(f"[error] no config.yaml or config.yml in {run_dir}")

    base_cfg = Config.from_yaml(yaml_path)
    val_yaml_path = os.path.join(run_dir, "validation_config.yaml")
    return base_cfg, yaml_path, val_yaml_path


def run_roundless(run_tag, quick_validation=False):
    """Entry point. scripts/run_selfplay.py is a shim over this.

    Exits with os._exit once shutdown has saved everything: a normal
    interpreter exit joins queue feeder threads and child processes, and
    one that never finishes keeps the process alive after a stop."""
    code = 1
    try:
        code = run_runner(run_tag, quick_validation=quick_validation)
    except BaseException:
        traceback.print_exc()
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)


def run_runner(run_tag, quick_validation=False):
    base_cfg, yaml_path, val_yaml_path = parse_paths(run_tag)
    if quick_validation:
        base_cfg.quick_validation = True
    controls = Controls()
    runner = SelfPlayRunner(
        run_tag, base_cfg, yaml_path, val_yaml_path, controls=controls)

    # an installed handler stops SIGINT from raising KeyboardInterrupt, so
    # these are what make Ctrl-C reach the runner at all
    def on_signal(signum=None, frame=None):
        console.out("[signal] stop requested", flush=True)
        controls.stop.set()

    signal.signal(signal.SIGINT, on_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, on_signal)
    threading.Thread(
        target=stdin_listener,
        args=(controls, runner.worker_procs),
        daemon=True,
    ).start()
    return runner.run()
