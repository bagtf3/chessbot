from chessbot import SP_DIR, MODEL_DIR
from copy import deepcopy
import os
import yaml, json

# xc0h history frame count; fixed, never modulated.
XC0H_K = 6

class Config(object):
    """
    Central knobs. Keep simple; override from a dict or flags as needed.
    """

    # files
    selfplay_dir = SP_DIR
    run_tag = "dummy"

    # highest level params
    is_validation_run = False
    # validation fires every N retrains as a discrete, non-overlapping batch.
    # The ladder counts runs, not games, so overlapping batches would advance
    # depth roughly twice as fast.
    validate_every_n_retrains = 5
    validation_games_per_batch = 256
    # a batch still open after this long is closed and summarised as partial,
    # so games lost to a dead worker cannot block retraining forever
    validation_max_minutes = 120
    # epoch 0 only: hold the first validation batch until this many games
    # are done, so the quick selfplay games show up first
    validation_warmup_games = 1000
    n_workers = 2

    # the lc0 server: one process running the lc0 net for teacher searches
    # and vs_leela moves. False disables both.
    lc0_server = False
    telemetry_kind = "xc0"

    # per-game parameter sampling; resolved once per game in the main process.
    # each entry: param_name: [list of options to pick from]; None = nothing.
    # only 1st-order scalar params are supported (no nested keys).
    sampleable = None
    # set by scenario_cfg on each game's config: the names (not options) of the
    # params drawn for that game, which the looper records in its summary.
    # Runtime only, never set from yaml.
    sampled_params = None

    # MCTS
    c_puct = 2.0

    pruning_factor = 1.33
    
    # Simulation schedule. Each move the tree gets sims_max = sims_schedule at
    # the current ply (the entry with the largest start ply at or below it),
    # else sims_ceiling, times the effort scale. The controller's
    # ctrl_min_stop is the floor, also times the effort scale. The floor
    # rounds up to a check-in, the ceiling to the nearest one.
    # xc0's search on an expert's (SF or lc0) turn, before the expert's move
    expert_move_sims = 400
    sims_ceiling = 800
    sims_schedule = None   # {start_ply: ceiling}

    # per-bin sims scaling (table path via EFFORT_SCALE_TABLE in .env); 0.0 disables.
    effort_alpha = 0.0

    # search controller (C++, pyfastchess controller.cpp; model path via
    # CTRL_MODEL in .env, loaded once per worker; ctrl_enable needs it). Off on
    # Stockfish's turns in vs-SF games. Without it a search runs to sims_ceiling.
    ctrl_enable = False
    ctrl_min_stop = 300         # earliest stop; sims_max is held at least this
    ctrl_s_thresh = 0.95
    ctrl_q_thresh = 0.98
    ctrl_agree_consec = 2
    ctrl_ext_max = 2            # extensions per move; 0 = locks are never extended
    # rebuilds per move: a tree's first rejected lock (any lock with
    # ctrl_rebuild_lock), or a tree still running at ctrl_rebuild_deadline
    # (0 = no deadline), starts the move over on the cache it left, before any
    # extension; 0 = never
    ctrl_ext_rebuilds = 0
    ctrl_rebuild_deadline = 800
    ctrl_rebuild_lock = False
    ctrl_ext_sims = 2000        # sims per extension
    ctrl_ext_d_max = 0.9
    ctrl_ext_q0 = 0.7
    ctrl_ext_absq0 = 0.6
    ctrl_ext_slope = 0.6666667
    ctrl_ext_pruning = 1.0      # pruning_factor while extended; restored next move
    # controller training data (CTRL_SELFPLAY_DATA.md); a rate of 0 is off
    ctrl_data_probe = 0.02      # probe share of eligible xc0 moves
    ctrl_data_sample = 0.10     # random share of xc0's other moves
    ctrl_data_keep = 0.10       # rescore's labelled share of a game's xc0 moves
    ctrl_data_depth = 18        # SF depth of a labelled ply's search
    checkin_break = False       # collect_many_leaves returns at each check-in

    # Game / lineage budget: n_epochs stops the lineage once current_epoch >= n_epochs
    # (None or 0 = run continuously).
    n_epochs = None
    games_at_once = 128
    micro_batch = 4
    macro_batch = 256
    # {root_visits: micro_batch}; when set it overrides micro_batch
    mbs_schedule = None

    max_game_length = 200
    min_game_length = 5
    use_syzygy = False

    allow_resignation = False
    resign_threshold = 0.80
    resign_consecutive = 10
    resign_min_plies = 20

    use_eval_draw = True
    eval_draw_min_plies = 50
    eval_draw_thresh = 0.1
    eval_draw_span = 15

    sf_validation_depth = 15
    quick_validation = False
    sf_config = {"Threads": 1, "Hash": 256, "UCI_ShowWDL": True}

    # rescoring config
    # SF searches to whichever binds first: this time budget or a hardcoded
    # depth backstop. Under backlog it drops by a hardcoded 10ms.
    rescore_movetime_ms = 90
    rescore_movetime_validation_ms = 160
    rescore_analyze_batch = 30
    
    rescore_equiv_min = 10
    rescore_equiv_max = 60
    # expected-score-loss bars for an inaccuracy and a blunder
    rescore_esl_inaccuracy = 0.05
    rescore_esl_blunder = 0.10
    rescore_n_sf_workers = 1

    kl_quantile_lr       = 0.0005 # step size for the online trackers (~1/lr, ~2000)

    game_probs = {
        "startpos":0.4, "pre_opened_mini": 0.22, "pre_opened": 0.27,
        "random_init": 0.08, "piece_odds": 0.02, "piece_training": 0.01
    }

    # game type mix for validation rounds; same format as game_probs.
    # all games are paired (one as white, one as black) and must be unique positions.
    # if a type exhausts unique positions, UHO fills the remainder.
    validation_game_probs = {"UHO": 1.0}

    # priors
    prior_uniform_eps = 0.25
    prior_clip_max = 0.85
    fpu_reduction = 0.1
    # sharp boost: per node, while its visits are inside [sharp_lo, sharp_hi],
    # captures and checks get prior bonus
    # sharp_boost * (capture + check) * (1 - N/sharp_M)
    sharp_lo = 100
    sharp_hi = 250
    sharp_M = 10
    sharp_boost = 0.0
    qema_span = 40
    qdelta_span = 100
    recent_visits_span = 400    # visit_share EMA span
    # proven results are exact leaves and a proven root plays its proof
    sticky_bounds = False
    # weight on MCH in PUCT select_q: Q + mch_lambda * MCH - k * D (clamped [0, 1])
    mch_lambda = 1.0
    # mate scout: a full-width forced-mate search on fresh leaves whose
    # parent |mch| is at least scout_mch_gate (0 = every leaf), scout_plies
    # deep (0 = off). limits per call: time in us and nodes, None = no cap
    scout_mch_gate = 0.12
    scout_plies = 0
    scout_limits = {"time": 50, "nodes": None}
    # a node whose most-visited move differs from its top raw prior, or whose
    # visit shares stray far from its raw priors, writes the visit shares of
    # its most-deviating moves to its cache entry; later expansions blend
    # toward them. Check-ins at S, 2S, 4S and, from S on, every 100 to 1000,
    # every 200 to 2000 and every 400 after; 0 = off
    cache_priors_start = 0
    # tree mechanics
    tree_descent_cap = 1000     # descents per collect call; 0 = no cap
    tree_resort_thresholds = [250, 1500, 5000]
    # randomness. dirichlet_eps = 0 turns root noise off;
    # move_sample_temp_plies = 0 turns move sampling off
    dirichlet_eps = 0.3
    dirichlet_alpha = 0.3
    move_sample_temp_range = [0.000001, 2.0]
    move_sample_temp_plies = 20
    # sampling candidates: the most-visited move plus the next ones up to
    # rank sample_top_k, each within sample_max_q_delta (STM Q) of the leader
    sample_top_k = 7
    sample_max_q_delta = 0.4
    
    learning_rate = 1e-4          # optimizer LR; applied fresh at every retrain
    retrain_weight_decay = 0.005  # AdamW decoupled, 2D+ weights only
    adam_beta2 = 0.9917           # Adam v-window: 1/(1-beta2) steps; 0.9917~=120, 0.999~=1000
    # value outcome before a sampled deviation = search WDL at that deviation
    value_bootstrap_at_sample = False
    contempt_zero_q  = 0.0
    contempt_full_q  = 0.5
    contempt_fight_c = 0.0
    contempt_min_completed = 100   # root results before contempt latches
    retrain_clip_norm = 10.0      # grad norm ceiling per retrain step
    retrain_batch_size = 512
    retrain_use_muon = True       # Muon on hidden 2D/4D trunk matrices + AdamW on stem/heads/1D
    retrain_grad_accum = 4        # effective batch = retrain_batch_size * retrain_grad_accum
    retrain_muon_ns_steps = 5     # Newton-Schulz iterations per Muon step

    # LC0 distillation enrichment
    lc0_distill_model_name = ''   # e.g. 't1-large'; trt cache path via LC0_DISTILL_TRT_CACHE env

    # board encoding fed to the model; selfplay and retrain must agree.
    encoding_type            = "xc0"        # "xc0" | "xc0h" | "xc0-bpa" | "lc0"

    # inference backend; retrain is always pt_eager, not a config knob.
    inference_backend        = "ort_trt"  # "ort_trt" | "lc0_trt"
    trt_model_name           = ""          # ort_trt: cache prefix (e.g. "xc0_precond")
    trt_cache                = ""          # ort_trt: path to TRT engine cache dir
    onnx_path                = ""          # runtime: active exported ONNX path
    # xc0 sessions in one inference-server process; 0 = each worker its own
    infer_server_threads     = 0

    def __getitem__(self, key):
        return getattr(self, key)

    def __contains__(self, key):
        return hasattr(self, key) and not key.startswith("_")

    def get(self, key, default=None):
        return getattr(self, key, default)

    @classmethod
    def from_json(cls, path):
        with open(path, "r", encoding="utf-8") as fh:
            disk = json.load(fh)
        inst = cls()
        inst.update(disk)
        return inst

    @classmethod
    def from_yaml(cls, path):
        with open(path, "r", encoding="utf-8") as fh:
            disk = yaml.safe_load(fh) or {}
        inst = cls()
        inst.update(disk)
        return inst

    @classmethod
    def from_dict(cls, data, permissive=False):
        inst = cls()
        if permissive:
            inst.update_permissive(data)
        else:
            inst.update(data)
        return inst

    def update_via(self, path):
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        ext = os.path.splitext(path)[1].lower()
        if ext in (".yaml", ".yml"):
            with open(path, "r", encoding="utf-8") as fh:
                data = yaml.safe_load(fh) or {}
        elif ext == ".json":
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        else:
            raise ValueError(f"unsupported config file type: {ext}")
        self.update(data)
        return self

    def to_dict(self):
        return {
            k: getattr(self, k)
            for k in dir(self)
            if not k.startswith("_") and not callable(getattr(self, k))
        }

    def update(self, mapping=None, **kwargs):
        if mapping is not None:
            try:
                items = mapping.items()
            except AttributeError:
                items = mapping
            for k, v in items:
                if not hasattr(self, k):
                    raise AttributeError(f"Unknown config key: {k}")
                setattr(self, k, v)
        for k, v in kwargs.items():
            if not hasattr(self, k):
                raise AttributeError(f"Unknown config key: {k}")
            setattr(self, k, v)

    def update_permissive(self, mapping=None, **kwargs):
        if mapping is not None:
            try:
                items = mapping.items()
            except AttributeError:
                items = mapping
            for k, v in items:
                setattr(self, k, v)
        for k, v in kwargs.items():
            setattr(self, k, v)

    def copy(self):
        """Return a deep, independent clone with zero filesystem side effects."""
        new = self.__class__.__new__(self.__class__)
        new.__dict__.update(deepcopy(self.to_dict()))
        return new
