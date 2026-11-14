"""Member B: queues of training runs, two at a time (one per T4). Finished runs are skipped,
so a batch command can be rerun after a disconnect and it continues with what is left."""
from gke import gpus, ledger
from gke.log import log
from gke.train.textenc import run_id


def _jobs(cfg, loop, strategies, gens, seeds, inits, tag, child):
    jobs = []
    for init in inits:
        c = cfg.copy()
        c["train"] = dict(cfg.train, text_init=init)
        from gke.config import _wrap
        c = _wrap(c)
        for seed in seeds:
            for s in strategies:
                if s == "R0":
                    plan = [("gen0", 0)]
                elif s == "R1" and gens is None:
                    plan = [(loop, g) for g in cfg.train.r1_generations]
                else:
                    plan = [(loop, g) for g in (gens or cfg.train.generations)]
                for lp, g in plan:
                    jobs.append((run_id(c, lp, g, s, seed, tag),
                                 [*child, "--set", f"train.text_init={init}", "b-train", "--loop", lp, "--gen", str(g),
                                  "--strategy", s, "--seed", str(seed)] + (["--tag", tag] if tag else [])))
    return jobs


def _prepare(cfg, store, loop, strategies, gens):
    """Things two parallel jobs must not both create: concept counts, pulled captions and embeddings."""
    from gke.data.gen0 import load_meta
    from gke.text import concepts as C
    from gke.train.embed import load_emb
    from gke.train.strategies import plain_captions
    load_emb(store, cfg.train.encoder, "train")
    load_emb(store, cfg.train.encoder, "test")
    for what in ("concepts", "vocab", "anchors"):
        C.load(store, what)
    if loop in ("gen0",):
        return
    rows = load_meta(store, "train")
    gl = sorted(set(gens or cfg.train.generations) | (set(cfg.train.r1_generations) if "R1" in strategies else set()))
    if loop == "llava":
        gl = [1]
    for g in gl:
        try:
            plain = plain_captions(cfg, store, loop, g, rows)
        except FileNotFoundError:
            log(f"[b-batch] {loop} gen{g} captions not available yet; runs needing them will fail and can be rerun later")
            continue
        if any(s in strategies for s in ("R6", "R7", "R10")):
            C.caption_counts(cfg, store, loop, g, plain)
        if "R13" in strategies:
            store.pull(f"captions/{loop}/gen{g}/fused.parquet")
        if loop != "llava" and any(s in strategies for s in ("R8", "R10", "R11")):
            store.pull(f"captions/{loop}/gen{g}/anchored.parquet")


def run_batch(cfg, store, args, child):
    strategies = args.strategies.split(",")
    gens = [int(x) for x in args.gens.split(",")] if args.gens else None
    if args.loop == "llava":
        gens = [1]
        strategies = [s for s in strategies if s not in ("R8", "R10", "R11")] or strategies
    seeds = [int(x) for x in args.seeds.split(",")]
    inits = args.inits.split(",") if args.inits else [cfg.train.text_init]
    if inits == ["gate"]:
        import json
        p = store.pull("analysis/encoder_gate.json")
        choice = json.loads(p.read_text()).get("chosen_text_init") if p else None
        if not choice:
            raise SystemExit("--inits gate: no gate decision yet (run b-gate, or name the init: --inits pretrained)")
        inits = [choice]
        log(f"[b-batch] text init from the encoder gate: {choice}")
    jobs = _jobs(cfg, args.loop, strategies, gens, seeds, inits, args.tag, child)
    todo = [argv for rid, argv in jobs if not ledger.has(store, rid)]
    log(f"[b-batch] {len(jobs)} runs planned, {len(jobs) - len(todo)} already done, {len(todo)} to run")
    if not todo:
        return
    _prepare(cfg, store, args.loop, strategies, gens)
    failed = gpus.run_queue(todo, store, "runs")
    log(f"[b-batch] finished; {len(failed)} failed")


def run_gate(cfg, store, child):
    from gke.analysis.stats import gate_report
    inits = ["pretrained", "bert", "scratch"]
    jobs = _jobs(cfg, "llava", ["R0"], None, [0], inits, "", child) + \
        _jobs(cfg, "llava", ["R1"], [1], [0], inits, "", child)
    todo = [argv for rid, argv in jobs if not ledger.has(store, rid)]
    if todo:
        _prepare(cfg, store, "llava", ["R0", "R1"], [1])
        gpus.run_queue(todo, store, "runs")
    gate_report(cfg, store)
