"""Command line: python -m gke [--profile smoke] [--member A|B|C] [--set key=value ...] <command> [options]

Run `python -m gke --help` for the list. Commands starting with a-, b-, c- belong to members A, B, C.
Commands starting with _ are internal (launched on each GPU by the commands above).
"""
import argparse
import os
import sys

from gke import config as config_mod
from gke import env
from gke.log import log


def _split_globals(argv):
    """--profile/--member/--set may appear anywhere; pull them out before argparse sees the command."""
    prof, mem, sets, rest = None, None, [], []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--profile":
            prof, i = argv[i + 1], i + 2
        elif a == "--member":
            mem, i = argv[i + 1], i + 2
        elif a == "--set":
            sets.append(argv[i + 1])
            i += 2
        else:
            rest.append(a)
            i += 1
    return prof, mem, sets, rest


def build_parser():
    p = argparse.ArgumentParser(prog="python -m gke", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    add = lambda name, help: sub.add_parser(name, help=help)
    add("status", "what exists in the shared store")
    add("results", "collect every ledger record into results/all_results.csv")
    s = add("smoke", "end-to-end smoke test on tiny data (run this first on Kaggle)")
    s.add_argument("--only", default=None, help="A, B or C: smoke-test one member's steps; P: the pilot's stages 2a-3; MA, MB, MC: one main-study track")
    s.add_argument("--fresh", action="store_true", help="delete earlier smoke-test outputs first")
    s.add_argument("--keep", action="store_true", help="keep the smoke outputs afterwards (they are deleted by default)")
    # member A
    add("a-urls", "A1: pick candidate URLs + alt-text from Recap-DataComp-1B")
    add("a-download", "A1: download images into tar shards (CPU session)")
    add("a-index", "A1: index shards, split train/test, write data/gen0/meta.parquet")
    t = add("a-timing", "A2: week-2 timing gate (caption + fine-tune speed)")
    t.add_argument("--images", type=int, default=2000)
    t.add_argument("--steps", type=int, default=60)
    add("a-loop", "A3/A4: run the web loop (resumable; rerun to continue)")
    g = add("a-gen0-check", "A3: validate the Generation-0 captioner on held-out images")
    g.add_argument("--n", type=int, default=2000)
    # member B
    e = add("b-embed", "B1: cache frozen image embeddings")
    e.add_argument("--encoder", default="clip")
    tr = add("b-train", "B: one training run (strategy x generation)")
    tr.add_argument("--loop", required=True)
    tr.add_argument("--gen", type=int, required=True)
    tr.add_argument("--strategy", required=True)
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--tag", default="")
    b = add("b-batch", "B: many training runs, two at a time (one per GPU)")
    b.add_argument("--loop", required=True)
    b.add_argument("--strategies", default="R0,R1,R2,R3,R4,R5,R5b,R6,R7,R8,R10,R11,R12")
    b.add_argument("--gens", default=None, help="default: train.generations (R1 uses train.r1_generations)")
    b.add_argument("--seeds", default="0")
    b.add_argument("--inits", default=None,
                   help="comma list of text inits; 'gate' = the encoder gate's choice; default train.text_init")
    b.add_argument("--tag", default="")
    fz = add("b-fuse", "R13: LLM-fused captions (alt-text + AI caption) for one loop generation")
    fz.add_argument("--loop", required=True)
    fz.add_argument("--gen", type=int, default=1)
    add("b-gate", "B2: week-2 encoder gate (R0 and R1 on the LLaMA-3 recaptions, three text inits)")
    add("b-gate-report", "B2: compute the gate decision and m_hat from finished runs")
    # member C
    add("c-concepts", "C: concepts, vocabulary, anchors for Gen 0 (needed by A and B)")
    e0 = add("c-e0", "C1: E0 text-only pilot on Recap-DataComp-1B rows (CPU)")
    e0.add_argument("--rows", type=int, default=100000)
    add("c-sim", "C2: simulation of the motivating model (CPU)")
    bn = add("c-bench", "C3: prepare zero-shot benchmarks for one image tower")
    bn.add_argument("--encoder", default="clip")
    bn.add_argument("--names", default=None)
    add("c-rewrite", "C4: AI-style query set for the held-out images (both GPUs)")
    add("c-ocr", "C4: text-in-image slice with EasyOCR (held-out images)")
    cm = add("c-capmetrics", "C5: caption-side metrics for every finished generation")
    cm.add_argument("--loop", required=True)
    add("c-stats", "C6: recovery table and paired comparisons")
    add("c-handcheck", "C: sheet of 300 anchors to check by hand")
    add("c-figures", "C7: the paper's figures from the analysis tables -> figures/")
    add("pilot-report", "pilot: go / no-go report from everything run so far (use with --profile pilot)")
    rv = add("r-revision", "manuscript revision: near duplicates, re-evaluation of kept towers, results zip")
    add("r-annotate", "manuscript revision: annotation packs for the relevance and anchoring checks")
    rv.add_argument("--step", choices=["dedup", "reeval", "untuned", "export", "all"], default="all")
    # internal workers
    for name in ("_caption", "_finetune"):
        w = add(name, argparse.SUPPRESS)
        w.add_argument("--loop", required=True)
        w.add_argument("--gen", type=int, required=True)
        w.add_argument("--mode", default="plain")
        w.add_argument("--max-steps", type=int, default=None)
    w = add("_embed", argparse.SUPPRESS)
    w.add_argument("--encoder", required=True)
    w = add("_bench", argparse.SUPPRESS)
    w.add_argument("--encoder", required=True)
    w.add_argument("--name", required=True)
    w = add("_fuse", argparse.SUPPRESS)
    w.add_argument("--loop", required=True)
    w.add_argument("--gen", type=int, default=1)
    add("_rewrite", argparse.SUPPRESS)
    add("_ocr", argparse.SUPPRESS)
    return p


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    prof, mem, sets, rest = _split_globals(argv)
    prof = prof or os.environ.get("GKE_PROFILE", "base")
    if mem:
        os.environ["GKE_MEMBER"] = mem
    args = build_parser().parse_args(rest)
    cfg = config_mod.load(prof, sets)
    child = ["--profile", prof] + (["--member", mem] if mem else []) + sum((["--set", s] for s in sets), [])
    if args.cmd == "smoke":
        from gke.smoke import run_smoke
        return run_smoke(args.only, args.fresh, args.keep)
    from gke.store import Store
    store = Store(cfg)
    if not args.cmd.startswith("_"):
        log(f"[gke] {args.cmd} | profile={prof} member={env.member()} git={env.git_sha()} "
            f"gpus={env.n_gpus()} kaggle={env.on_kaggle()} store={cfg.store.backend}")
    run(args, cfg, store, child)


def run(args, cfg, store, child):
    c = args.cmd
    if c == "status":
        from gke.status import show
        show(cfg, store)
    elif c == "results":
        from gke import ledger
        df = ledger.collect(store)
        if len(df):
            print(df[["run_id", "kind", "member", "time"]].tail(30).to_string(index=False))
    # ---- A ----
    elif c == "a-urls":
        from gke.data.gen0 import build_candidates
        build_candidates(cfg, store)
    elif c == "a-download":
        from gke.data.gen0 import download
        download(cfg, store)
    elif c == "a-index":
        from gke.data.gen0 import build_index
        build_index(cfg, store)
    elif c == "a-timing":
        from gke.caption.timing import run_timing
        run_timing(cfg, store, child, args.images, args.steps)
    elif c == "a-loop":
        from gke.caption.loop import run_loop
        run_loop(cfg, store, child)
    elif c == "a-gen0-check":
        from gke.caption.loop import discard_stale, run_caption_pass
        from gke.eval.caption_metrics import run_gen0_check
        os.environ["GKE_CHECK_N"] = str(args.n)
        discard_stale(cfg, store, cfg.caption.loop_name)
        if run_caption_pass(cfg, store, cfg.caption.loop_name, 0, "check", child):
            run_gen0_check(cfg, store, cfg.caption.loop_name)
    # ---- B ----
    elif c == "b-embed":
        from gke.train.embed import run_embed
        run_embed(cfg, store, args.encoder, child)
    elif c == "b-train":
        from gke.train.textenc import train_one
        train_one(cfg, store, args.loop, args.gen, args.strategy, args.seed, args.tag)
    elif c == "b-batch":
        from gke.train.batch import run_batch
        run_batch(cfg, store, args, child)
    elif c == "b-fuse":
        from gke.caption.fuse import run as fuse
        fuse(cfg, store, args.loop, args.gen, child)
    elif c == "b-gate":
        from gke.train.batch import run_gate
        run_gate(cfg, store, child)
    elif c == "b-gate-report":
        from gke.analysis.stats import gate_report
        gate_report(cfg, store)
    # ---- C ----
    elif c == "c-concepts":
        from gke.text.concepts import build_gen0
        build_gen0(cfg, store)
    elif c == "c-e0":
        from gke.eval.caption_metrics import run_e0
        run_e0(cfg, store, args.rows)
    elif c == "c-sim":
        from gke.theory.sim import run as sim
        sim(cfg, store)
    elif c == "c-bench":
        from gke import gpus
        from gke.train.embed import ensure_arch
        ensure_arch(cfg, store, args.encoder)
        names = args.names.split(",") if args.names else list(cfg.eval.benchmarks)
        todo = [n for n in names if not store.pull(f"bench/{args.encoder}/{n}.npz")]
        gpus.run_queue([[*child, "_bench", "--encoder", args.encoder, "--name", n] for n in todo],
                       store, f"bench/{args.encoder}")
        store.push(f"bench/{args.encoder}")
    elif c == "c-rewrite":
        from gke.eval.rewrite import run as rw
        rw(cfg, store, child)
    elif c == "c-ocr":
        from gke.eval.ocr import run as ocr
        ocr(cfg, store, child)
    elif c == "c-capmetrics":
        from gke.eval.caption_metrics import run_capmetrics
        run_capmetrics(cfg, store, args.loop)
    elif c == "c-stats":
        from gke.analysis.stats import run_stats
        run_stats(cfg, store)
    elif c == "c-figures":
        from gke.analysis.figures import run as figs
        figs(cfg, store)
    elif c == "r-annotate":
        from gke.analysis.annotation import run as annotate
        annotate(cfg, store)
    elif c == "r-revision":
        from gke.analysis.revision import run as revision
        revision(cfg, store, args.step)
    elif c == "c-handcheck":
        from gke.analysis.stats import handcheck_anchors
        handcheck_anchors(cfg, store)
    elif c == "pilot-report":
        from gke.analysis.pilot import run as pilot_report
        pilot_report(cfg, store)
    # ---- workers ----
    elif c == "_caption":
        from gke.caption.loop import caption_worker
        caption_worker(cfg, store, args.loop, args.gen, args.mode)
    elif c == "_finetune":
        from gke.caption.loop import finetune_worker
        finetune_worker(cfg, store, args.loop, args.gen, args.max_steps)
    elif c == "_embed":
        from gke.train.embed import embed_worker
        embed_worker(cfg, store, args.encoder)
    elif c == "_bench":
        from gke.eval.bench import prepare
        prepare(cfg, store, args.encoder, args.name)
    elif c == "_fuse":
        from gke.caption.fuse import worker as fuse_worker
        fuse_worker(cfg, store, args.loop, args.gen)
    elif c == "_rewrite":
        from gke.eval.rewrite import worker
        worker(cfg, store)
    elif c == "_ocr":
        from gke.eval.ocr import worker
        worker(cfg, store)


if __name__ == "__main__":
    main()
