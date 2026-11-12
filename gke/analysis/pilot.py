"""The pilot report: turns the pilot's ledger into go / no-go answers. Guide: docs/PILOT.md.

    python -m gke --profile pilot pilot-report     ->  pilot/report.md and pilot/report.json in the store

Each check reads numbers the pipeline already records (E0, timing, Generation-0 check, caption metrics,
training runs, c-stats). A check whose inputs do not exist yet says NOT RUN, so the report can be run
after every stage. The bars are fixed here, before any result is seen; change them only with a reason
written in docs/PILOT.md.
"""
import json

import numpy as np
import pandas as pd

from gke import ledger
from gke.log import log

FULL_N_TRAIN = 230000      # main study size, for projecting costs
FULL_STEPS = 1500          # main study training steps per run
PLAN_GEN_H = 4.0           # the proposal's planning figure per generation
PLAN_RUN_H = 0.6           # ... and per training run

BARS = {
    "e0_entity_retention": (0.6, 0.8),      # PASS below 0.6, WEAK to 0.8, FAIL above
    "selective_gap_pts": (2.0, 0.5),        # PASS at or above 2 points, WEAK from 0.5, FAIL below
    "gen_h_full": (4.5, 7.0),               # the proposal's timing gate
    "calibration_gap": 0.15,                # |ours - real recaptioner| entity retention
    "invented_rate": (0.2, 0.35),
    "gen1_retention": (0.1, 0.9),           # erosion must be neither total nor absent after one rewrite
    "retention_drop": 0.03,                 # Generation 3 must keep falling below Generation 1
    "anchored_retention": 0.8,              # forced prefixes must actually keep the anchors
}

PASS, WEAK, FAIL, NOT_RUN = "PASS", "WEAK", "FAIL", "NOT RUN"


def _num(v):
    return float(pd.to_numeric(v, errors="coerce"))


def _mean(df, col):
    return float(pd.to_numeric(df[col], errors="coerce").mean()) if col in df and len(df) else float("nan")


def _pts(x):
    return "n/a" if x is None or np.isnan(x) else f"{100 * x:+.1f} pts"


def _f(x, d=2):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def _latest(df, kind):
    d = df[df["kind"] == kind] if len(df) else df
    return d.iloc[-1] if len(d) else None


def _runs(df, strategy, loop=None, gen=None, init=None):
    d = df[(df["kind"] == "train") & (df["x.strategy"] == strategy)]
    if loop is not None:
        d = d[d["x.loop"] == loop]
    if gen is not None:
        d = d[pd.to_numeric(d["x.gen"], errors="coerce") == gen]
    if init is not None:
        d = d[d["x.text_init"] == init]
    d = d[d["x.encoder"].fillna("clip") == "clip"]
    return d[d["x.tag"].fillna("") == ""]


def _selective_gap(df, loop, gen, init):
    """(R0 - R1) on entity alt-query R@5 minus (R0 - R1) on common objects, per seed. A style penalty that hits
    every slice equally cancels out; what is left is the extra loss on specific knowledge."""
    out = {}
    r0 = _runs(df, "R0", "gen0", 0, init)
    r1 = _runs(df, "R1", loop, gen, init)
    for seed in sorted(set(pd.to_numeric(r1["x.seed"], errors="coerce").dropna())):
        a = r0[pd.to_numeric(r0["x.seed"], errors="coerce") == seed]
        b = r1[pd.to_numeric(r1["x.seed"], errors="coerce") == seed]
        if not len(a) or not len(b):
            continue
        ge = _mean(a, "m.alt.entity.R@5") - _mean(b, "m.alt.entity.R@5")
        gc = _mean(a, "m.alt.common.R@5") - _mean(b, "m.alt.common.R@5")
        gt = _mean(a, "m.template.entity.R@5") - _mean(b, "m.template.entity.R@5")
        out[int(seed)] = {"entity_gap": ge, "common_gap": gc, "selective_gap": ge - gc, "template_entity_gap": gt}
    return out


def _verdict_low(x, lo, hi):
    """Smaller is better: PASS below lo, WEAK below hi."""
    if x is None or np.isnan(x):
        return NOT_RUN
    return PASS if x < lo else WEAK if x <= hi else FAIL


def _verdict_high(x, good, weak):
    if x is None or np.isnan(x):
        return NOT_RUN
    return PASS if x >= good else WEAK if x >= weak else FAIL


def build(cfg, store):
    df = ledger.collect(store)
    if not len(df):
        df = pd.DataFrame(columns=["kind"])
    for col in ("x.strategy", "x.loop", "x.gen", "x.text_init", "x.seed", "x.encoder", "x.tag", "x.mode"):
        if col not in df:
            df[col] = np.nan  # stages not run yet: their checks say NOT RUN instead of crashing
    checks = []

    def add(qid, question, measured, bar, verdict, note=""):
        checks.append({"id": qid, "question": question, "measured": measured, "bar": bar, "verdict": verdict,
                       "note": note})

    # Q1: E0 -- does a real recaptioner drop names? (text only)
    e0 = _latest(df, "e0")
    er = _num(e0["m.entity_retention"]) if e0 is not None else float("nan")
    rr = _num(e0.get("m.rare_noun_retention")) if e0 is not None else float("nan")
    lo, hi = BARS["e0_entity_retention"]
    add("Q1", "Does a real recaptioner (LLaMA-3, Recap-DataComp-1B) drop named entities?",
        f"entity retention {_f(er)}, rare-noun retention {_f(rr)}", f"retention < {lo} (WEAK to {hi})",
        _verdict_low(er, lo, hi), "Text only, no GPU. The premise of the whole study.")

    # Q2: gate -- does one real round of recaptioning reach CLIP?
    gate_p = store.pull("analysis/encoder_gate.json")
    gate = json.loads(gate_p.read_text()) if gate_p else {}
    chosen = gate.get("chosen_text_init")
    best, best_init, parts = float("nan"), None, []
    for init in ("pretrained", "bert", "scratch"):
        s = _selective_gap(df, "llava", 1, init)
        if s:
            v = float(np.mean([x["selective_gap"] for x in s.values()]))
            parts.append(f"{init} {_pts(v)}")
            if np.isnan(best) or v > best:
                best, best_init = v, init
    good, weak = BARS["selective_gap_pts"]
    add("Q2", "Does one real round of recaptioning cost CLIP more on entities than on common objects?",
        "; ".join(parts) or "n/a", f"selective gap >= {good} pts in some text setup (WEAK from {weak})",
        _verdict_high(best * 100 if not np.isnan(best) else best, good, weak),
        f"Gate chose text init: {chosen or 'none yet'}. Best setup here: {best_init or 'n/a'}.")
    # Q6-Q8 read the tower Stage 3 actually trained on the loop (it may differ from the gate's pick)
    loop_runs = df[(df["kind"] == "train") & (df["x.loop"] == cfg.caption.loop_name)] if len(df) else df
    ran = loop_runs["x.text_init"].dropna().value_counts() if len(loop_runs) else pd.Series(dtype=int)
    init = ran.index[0] if len(ran) else (chosen or best_init or cfg.train.text_init)

    # Q3: cost
    tm = _latest(df, "timing")
    n_train = int(cfg.data.n_train)
    gen_h = _num(tm["m.generation_h"]) * FULL_N_TRAIN / n_train if tm is not None else float("nan")
    tr = df[df["kind"] == "train"] if len(df) else df
    run_min = _mean(tr, "x.train_minutes")
    run_h = run_min / 60 * FULL_STEPS / max(1, int(cfg.train.steps)) if not np.isnan(run_min) else float("nan")
    lo, hi = BARS["gen_h_full"]
    add("Q3", "What will the full study really cost on 2x T4?",
        f"{_f(gen_h, 1)} h per generation at 230k (plan: {PLAN_GEN_H}); ~{_f(run_h, 2)} h training per run "
        f"before evaluation (plan: {PLAN_RUN_H} with evaluation)",
        f"generation <= {lo} h (WEAK to {hi} h)", _verdict_low(gen_h, lo + 1e-9, hi),
        "Projected linearly from the pilot. Evaluation time grows with the 20k test set, so add ~10 min per run.")

    # Q4: Generation-0 captioner
    g0 = _latest(df, "gen0check")
    if g0 is not None:
        cg = _num(g0.get("m.calibration_gap"))
        inv = _num(g0.get("m.invented_entity_rate"))
        v_cal = NOT_RUN if np.isnan(cg) else PASS if abs(cg) <= BARS["calibration_gap"] else WEAK
        lo, hi = BARS["invented_rate"]
        v_inv = _verdict_low(inv, lo, hi)
        v = FAIL if FAIL in (v_cal, v_inv) else WEAK if WEAK in (v_cal, v_inv) else v_cal if v_cal != PASS else v_inv
        add("Q4", "Does our Generation-0 captioner behave like a real recaptioner, without inventing names?",
            f"entity retention {_f(_num(g0['m.entity_retention']))} vs real {_f(_num(g0.get('m.e0_target_entity_retention')))}"
            f" (gap {_f(cg)}); invented-entity rate {_f(inv)}",
            f"gap within ±{BARS['calibration_gap']}; invented < {lo} (WEAK to {hi})", v,
            "If retention is far above the real one, lower caption.gen0.alt_fraction and retrain Generation 0.")
    else:
        add("Q4", "Does our Generation-0 captioner behave like a real recaptioner?", "n/a", "", NOT_RUN)

    # Q5: caption loop
    cm = df[df["kind"] == "capmetrics"] if len(df) else df
    plain = {int(_num(r["x.gen"])): _num(r["m.entity_retention"]) for _, r in cm[cm["x.mode"] == "plain"].iterrows()} \
        if len(cm) else {}
    anch = {int(_num(r["x.gen"])): _num(r["m.entity_retention"]) for _, r in cm[cm["x.mode"] == "anchored"].iterrows()} \
        if len(cm) else {}
    if plain:
        g1, glast = plain.get(1, np.nan), plain[max(plain)]
        lo, hi = BARS["gen1_retention"]
        gradual = lo <= g1 <= hi
        falling = max(plain) > 1 and (g1 - glast) >= BARS["retention_drop"]
        v = PASS if gradual and falling else WEAK if gradual or falling else FAIL
        add("Q5", "Do the captions erode gradually across generations (not all at once, not never)?",
            "entity retention by generation: " + ", ".join(f"G{k} {_f(x)}" for k, x in sorted(plain.items())),
            f"G1 between {lo} and {hi}, and the last generation >= {BARS['retention_drop']} below G1", v,
            "All lost at G1 = no curve to study; no decline = no erosion to fix.")
    else:
        add("Q5", "Do the captions erode gradually across generations?", "n/a", "", NOT_RUN)
    if anch:
        a1 = anch.get(1, np.nan)
        add("Q5b", "Do forced prefixes keep the anchors (the anchoring half of TAS)?",
            f"anchored entity retention G1 {_f(a1)} (plain {_f(plain.get(1, np.nan))})",
            f">= {BARS['anchored_retention']}", PASS if a1 >= BARS["anchored_retention"] else FAIL,
            "Also read 20 anchored captions by eye: high retention with nonsense text is still a FAIL.")

    # Q6: does caption erosion reach the model? (our loop)
    loop = cfg.caption.loop_name
    gens = sorted(set(int(g) for g in cfg.train.r1_generations))
    curve, last = {}, {}
    for g in gens:
        s = _selective_gap(df, loop, g, init)
        if s:
            curve[g] = float(np.mean([x["selective_gap"] for x in s.values()]))
            last = s
    if curve:
        gl = max(curve)
        seeds = [x["selective_gap"] for x in last.values()]
        spread = float(np.ptp(seeds)) if len(seeds) > 1 else float("nan")
        good = max(BARS["selective_gap_pts"][0] / 100, 2 * spread if not np.isnan(spread) else 0)
        v = PASS if curve[gl] >= good else WEAK if curve[gl] >= BARS["selective_gap_pts"][1] / 100 else FAIL
        add("Q6", "Does the caption erosion reach CLIP, more for entities than for common objects?",
            "selective gap by generation: " + ", ".join(f"G{k} {_pts(x)}" for k, x in sorted(curve.items())) +
            f"; seed spread at G{gl} {_pts(spread)}",
            f"G{gl} gap >= max(2 pts, 2x seed spread) (WEAK from 0.5 pts)", v,
            f"Text init: {init}. Alt-text queries; the common-object gap is subtracted to cancel style.")
    else:
        add("Q6", "Does the caption erosion reach CLIP?", "n/a", "", NOT_RUN)

    # Q7: room for a fix -- recovery of the cheap baselines at the last generation
    gl = max(int(g) for g in cfg.train.generations)
    rec = {}
    r0 = _runs(df, "R0", "gen0", 0, init)
    r1 = _runs(df, "R1", loop, gl, init)
    hi_v, lo_v = _mean(r0, "m.alt.entity.R@5"), _mean(r1, "m.alt.entity.R@5")
    if not np.isnan(hi_v) and not np.isnan(lo_v) and hi_v - lo_v > 0.005:
        for s in ("R4", "R5", "R8", "R11", "R12", "R7", "R10"):
            v = _mean(_runs(df, s, loop, gl, init), "m.alt.entity.R@5")
            if not np.isnan(v):
                rec[s] = (v - lo_v) / (hi_v - lo_v)
    if "R4" in rec:
        r4 = rec["R4"]
        v = PASS if 0.05 <= r4 <= 0.9 else WEAK
        add("Q7", "Is there room for a better fix than keeping 5% of originals at random?",
            "entity recovery at G%d: " % gl + ", ".join(f"{k} {_f(x)}" for k, x in rec.items()),
            "R4 (random 5%) between 0.05 and 0.9", v,
            "R4 near 1 = random 5% already fixes it, so TAS has nothing to add. 0 = R1, 1 = R0.")
    else:
        add("Q7", "Is there room for a better fix?", "n/a", "needs a real R0-R1 gap first", NOT_RUN)

    # Q8: early TAS signal (not powered; direction only) -- from c-stats paired bootstrap on template queries
    comp_p = store.pull("analysis/comparisons.csv")
    comp = pd.read_csv(comp_p) if comp_p and comp_p.stat().st_size > 1 else pd.DataFrame()
    sig = []
    verdicts = []
    for a, b in (("R7", "R4"), ("R10", "R11"), ("R10", "R12")):
        alt_d = []
        for seed in sorted(set(pd.to_numeric(_runs(df, a, loop, gl, init)["x.seed"], errors="coerce").dropna())):
            ra = _runs(df, a, loop, gl, init)
            rb = _runs(df, b, loop, gl, init)
            ra = ra[pd.to_numeric(ra["x.seed"], errors="coerce") == seed]
            rb = rb[pd.to_numeric(rb["x.seed"], errors="coerce") == seed]
            if len(ra) and len(rb):
                alt_d.append(_mean(ra, "m.alt.entity.R@5") - _mean(rb, "m.alt.entity.R@5"))
        c = comp[(comp["a"] == a) & (comp["b"] == b) & (pd.to_numeric(comp["gen"], errors="coerce") == gl)] \
            if len(comp) else comp
        if "text_init" in c:
            c = c[c["text_init"] == init]
        if not alt_d and not len(c):
            continue
        tmpl = ", ".join(f"seed {int(r.seed)} {_pts(r['diff'])} [{_pts(r.lo)}, {_pts(r.hi)}]"
                         for _, r in c.iterrows()) if len(c) else "n/a"
        sig.append(f"{a}-{b}: alt entity " + ", ".join(_pts(x) for x in alt_d) + f"; template {tmpl}")
        ups = [x > 0 for x in alt_d] + ([d > 0 for d in c["diff"]] if len(c) else [])
        downs = (len(c) > 0 and (c["hi"] < 0).all())
        verdicts.append("NEGATIVE" if downs else "PROMISING" if ups and all(ups) else "UNCLEAR")
    if sig:
        v = "NEGATIVE" if "NEGATIVE" in verdicts else "PROMISING" if verdicts.count("PROMISING") >= 2 else "UNCLEAR"
        add("Q8", "Any early sign that targeted selection beats random (the paper's main claim)?",
            "<br>".join(sig), "same sign in every seed and query set", v,
            "The pilot is not powered for this: UNCLEAR is the expected answer and is not a reason to stop. "
            "NEGATIVE (interval below zero in every seed) is.")
    else:
        add("Q8", "Any early sign that targeted selection beats random?", "n/a", "", NOT_RUN)

    # Q9: does TAS have concepts to work with?
    r7 = _runs(df, "R7", loop, gl, init)
    if len(r7) and "x.eligible_concepts" in r7:
        el, fill, tg = _mean(r7, "x.eligible_concepts"), _mean(r7, "x.random_fill"), _mean(r7, "x.targeted")
        share = fill / max(1, fill + tg)
        add("Q9", "Does the lost-tail rule find enough lost concepts to spend its budget on?",
            f"{_f(el, 0)} eligible concepts; {_f(100 * share, 0)}% of the budget filled at random",
            "random fill < 50% (scales up with the full data)", PASS if share < 0.5 else WEAK,
            "A mostly random fill means R7 is close to R4 by construction.")
    else:
        add("Q9", "Does the lost-tail rule find enough lost concepts?", "n/a", "", NOT_RUN)

    return checks, _overall(checks), init


def _overall(checks):
    v = {c["id"]: c["verdict"] for c in checks}
    if any(x == NOT_RUN for k, x in v.items() if k in ("Q1", "Q2", "Q5", "Q6")):
        return "INCOMPLETE: run the remaining stages (see docs/PILOT.md), then this report again."
    if v.get("Q6") == FAIL and v.get("Q2") == FAIL:
        return ("RETHINK: erosion does not reach the model, either from a real recaptioner or from our loop. "
                "The diagnosis half of the paper has no effect to measure at this setup.")
    if v.get("Q8") == "NEGATIVE":
        return ("GO FOR THE DIAGNOSIS, RETHINK TAS: targeted selection did worse than random in every seed. "
                "Discuss before building the full grid around it.")
    problems = [k for k, x in v.items() if x in (FAIL, WEAK)]
    if not problems:
        return "GO: every check passed. Commit to the full plan."
    return ("GO WITH FIXES: the effect is there, but fix " + ", ".join(problems) +
            " before the full run (each check's note says how).")


def run(cfg, store):
    checks, overall, init = build(cfg, store)
    lines = ["# Pilot report", "", f"**Overall: {overall}**", "",
             f"Profile `{cfg.profile}`, {int(cfg.data.n_train):,} training / {int(cfg.data.n_test):,} test images, "
             f"{int(cfg.caption.n_generations)} generations, text init `{init}`. Bars are fixed in "
             "`gke/analysis/pilot.py`.", "",
             "| # | Question | Measured | Bar | Verdict |", "| --- | --- | --- | --- | --- |"]
    for c in checks:
        lines.append(f"| {c['id']} | {c['question']} | {c['measured']} | {c['bar']} | **{c['verdict']}** |")
    lines += ["", "## Notes", ""] + [f"- **{c['id']}**: {c['note']}" for c in checks if c["note"]]
    md = "\n".join(lines) + "\n"
    store.path("pilot").mkdir(parents=True, exist_ok=True)
    store.path("pilot/report.md").write_text(md, encoding="utf-8")
    store.path("pilot/report.json").write_text(json.dumps({"overall": overall, "checks": checks}, indent=1,
                                                          default=str), encoding="utf-8")
    store.push("pilot")
    print(md)
    log("[pilot-report] written to pilot/report.md in the store")
    return checks, overall
