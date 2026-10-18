"""`python -m gke status`: what exists in the shared store, so each member can see where the others are."""
import re


def show(cfg, store):
    files = set(store.remote_files()) | {str(p.relative_to(store.root)).replace("\\", "/")
                                          for p in store.root.rglob("*") if p.is_file()}
    has = lambda f: "yes" if f in files else "-"
    print("\n== Generation 0 (member A, C) ==")
    for f in ("data/gen0/candidates.parquet", "data/gen0/meta.parquet", "data/gen0/concepts.parquet",
              "data/gen0/anchors.parquet", "data/gen0/ocr_test.parquet", "analysis/e0.json"):
        print(f"  {f:45s} {has(f)}")
    print("\n== Caption loops (member A) ==")
    loops = sorted({f.split("/")[1] for f in files if f.startswith("captions/")})
    for lp in loops:
        gens = sorted({int(m.group(1)) for f in files for m in [re.match(rf"captions/{lp}/gen(\d+)/plain\.parquet", f)] if m})
        anch = sorted({int(m.group(1)) for f in files for m in [re.match(rf"captions/{lp}/gen(\d+)/anchored\.parquet", f)] if m})
        caps = sorted({int(m.group(1)) for f in files for m in [re.match(rf"captioners/{lp}/gen(\d+)/_COMPLETE", f)] if m})
        print(f"  {lp:14s} plain gens {gens}  anchored gens {anch}  captioners {caps}")
    print("\n== Embeddings / benchmarks (members B, C) ==")
    for enc in cfg.embed.encoders:
        b = sorted({f.split('/')[-1][:-4] for f in files if f.startswith(f"bench/{enc}/") and f.endswith(".npz")})
        print(f"  {enc:8s} train/test cached: {has(f'emb/{enc}/train.npy')}/{has(f'emb/{enc}/test.npy')}  benchmarks: {b}")
    for f in ("eval/queries/aistyle_test.parquet", "analysis/encoder_gate.json", "analysis/m_hat.json",
              "analysis/sim.csv", "analysis/recovery.csv"):
        print(f"  {f:45s} {has(f)}")
    runs = [f for f in files if f.startswith("results/ledger/")]
    print(f"\n== Ledger: {len(runs)} records ==")
    by = {}
    for f in runs:
        by[f.split("/")[2]] = by.get(f.split("/")[2], 0) + 1
    print("  " + ", ".join(f"member {k}: {v}" for k, v in sorted(by.items())))
