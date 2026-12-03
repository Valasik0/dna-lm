"""
První vyhodnocení embeddingů všech předtrénovaných modelů (E3).

    python scripts/embed_probe.py                       # všechny běhy S_* s final/
    python scripts/embed_probe.py --runs S_bpe_600 S_kmer4 --n 2000

Postup (stejná okna pro všechny modely):
  1. Náhodný vzorek n oken z chr20 (validační chromozom) na trénink sondy
     a n oken z chr21 (testovací chromozom) na vyhodnocení.
  2. Embeddingy (mean/cls × poslední/prostřední vrstva); pro testovací okna
     i embeddingy jejich reverzního komplementu.
  3. Lineární sonda (ridge) na podíl GC a podíl repetic (soft-masking) → R² na chr21.
     Základní linie: stejná sonda na četnostech 4-merů.
  4. Test reverzního komplementu (cos_rc, cos_random, rc_top1).

Výstupy v $DNALM_ROOT/results/embeddings/:
  <běh>.npz    embeddingy (float16) – znovu se nepočítají, pokud existují
  probes.csv   výsledky sond, jeden řádek = běh × pooling × vrstva × cíl
  rc.csv       výsledky testu reverzního komplementu
  sample.tsv   použitá okna (chrom, start, end, gc_frac, repeat_frac, split)
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from dnalm.data.genome import load_windows, reverse_complement
from dnalm.embeddings import LAYERS, POOLINGS, embed, kmer_profile, load_run, rc_metrics, ridge_r2
from dnalm.pretrain import pick_device
from dnalm.utils.paths import get_paths

TARGETS = ("gc_frac", "repeat_frac")


def sample_windows(P, n: int, seed: int) -> pd.DataFrame:
    parts = []
    for split, sub in (("val", "train"), ("test", "test")):
        df = load_windows(str(P.windows(split)))
        df = df.sample(n=min(n, len(df)), random_state=seed).sort_values(["chrom", "start"])
        parts.append(df.assign(split=sub))
    return pd.concat(parts, ignore_index=True)


def fetch_sequences(P, df: pd.DataFrame) -> list[str]:
    from pyfaidx import Fasta

    fa = Fasta(str(P.fasta), as_raw=True, sequence_always_upper=True)
    return [fa[c][int(s) : int(e)] for c, s, e in zip(df.chrom, df.start, df.end)]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--runs", nargs="*", help="názvy běhů (výchozí: všechny S_* s final/)")
    p.add_argument("--n", type=int, default=4000, help="oken na trénink i test sondy")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--window", type=int, default=1024, help="délka oken (složka windows_<window>)")
    p.add_argument("--recompute", action="store_true", help="přepočítat i uložené embeddingy")
    a = p.parse_args(argv)

    P = get_paths(window=a.window)
    from dnalm.utils.colab import copy_genome

    copy_genome(P)
    out = P.results("embeddings")
    out.mkdir(parents=True, exist_ok=True)
    runs = a.runs or sorted(
        d.name for d in P.checkpoints.iterdir() if d.name.startswith("S_") and (d / "final").is_dir()
    )
    runs = [r for r in runs if not r.endswith("_pilot")]
    device = pick_device()
    print(f"zařízení {device}, běhy: {', '.join(runs)}")

    df = sample_windows(P, a.n, a.seed)
    df.to_csv(out / "sample.tsv", sep="\t", index=False)
    seqs = fetch_sequences(P, df)
    tr = (df.split == "train").to_numpy()
    te = ~tr
    test_rc = [reverse_complement(s) for s, t in zip(seqs, te) if t]

    K = kmer_profile(seqs, k=4)
    probe_rows, rc_rows = [], []
    for target in TARGETS:
        y = df[target].to_numpy(dtype=float)
        r2, alpha = ridge_r2(K[tr], y[tr], K[te], y[te])
        probe_rows.append(dict(run="4mer_profile", pooling="-", layer="-", target=target, r2=r2, alpha=alpha))

    for run in runs:
        cache = out / f"{run}.npz"
        t0 = time.time()
        if cache.exists() and not a.recompute:
            E = {k: v.astype(np.float32) for k, v in np.load(cache).items()}
        else:
            model, tok = load_run(P.checkpoints / run, device=device)
            E = embed(model, tok, seqs, batch_size=a.batch, device=device)
            E_rc = embed(model, tok, test_rc, batch_size=a.batch, device=device)
            E.update({f"rc_{k}": v for k, v in E_rc.items()})
            np.savez_compressed(cache, **{k: v.astype(np.float16) for k, v in E.items()})
            del model
        for pool in POOLINGS:
            for lay in LAYERS:
                X = E[f"{pool}_{lay}"]
                for target in TARGETS:
                    y = df[target].to_numpy(dtype=float)
                    r2, alpha = ridge_r2(X[tr], y[tr], X[te], y[te])
                    probe_rows.append(dict(run=run, pooling=pool, layer=lay, target=target, r2=r2, alpha=alpha))
                rc_rows.append(dict(run=run, pooling=pool, layer=lay, **rc_metrics(X[te], E[f"rc_{pool}_{lay}"])))
        best = max(r["r2"] for r in probe_rows if r["run"] == run and r["target"] == "repeat_frac")
        print(f"{run}: hotovo za {time.time() - t0:.0f} s, nejlepší R² repetic {best:.3f}")

    pd.DataFrame(probe_rows).to_csv(out / "probes.csv", index=False)
    pd.DataFrame(rc_rows).to_csv(out / "rc.csv", index=False)
    print(f"výsledky: {out}")


if __name__ == "__main__":
    main()
