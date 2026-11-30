"""
Délky tréninků všech běhů v checkpoints/ (pro tabulku do textu).

    python scripts/run_times.py            # všechny běhy
    python scripts/run_times.py S_kmer6    # jen vybrané

Novější běhy mají přesný čas v run_info.json. U starších se čas odhadne z metrics.csv:
každý řádek tréninku nese rychlost (nt_per_s) za posledních log_every kroků, takže
čas úseku = přírůstek viděných nukleotidů / rychlost. Odhad zahrnuje i validace
(projeví se poklesem rychlosti v následujícím úseku), nezahrnuje start (načtení dat).
"""

from __future__ import annotations

import csv
import json
import sys

from dnalm.utils.paths import get_paths


def estimate_from_metrics(path) -> tuple[float, int]:
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "train" and r["nt_per_s"]]
    rows.sort(key=lambda r: int(r["step"]))
    seconds, prev_seen = 0.0, 0
    for r in rows:
        seen, speed = int(float(r["seen_nt"])), float(r["nt_per_s"])
        if speed > 0:
            seconds += (seen - prev_seen) / speed
        prev_seen = seen
    return seconds, int(rows[-1]["step"]) if rows else 0


def main(names: list[str]) -> None:
    P = get_paths()
    runs = sorted(d for d in P.checkpoints.iterdir() if d.is_dir() and (d / "metrics.csv").exists())
    if names:
        runs = [d for d in runs if d.name in names]
    print(f"{'běh':<22}{'kroky':>8}{'čas [h]':>10}  zdroj / zařízení")
    for d in runs:
        info_path = d / "run_info.json"
        if info_path.exists():
            info = json.loads(info_path.read_text())
            devices = ", ".join(sorted({s["device"] for s in info["sessions"]}))
            print(f"{d.name:<22}{info['steps_done']:>8}{info['train_time_h']:>10.2f}  run_info: {devices}")
        else:
            sec, steps = estimate_from_metrics(d / "metrics.csv")
            print(f"{d.name:<22}{steps:>8}{sec / 3600:>10.2f}  odhad z metrics.csv")


if __name__ == "__main__":
    main(sys.argv[1:])
