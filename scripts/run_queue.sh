#!/usr/bin/env bash
# Spustí několik tréninků za sebou (na serveru bez plánovače úloh, např. aibox1a).
#   bash scripts/run_queue.sh S_kmer2 S_kmer3 S_kmer4
# Běh, který spadne, se zapíše a fronta pokračuje dalším. Hotové běhy (mají final/) přeskočí,
# rozběhnuté naváže od last.pt. Výpis každého běhu jde i do $DNALM_ROOT/logs/<název>.log.
set -uo pipefail
# PYTHONUNBUFFERED: výpis přes rouru (tee) by se jinak vypisoval po velkých blocích, ne průběžně
cd "$(dirname "$0")/.."
: "${DNALM_ROOT:?Nastav DNALM_ROOT (např. v ~/.bashrc)}"
mkdir -p "$DNALM_ROOT/logs"
for name in "$@"; do
  if [ -d "$DNALM_ROOT/checkpoints/$name/final" ]; then
    echo "== $name: už hotový, přeskakuji"; continue
  fi
  echo "== $name: start $(date '+%F %T')"
  PYTHONUNBUFFERED=1 python -m dnalm.pretrain --config "configs/pretrain/$name.yaml" 2>&1 | tee -a "$DNALM_ROOT/logs/$name.log"
  echo "== $name: konec $(date '+%F %T'), návratový kód ${PIPESTATUS[0]}"
done
