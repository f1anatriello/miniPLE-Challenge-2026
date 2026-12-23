#!/usr/bin/env bash
# Misure aggiuntive: R-like e W-like CON gradient checkpointing a micro-batch grandi (8, 12, 16, 20).
# Con mb 1, 2, 4 il picco era piatto (~2,5 GiB): li' comanda la memoria fissa (pesi, gradienti, ottimizzatore),
# non le attivazioni, quindi la retta verso mb 20 non era credibile. Qui misuriamo dove le attivazioni pesano,
# fino a mb 20 se entra negli 8 GB: in quel caso la memoria della run vera e' misurata, non stimata.
# Riusa prova_bench.py (stessa cartella) e scrive nella stessa cartella della prova: $WORK/risultati/bench.
# Uso: bash prova_gc_extra.sh             (MBS="8 12 16 20" e CONFIGS="rlike wlike" per cambiare la lista)
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="${WORK:-$HOME/miniple_prova}"
REPO="$WORK/miniple-challenge"; OUT="$WORK/risultati"
MBS="${MBS:-8 12 16 20}"; CONFIGS="${CONFIGS:-rlike wlike}"
PY="$REPO/.venv/bin/python"
mkdir -p "$OUT/bench"
exec > >(tee -a "$OUT/gc_extra.log") 2>&1
echo "================ Misure extra con gradient checkpointing ($(date '+%d/%m %H:%M:%S'))"
[[ -x "$PY" ]] || { echo "ERRORE: manca $PY, lancia prima prova_integrita.sh"; exit 1; }
[[ -f "$HERE/prova_bench.py" ]] || { echo "ERRORE: prova_bench.py deve stare nella stessa cartella di questo script"; exit 1; }
# Memoria gia' occupata da Windows/altri programmi: riduce quella disponibile per le misure.
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv | tee "$OUT/gc_extra_gpu.csv"

for cfg in $CONFIGS; do
  for mb in $MBS; do
    tag="${cfg}_mb${mb}_gc1_default"
    if [[ ! -f "$OUT/bench/$tag.json" ]]; then
      echo "--- $tag"
      (cd "$REPO" && timeout 3600 "$PY" "$HERE/prova_bench.py" --repo "$REPO" --config "$cfg" --micro-batch "$mb" \
         --compile-mode default --gc --out "$OUT/bench/$tag.json") > "$OUT/bench/$tag.log" 2>&1 \
         || echo "misura fallita: $tag (vedi bench/$tag.log)"
      tail -n 1 "$OUT/bench/$tag.log"
    else
      echo "gia' fatto: $tag"
    fi
    st=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("status","?"))' "$OUT/bench/$tag.json" 2>/dev/null || echo mancante)
    if [[ "$st" != ok ]]; then
      echo "  $tag: $st -> non provo micro-batch piu' grandi per $cfg"
      break
    fi
  done
done

echo; echo "================ Riepilogo aggiornato"
"$PY" "$HERE/prova_riepilogo.py" "$OUT" | tee "$OUT/riepilogo.txt"
echo; echo "Fatto. Manda gc_extra.log, riepilogo.txt e i nuovi file bench/*_gc1_default.* (mb 8-20)."
