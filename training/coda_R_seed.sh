#!/usr/bin/env bash
# R-like ripetuta con un altro seed, stessa 3090, stessa ricetta della fase 1 di coda_R_W.sh.
#   bash coda_R_seed.sh            -> seed 1338, cartella runs/R-like-s1338
#   SEED=1339 bash coda_R_seed.sh  -> seed 1339, cartella runs/R-like-s1339
# Non tocca runs/R-like ne' runs/W-like. Se il processo si interrompe, rilancia lo stesso comando:
# salta cio' che e' finito e riprende da latest.pt.
# Variabili opzionali: FERMA_POD=0 per NON fermare il Pod alla fine (default: lo ferma, per non pagare GPU a vuoto).
#                      NTFY_TOPIC=nome per ricevere avvisi sul telefono con l'app ntfy (default: nessun avviso).
set -uo pipefail
SEED=${SEED:-1338}
NAME=R-like-s$SEED
REPO=${REPO:-/workspace/miniple-challenge}
DATA=${DATA:-$REPO/data/ultrafineweb_3b}
PY=$REPO/.venv/bin/python
FERMA_POD=${FERMA_POD:-1}
cd "$REPO" || exit 1
LOG=runs/coda_s$SEED.log
log() { echo "$(date -Is) $*" | tee -a "$LOG"; }
avvisa() { [[ -n "${NTFY_TOPIC:-}" ]] && curl -s -m 10 -d "$*" "https://ntfy.sh/$NTFY_TOPIC" >/dev/null || true; }
fine() {
  local rc=$?
  avvisa "$NAME: script terminato (codice $rc). Ultima riga: $(tail -n1 "$LOG")"
  if [[ ${AVVIATO:-0} == 1 && $FERMA_POD == 1 && -n "${RUNPOD_POD_ID:-}" ]] && command -v runpodctl >/dev/null; then
    log "fermo il Pod $RUNPOD_POD_ID (i file in /workspace restano)"; sleep 30; runpodctl stop pod "$RUNPOD_POD_ID"
  fi
}
die() { log "STOP: $*"; exit 1; }
trap fine EXIT

# Stessa forma di R-like (fase 1), cambia solo il seed. train_shape.sh mette SHAPE_ARGS DOPO il
# "--seed 1337" di scripts/train.sh, e argparse tiene l'ultimo valore: vince --seed $SEED.
R_ARGS="--n-layers 25 --ple-dim 8 --d-ff 3072 --attention-pattern GGLLLGLLLGLLLGLLLGLLLGLLG --grad-checkpointing --seed $SEED"

log "=== avvio $NAME (GPU: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)) ==="
[[ $NAME != R-like ]] || die "nome uguale alla run originale"
grep -q "shape-flags" train.py         || die "train.py non ha i flag di forma: la fase 1 non e' stata fatta su questo Pod?"
[[ -f scripts/train_shape.sh ]]        || die "manca scripts/train_shape.sh (creato dalla fase 1)"
[[ "$(git rev-parse --short=7 HEAD)" == 9d61d15 ]] || die "la repo non e' al commit 9d61d15"
[[ -f runs/baseline_validation.json ]] || die "manca runs/baseline_validation.json"

# Dati: SHA256 di nuovo, perche' il Pod e' stato fermato e riavviato (pochi minuti)
(cd "$DATA" && sha256sum --check "$REPO/baselines/3b/data.sha256") > "runs/sha256_s$SEED.txt" 2>&1 \
  || { cat "runs/sha256_s$SEED.txt"; die "SHA256 dei dati NON coincide"; }
log "dati: SHA256 OK"

out=runs/$NAME
AVVIATO=1   # da qui in poi, se lo script termina (bene o male), ferma il Pod
for try in 1 2 3; do
  [[ -f $out/final_l3_mix.pt ]] && break
  extra=()
  if [[ -f $out/latest.pt ]]; then extra=(--resume "$out/latest.pt"); log "$NAME: riprende da latest.pt"
  elif [[ -e $out/metrics.jsonl ]]; then mv "$out" "${out}_tentativo_senza_checkpoint_$(date +%s)"; fi
  log "$NAME: avvio (tentativo $try) $R_ARGS ${extra[*]:-}"
  avvisa "$NAME: training avviato (tentativo $try)"
  SHAPE_ARGS="$R_ARGS" OUT_DIR=$out DATA_DIR=$DATA bash scripts/train_shape.sh "${extra[@]}"; rc=$?
  log "$NAME: uscita con codice $rc"
done
[[ -f $out/final_l3_mix.pt ]] || die "$NAME non completata: vedi $out/train.log"
avvisa "$NAME: training finito, parte la valutazione"

# Validazione congelata (stesso evaluator e batch della fase 1) + hash
[[ -f $out/validation.json ]] || "$PY" scripts/evaluate_loss.py --checkpoint "$out/final_l3_mix.pt" \
   --data-dir baselines/validation --batch-size 20 --out "$out/validation.json" || die "validazione fallita"
sha256sum "$out/final_l3_mix.pt" > "$out/final_l3_mix.sha256"
log "$NAME: CE $("$PY" -c "import json;print(json.load(open('$out/validation.json'))['loss'])")"

# Benchmark: stessa suite a 4 task (lm_eval e' gia' installato dalla fase 1)
[[ -f runs/eval_deps_ok ]] || die "librerie di valutazione mancanti (runs/eval_deps_ok)"
[[ -f $out/evaluation.json ]] || "$PY" scripts/evaluate.py --checkpoint "$out/final_l3_mix.pt" \
   --data-dir baselines/validation --batch-size 8 --out "$out/evaluation.json" > "$out/benchmarks.log" 2>&1 \
   || die "benchmark falliti: vedi $out/benchmarks.log"
log "$NAME: benchmark $("$PY" -c "import json;r=json.load(open('$out/evaluation.json'))['results'];print(' | '.join(f'{k} {v[m]:.4f}' for k,m in [('hellaswag','acc_norm,none'),('piqa','acc,none'),('arc_easy','acc,none'),('arc_challenge','acc_norm,none')] for v in [r[k]]))")"

shopt -s nullglob
tar czf "runs/${NAME}_risultati.tar.gz" --exclude='*.pt' "$out" "$LOG" "runs/sha256_s$SEED.txt" runs/${NAME}_tentativo_*
log "=== $NAME COMPLETATA: scarica runs/${NAME}_risultati.tar.gz e $out/final_l3_mix.pt (+ .sha256) ==="
