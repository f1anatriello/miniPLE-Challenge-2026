#!/usr/bin/env bash
# Run "no-PLE, 25 layer" sulla 3090 (RunPod): stessa ricetta del baseline (scripts/train.sh, seed 1337,
# 2.999.910.400 token, micro-batch 20 x accum 4), modello a 25 layer con il pattern di R-like e --ple-dim 0.
# Gradient checkpointing spento (stima ~21-22,5 GiB su 24); se va in OOM riparte da latest.pt con il gc.
#   bash coda_noPLE25.sh
# Se il processo si interrompe, rilancia lo stesso comando: salta cio' che e' finito e riprende da latest.pt.
# Variabili opzionali: FERMA_POD=0 per NON fermare il Pod alla fine (default: lo ferma).
#                      NTFY_TOPIC=nome per avvisi sul telefono con l'app ntfy.
#                      RIVALUTA_BASELINE=1 per rivalutare anche il checkpoint 3B del professore su questa GPU.
#                      GC=1 per usare il gradient checkpointing fin dall'inizio.
set -uo pipefail
NAME=${NAME:-noPLE-25L}
ARGS=${ARGS:-"--n-layers 25 --ple-dim 0 --d-ff 3072 --attention-pattern GGLLLGLLLGLLLGLLLGLLLGLLG"}
[[ ${GC:-0} == 1 && $ARGS != *grad-checkpointing* ]] && ARGS="$ARGS --grad-checkpointing"
PARAMS_ATTESI=${PARAMS_ATTESI:-139,791,560}
REPO=${REPO:-/workspace/miniple-challenge}
DATA=${DATA:-$REPO/data/ultrafineweb_3b}
PY=$REPO/.venv/bin/python
FERMA_POD=${FERMA_POD:-1}
cd "$REPO" || exit 1
mkdir -p runs; LOG=runs/coda_$NAME.log; out=runs/$NAME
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

log "=== avvio $NAME (GPU: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)) ==="
[[ "$(git rev-parse --short=7 HEAD)" == 9d61d15 ]] || die "la repo non e' al commit 9d61d15"
grep -q "shape-flags" train.py         || die "train.py non ha i flag di forma (esegui la cella delle patch)"
grep -q "# no-ple" model.py            || die "model.py non ha la patch no-ple (esegui la cella delle patch)"
[[ -f scripts/train_shape.sh ]]        || die "manca scripts/train_shape.sh (esegui la cella delle patch)"

# Tracciabilita' per il report: diff del codice, ambiente, GPU
mkdir -p "$out"
git diff model.py train.py > "$out/codice.diff"; diff scripts/train.sh scripts/train_shape.sh > "$out/launcher.diff"
git rev-parse HEAD > "$out/commit.txt"
nvidia-smi -q > "$out/nvidia_smi.txt" 2>&1; "$PY" -m pip freeze > "$out/pip_freeze.txt" 2>&1
"$PY" -c 'import torch,flash_attn,liger_kernel,datasets;print("torch",torch.__version__,"flash",flash_attn.__version__,"datasets",datasets.__version__)' > "$out/environment.txt"

# Dati: SHA256 contro il manifest del baseline + controllo ufficiale
if ! grep -q "verified" "$out/sha256.txt" 2>/dev/null; then
  (cd "$DATA" && sha256sum --check "$REPO/baselines/3b/data.sha256") > "$out/sha256.txt" 2>&1 \
    || { cat "$out/sha256.txt"; die "SHA256 dei dati NON coincide"; }
  CUDA_VISIBLE_DEVICES="" "$PY" train.py --data-dir "$DATA" --validate-data-only >> "$out/sha256.txt" 2>&1 \
    || die "validate-data-only fallito"
fi
log "dati: SHA256 OK"

# Baseline rivalutato su questa GPU (facoltativo: sulla 3090 di RunPod era gia' 3.0082 identico)
if [[ ${RIVALUTA_BASELINE:-0} == 1 && ! -f runs/baseline_validation.json ]]; then
  [[ -f baselines/3b/final_l3_mix.pt ]] || "$PY" scripts/download_checkpoints.py --checkpoint 3b
  "$PY" scripts/verify_artifacts.py --checkpoints 3b || die "checkpoint del baseline non verificato"
  "$PY" scripts/evaluate_loss.py --checkpoint baselines/3b/final_l3_mix.pt --data-dir baselines/validation \
    --batch-size 20 --out runs/baseline_validation.json || die "valutazione del baseline fallita"
  log "baseline rivalutato: $("$PY" -c 'import json;print(json.load(open("runs/baseline_validation.json"))["loss"])')"
fi

# Training: fino a 3 tentativi, ripresa da latest.pt; se va in OOM passa al gradient checkpointing (da dichiarare)
AVVIATO=1   # da qui in poi, se lo script termina (bene o male), ferma il Pod
for try in 1 2 3; do
  [[ -f $out/final_l3_mix.pt ]] && break
  extra=()
  if [[ -f $out/latest.pt ]]; then extra=(--resume "$out/latest.pt"); log "$NAME: riprende da latest.pt"
  elif [[ -e $out/metrics.jsonl ]]; then
    ts=$(date +%s); mkdir -p "${out}_tentativi"
    mv "$out/metrics.jsonl" "${out}_tentativi/metrics_$ts.jsonl"; mv "$out/train.log" "${out}_tentativi/train_$ts.log" 2>/dev/null
    log "$NAME: tentativo precedente senza checkpoint spostato in ${out}_tentativi (*_$ts)"
  fi
  log "$NAME: avvio (tentativo $try) $ARGS ${extra[*]:-}"
  avvisa "$NAME: training avviato (tentativo $try)"
  SHAPE_ARGS="$ARGS" OUT_DIR=$out DATA_DIR=$DATA bash scripts/train_shape.sh "${extra[@]}"; rc=$?
  log "$NAME: uscita con codice $rc"
  if [[ $rc != 0 ]] && grep -qi "out of memory" "$out/train.log" && [[ $ARGS != *grad-checkpointing* ]]; then
    ARGS="$ARGS --grad-checkpointing"; log "$NAME: OOM -> continua con gradient checkpointing (da dichiarare)"
  fi
done
[[ -f $out/final_l3_mix.pt ]] || die "$NAME non completata: vedi $out/train.log"
grep -q "trainable parameters: $PARAMS_ATTESI" "$out/train.log" || log "ATTENZIONE: numero di parametri diverso da $PARAMS_ATTESI"
picco=$(grep -o "peak [0-9.]* GiB" "$out/train.log" | awk '{print $2}' | sort -g | tail -n1)
log "$NAME: picco di memoria ${picco:-?} GiB; gradient checkpointing: $([[ $ARGS == *grad-checkpointing* ]] && echo SI || echo no)"
avvisa "$NAME: training finito, parte la valutazione"

# Validazione congelata (stesso evaluator e batch di baseline, R-like, W-like) + hash
[[ -f $out/validation.json ]] || "$PY" scripts/evaluate_loss.py --checkpoint "$out/final_l3_mix.pt" \
   --data-dir baselines/validation --batch-size 20 --out "$out/validation.json" || die "validazione fallita"
sha256sum "$out/final_l3_mix.pt" > "$out/final_l3_mix.sha256"
log "$NAME: CE $("$PY" -c "import json;print(json.load(open('$out/validation.json'))['loss'])") (baseline 3.0082)"

# Benchmark: stessa suite a 4 task; lm_eval installato una volta con torch/numpy/datasets bloccati
if [[ ! -f runs/eval_deps_ok ]]; then
  "$PY" -m pip freeze | grep -iE '^(torch|numpy|datasets|tokenizers|triton)==' > runs/constraints.txt
  "$PY" -m pip install -q -c runs/constraints.txt -r requirements-eval.txt >> runs/eval_install.log 2>&1 \
    || die "installazione di lm_eval fallita: vedi runs/eval_install.log"
  "$PY" -m pip freeze > runs/pip_freeze_dopo_eval.txt; touch runs/eval_deps_ok
fi
[[ -f $out/evaluation.json ]] || "$PY" scripts/evaluate.py --checkpoint "$out/final_l3_mix.pt" \
   --data-dir baselines/validation --batch-size 8 --out "$out/evaluation.json" > "$out/benchmarks.log" 2>&1 \
   || die "benchmark falliti: vedi $out/benchmarks.log"
log "$NAME: benchmark $("$PY" -c "import json;r=json.load(open('$out/evaluation.json'))['results'];print(' | '.join(f'{k} {v[m]:.4f}' for k,m in [('hellaswag','acc_norm,none'),('piqa','acc,none'),('arc_easy','acc,none'),('arc_challenge','acc_norm,none')] for v in [r[k]]))")"

# Pacchetto piccolo da scaricare (tutto tranne i .pt) + copia dello script e del launcher
shopt -s nullglob
cp scripts/train_shape.sh "$0" "$out/" 2>/dev/null
pacco=("$out" "$LOG")
for f in "${out}_tentativi" runs/baseline_validation.json runs/eval_install.log; do [[ -e $f ]] && pacco+=("$f"); done
tar czf "runs/${NAME}_risultati.tar.gz" --exclude='*.pt' "${pacco[@]}" || die "pacchetto dei risultati non creato"
log "=== $NAME COMPLETATA: scarica runs/${NAME}_risultati.tar.gz e $out/final_l3_mix.pt (+ .sha256) ==="