#!/usr/bin/env bash
# Due fasi sulla stessa 3090 (vedi LEGGIMI.md):
#   bash coda_R_W.sh fase1   controlli -> rivalutazione baseline -> prova di memoria R -> R-like -> validazione e benchmark di R-like
#   bash coda_R_W.sh fase2   prova di memoria W -> W-like -> validazione e benchmark di W-like -> risultati.tar.gz
# Se il processo si interrompe, rilanciare la stessa fase: salta cio' che e' finito e riprende da latest.pt.
set -uo pipefail
FASE=${1:-}
[[ $FASE == fase1 || $FASE == fase2 ]] || { echo "Uso: bash coda_R_W.sh fase1|fase2"; exit 2; }
REPO=${REPO:-/workspace/miniple-challenge}
DATA=${DATA:-$REPO/data/ultrafineweb_3b}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)          # cartella con patch_shape.py e prova_bench.py
PY=$REPO/.venv/bin/python
cd "$REPO" || exit 1
mkdir -p runs; LOG=runs/coda.log
log() { echo "$(date -Is) $*" | tee -a "$LOG"; }
die() { log "STOP: $*"; exit 1; }

R_ARGS="--n-layers 25 --ple-dim 8 --d-ff 3072 --attention-pattern GGLLLGLLLGLLLGLLLGLLLGLLG --grad-checkpointing"
W_ARGS="--n-layers 18 --ple-dim 8 --d-ff 4590 --attention-pattern GGLLLGLLLGLLLGLLLG"

log "=== avvio $FASE (GPU: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)) ==="

# 1. Codice: flag di forma in train.py e launcher = copia di scripts/train.sh con ${SHAPE_ARGS}
grep -q "shape-flags" train.py || "$PY" "$HERE/patch_shape.py" train.py || die "patch di train.py fallita"
if [[ ! -f scripts/train_shape.sh ]]; then
  "$PY" - <<'PYEOF' || die "launcher non creato"
from pathlib import Path
s = Path("scripts/train.sh").read_text()
old = '  "$@" 2>&1 | tee -a "$out_dir/train.log"\n'
assert s.count(old) == 1, "riga del launcher non trovata"
Path("scripts/train_shape.sh").write_text(s.replace(old, '  ${SHAPE_ARGS:-} "$@" 2>&1 | tee -a "$out_dir/train.log"\n'))
PYEOF
fi
git diff train.py > runs/train_py.diff; diff scripts/train.sh scripts/train_shape.sh > runs/launcher.diff
git rev-parse HEAD > runs/commit.txt
nvidia-smi -q > "runs/nvidia_smi_$FASE.txt" 2>&1; "$PY" -m pip freeze > "runs/pip_freeze_$FASE.txt" 2>&1
"$PY" -c 'import torch,flash_attn,liger_kernel,datasets;print("torch",torch.__version__,"flash",flash_attn.__version__,"datasets",datasets.__version__)' | tee runs/environment.txt

# 2. Dati: SHA256 contro il manifest del baseline
if ! grep -q "frozen validation/tokenizer verified" runs/sha256_3090.txt 2>/dev/null; then   # scritto solo se entrambi i controlli passano
  (cd "$DATA" && sha256sum --check "$REPO/baselines/3b/data.sha256") > runs/sha256_3090.txt 2>&1 \
    || { cat runs/sha256_3090.txt; die "SHA256 dei dati NON coincide"; }
  CUDA_VISIBLE_DEVICES="" "$PY" train.py --data-dir "$DATA" --validate-data-only >> runs/sha256_3090.txt 2>&1 \
    || die "validate-data-only fallito"
fi
log "dati: SHA256 OK"

# 3. Baseline rivalutato su questa macchina (stesso evaluator delle nostre run)
if [[ ! -f runs/baseline_validation.json ]]; then
  [[ -f baselines/3b/final_l3_mix.pt ]] || "$PY" scripts/download_checkpoints.py --checkpoint 3b
  "$PY" scripts/verify_artifacts.py --checkpoints 3b || die "checkpoint del baseline non verificato"
  "$PY" scripts/evaluate_loss.py --checkpoint baselines/3b/final_l3_mix.pt --data-dir baselines/validation \
    --batch-size 20 --out runs/baseline_validation.json || die "valutazione del baseline fallita"
fi
log "baseline rivalutato: $("$PY" -c 'import json;print(json.load(open("runs/baseline_validation.json"))["loss"])')"

# 4. Funzioni: prova di memoria a micro-batch 20 (caso peggiore: loss sul vocabolario completo), run, valutazione
probe() {  # $1 config, $2 nome file, $3 eventuale --gc
  [[ -f runs/$2.json ]] || "$PY" "$HERE/prova_bench.py" --repo "$REPO" --config "$1" --micro-batch 20 \
     --compile-mode max-autotune-no-cudagraphs ${3:-} --out "runs/$2.json" >> runs/memoria.log 2>&1
  "$PY" -c "import json;r=json.load(open('runs/$2.json'));print(r['status'],round(r.get('peak_reserved_gib',0),2),round(r.get('step_s',0),3))"
}

# Fino a 3 tentativi per run: se esiste latest.pt riprende da li'.
run() {  # $1 nome, $2 flag
  local name=$1 args=$2 out=runs/$1 try rc extra
  for try in 1 2 3; do
    [[ -f $out/final_l3_mix.pt ]] && { log "$name finita"; return 0; }
    extra=()
    if [[ -f $out/latest.pt ]]; then extra=(--resume "$out/latest.pt"); log "$name: riprende da latest.pt"
    elif [[ -e $out/metrics.jsonl ]]; then mv "$out" "${out}_tentativo_senza_checkpoint_$(date +%s)"; fi
    log "$name: avvio (tentativo $try) $args ${extra[*]:-}"
    SHAPE_ARGS="$args" OUT_DIR=$out DATA_DIR=$DATA bash scripts/train_shape.sh "${extra[@]}"; rc=$?
    log "$name: uscita con codice $rc"
    if [[ $rc != 0 ]] && grep -qi "out of memory" "$out/train.log" && [[ $args != *grad-checkpointing* ]]; then
      args="$args --grad-checkpointing"; log "$name: OOM -> continua con checkpointing (da dichiarare)"
    fi
  done
  [[ -f $out/final_l3_mix.pt ]]
}
evaluate() {  # validazione congelata + hash del checkpoint finale
  local out=runs/$1
  [[ -f $out/validation.json ]] || "$PY" scripts/evaluate_loss.py --checkpoint "$out/final_l3_mix.pt" \
     --data-dir baselines/validation --batch-size 20 --out "$out/validation.json" || die "validazione di $1 fallita"
  sha256sum "$out/final_l3_mix.pt" > "$out/final_l3_mix.sha256"
  log "$1: CE $("$PY" -c "import json;print(json.load(open('$out/validation.json'))['loss'])")"
}
benchmark() {  # suite completa a 4 task, senza --limit. Le librerie di valutazione si installano una volta,
               # con torch/numpy/datasets/tokenizers bloccati alle versioni del training.
  if [[ ! -f runs/eval_deps_ok ]]; then
    "$PY" -m pip freeze | grep -iE '^(torch|numpy|datasets|tokenizers|triton)==' > runs/constraints.txt
    "$PY" -m pip install -q -c runs/constraints.txt -r requirements-eval.txt >> runs/eval_install.log 2>&1 \
      || die "installazione di lm_eval fallita: vedi runs/eval_install.log"
    "$PY" -m pip freeze > runs/pip_freeze_dopo_eval.txt; touch runs/eval_deps_ok
  fi
  [[ -f runs/$1/evaluation.json ]] || "$PY" scripts/evaluate.py --checkpoint "runs/$1/final_l3_mix.pt" \
     --data-dir baselines/validation --batch-size 8 --out "runs/$1/evaluation.json" > "runs/$1/benchmarks.log" 2>&1 \
     || die "benchmark di $1 falliti: vedi runs/$1/benchmarks.log"
  log "$1: benchmark $("$PY" -c "import json;r=json.load(open('runs/$1/evaluation.json'))['results'];print(' | '.join(f'{k} {v[m]:.4f}' for k,m in [('hellaswag','acc_norm,none'),('piqa','acc,none'),('arc_easy','acc,none'),('arc_challenge','acc_norm,none')] for v in [r[k]]))")"
}

if [[ $FASE == fase1 ]]; then
  read -r rs rmem rstep <<< "$(probe rlike mem_rlike_gc --gc)"
  log "memoria R-like con checkpointing: $rs, riservata $rmem GiB, $rstep s per micro-batch"
  [[ $rs == ok ]] || die "R-like non entra nemmeno con checkpointing: vedi runs/memoria.log"
  run R-like "$R_ARGS" || die "R-like non completata: vedi runs/R-like/train.log"
  evaluate R-like
  benchmark R-like
  log "=== FASE 1 COMPLETATA: guarda i risultati di R-like, poi lancia la fase 2. NON fermare il Pod. ==="
  exit 0
fi

# ---------------- fase 2 ----------------
[[ -f runs/R-like/validation.json ]] || die "prima completa la fase 1"
if [[ -z "${W_GC:-}" ]]; then
  read -r ws wmem wstep <<< "$(probe wlike mem_wlike)"
  log "memoria W-like senza checkpointing: $ws, riservata $wmem GiB"
  if [[ $ws == ok ]] && "$PY" -c "import sys;sys.exit(0 if $wmem <= 22.5 else 1)"; then W_GC=0; else W_GC=1; fi
fi
[[ $W_GC == 1 ]] && W_ARGS="$W_ARGS --grad-checkpointing"
log "W-like: checkpointing = $W_GC"
run W-like "$W_ARGS" || die "W-like non completata: vedi runs/W-like/train.log"
evaluate W-like
benchmark R-like
benchmark W-like

# 7. Pacchetto da scaricare (tutto tranne i checkpoint intermedi)
shopt -s nullglob
tar czf runs/risultati.tar.gz --exclude='*.pt' runs/*.txt runs/*.json runs/*.diff runs/*.log \
  runs/R-like runs/W-like runs/*_tentativo_* scripts/train_shape.sh
log "=== CODA COMPLETATA: scarica runs/risultati.tar.gz e i due final_l3_mix.pt, poi puoi terminare il Pod ==="
