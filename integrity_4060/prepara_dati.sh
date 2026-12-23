#!/usr/bin/env bash
# Prepara i dati di training ufficiali della MiniPLE Challenge (Ultra-FineWeb L2 + L3) sulla macchina locale,
# con gli STESSI argomenti di scripts/train.sh del professore e le STESSE versioni delle librerie usate per il suo
# baseline (baselines/3b/packages.json). Alla fine verifica i file contro gli SHA256 canonici
# (baselines/3b/data.sha256). Non usa la GPU e non tocca la prova di integrita'.
#
# Uso:      bash prepara_dati.sh
# Opzioni:  WORK=/percorso      cartella di lavoro (predefinita ~/miniple_prova, la stessa della prova)
#           HF_TOKEN=hf_...     facoltativo: token Hugging Face (limiti di download piu' alti)
#
# Ripresa: se lo rilanci salta le fasi gia' concluse (ambiente, preparazione, verifica). Una preparazione
# interrotta a meta' NON si puo' riprendere dal punto in cui era: prepare_data.py legge un flusso mescolato
# e riparte da zero (lo script cancella i file parziali e ricomincia), come prescrive il professore.
set -uo pipefail
WORK="${WORK:-$HOME/miniple_prova}"
REPO="$WORK/miniple-challenge"; COMMIT=9d61d15
DATA_REL="data/ultrafineweb_3b"; DATA="$REPO/$DATA_REL"
OUT="$WORK/risultati/dati"; VENV="$WORK/venv_dati"
MIN_DISK_GB=25; MIN_RAM_GB=8
# Cache di Hugging Face dentro WORK (non in ~/.cache): al professore la prima preparazione e' fallita proprio
# perche' la cache L3 ha riempito la home. Qui si vede quanto occupa e si cancella con un comando.
export HF_HOME="$WORK/hf_cache"
export HF_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets" HF_XET_CACHE="$HF_HOME/xet" HF_ASSETS_CACHE="$HF_HOME/assets"
export PYTHONUNBUFFERED=1
# Tempo massimo di attesa per ogni lettura da Hugging Face: il default (10 s) e' pensato per reti da datacenter.
# Su una connessione di casa, con 10 file letti in parallelo, scade spesso ("The read operation timed out").
# Cambia solo quanto si aspetta prima di ritentare, non i dati scaricati.
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-60}" HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-30}"
mkdir -p "$OUT" "$HF_HOME"
exec > >(tee -a "$OUT/preparazione.log") 2>&1
step() { echo; echo "================ $* ($(date '+%d/%m %H:%M:%S'))"; }
fail() { echo; echo "ERRORE: $*"; echo "ERRORE: $*" > "$OUT/esito.txt"; exit 1; }
gb_free() { df -BG --output=avail "$1" | tail -1 | tr -dc 0-9; }

step "0. Sistema"
date; nproc; free -h; df -h "$WORK"
echo "HF_HUB_DOWNLOAD_TIMEOUT=$HF_HUB_DOWNLOAD_TIMEOUT s | HF_TOKEN $([[ -n "${HF_TOKEN:-}" ]] && echo impostato || echo assente)"
ram_gb=$(awk '/MemTotal/ {print int($2/1024/1024 + 0.5)}' /proc/meminfo)
free_gb=$(gb_free "$WORK")
echo "RAM vista da Linux: ${ram_gb} GB | spazio libero in $WORK: ${free_gb} GB"
if grep -qi microsoft /proc/version; then
  echo "WSL2 rilevato. Ricorda: (1) portatile in carica e sospensione di Windows disattivata, altrimenti il download"
  echo "  si interrompe e la preparazione riparte da zero; (2) i file stanno nel disco virtuale di Ubuntu, che vive su C:."
fi
(( free_gb >= MIN_DISK_GB )) || fail "servono almeno ${MIN_DISK_GB} GB liberi (dati 5,8 GB + cache Hugging Face + ambiente); ne hai ${free_gb}"
if (( ram_gb < MIN_RAM_GB )); then
  echo "ATTENZIONE: Linux vede solo ${ram_gb} GB di RAM. Di solito bastano, ma consiglio di alzare 'memory=' in .wslconfig"
  echo "  (vedi LEGGIMI). Proseguo; il consumo reale finisce in risorse.csv."
fi

step "1. Codice del professore e riferimenti congelati"
[[ -d "$REPO/.git" ]] || fail "non trovo $REPO: lancia prima prova_integrita.sh (scarica il codice e installa l'ambiente)"
head=$(git -C "$REPO" rev-parse HEAD); echo "commit: $head"
[[ "$head" == "$COMMIT"* ]] || fail "la repo e' al commit $head, non a $COMMIT (git -C $REPO checkout $COMMIT)"
git -C "$REPO" diff --quiet HEAD -- prepare_data.py data_progress.py tokenizer_utils.py validation_reference.py baselines/ \
  || fail "file della preparazione o di riferimento modificati rispetto a $COMMIT (git -C $REPO diff --stat)"
PY_MAIN="$REPO/.venv/bin/python"
[[ -x "$PY_MAIN" ]] || fail "manca l'ambiente ufficiale $REPO/.venv (lancia prima prova_integrita.sh)"
(cd "$REPO" && "$PY_MAIN" scripts/verify_artifacts.py --checkpoints none) || fail "verify_artifacts: riferimenti congelati non validi"

step "2. Ambiente per la preparazione con le versioni esatte del professore ($VENV)"
# Il professore impone solo datasets==5.0.1, ma il flusso dipende anche da huggingface_hub, fsspec, pyarrow e
# tokenizers. Oggi pip installerebbe versioni piu' nuove (es. huggingface_hub 2.x), quindi uso un ambiente separato
# con le versioni registrate in baselines/3b/packages.json. L'ambiente ufficiale .venv non viene toccato.
if [[ ! -f "$VENV/.pronto" ]]; then
  rm -rf "$VENV"
  python3.12 -m venv "$VENV" || fail "venv (serve python3.12-venv)"
  "$PY_MAIN" - "$REPO/baselines/3b/packages.json" > "$VENV/vincoli.txt" <<'PY' || fail "lettura di packages.json"
import json, sys
skip = ("torch", "triton", "nvidia-", "cuda-", "flash", "liger", "cut-cross", "pip", "setuptools", "wheel")
for p in json.load(open(sys.argv[1]))["packages"]:
    if not p["name"].lower().startswith(skip):
        print(f"{p['name']}=={p['version']}")
PY
  "$VENV/bin/python" -m pip install --upgrade pip -q || fail "pip"
  "$VENV/bin/python" -m pip install -c "$VENV/vincoli.txt" \
      datasets==5.0.1 huggingface_hub fsspec pyarrow tokenizers numpy tqdm hf-xet || fail "installazione delle librerie"
  touch "$VENV/.pronto"
fi
"$VENV/bin/python" -m pip freeze > "$OUT/ambiente_dati.txt"
"$VENV/bin/python" - <<'PY' || fail "le versioni installate non sono quelle del professore"
from importlib.metadata import version
prof = {"datasets": "5.0.1", "fsspec": "2026.6.0", "huggingface_hub": "1.33.0",
        "numpy": "2.5.3", "pyarrow": "25.0.1", "tokenizers": "0.23.2"}
bad = {k: (version(k), v) for k, v in prof.items() if version(k) != v}
for k, v in prof.items():
    print(f"  {k:16s} {version(k):10s} (professore {v})")
assert not bad, bad
print("versioni identiche al baseline del professore")
PY

step "3. Preparazione (CPU + rete, ore). Non chiudere il terminale"
if [[ -f "$DATA/metadata.json" ]]; then
  echo "gia' fatta: $DATA/metadata.json esiste, salto alla verifica"
else
  if [[ -e "$DATA" ]]; then
    echo "trovo una preparazione interrotta in $DATA (nessun metadata.json): la cancello e riparto da zero"
    du -sh "$DATA"; rm -rf -- "$DATA"
  fi
  # Monitor: ogni 60 s registra RAM del processo, RAM libera, disco libero, dimensione dati e cache.
  echo "ora,rss_prepare_MB,ram_disponibile_MB,disco_libero_GB,dati_MB,cache_hf_MB" > "$OUT/risorse.csv"
  (
    while sleep 60; do
      pid=$(pgrep -f "prepare_data.py --out-dir $DATA_REL" | head -1)
      rss=$([[ -n "$pid" ]] && ps -o rss= -p "$pid" | awk '{print int($1/1024)}')
      avail=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
      d=$(du -sm "$DATA" 2>/dev/null | cut -f1); c=$(du -sm "$HF_HOME" 2>/dev/null | cut -f1)
      echo "$(date '+%H:%M:%S'),${rss:-},$avail,$(gb_free "$WORK"),${d:-0},${c:-0}" >> "$OUT/risorse.csv"
    done
  ) & MON=$!
  trap 'kill $MON 2>/dev/null' EXIT
  t0=$(date +%s)
  # Stessi argomenti di scripts/train.sh (righe "prepare_args") del commit 9d61d15.
  (cd "$REPO" && "$VENV/bin/python" -u prepare_data.py --out-dir "$DATA_REL" \
      --stage1-tokens 2100000000 --decay-tokens 900000000 --mix-start-tokens 1500000000 --val-tokens 5000000 \
      --validation-reference baselines/validation/val_l2.bin --tokenizer-json baselines/validation/tokenizer.json)
  rc=$?
  kill $MON 2>/dev/null
  secs=$(( $(date +%s) - t0 )); printf 'durata preparazione: %dh %02dm\n' $((secs/3600)) $((secs%3600/60)) | tee "$OUT/durata.txt"
  if (( rc != 0 )); then
    if tail -c 20000 "$OUT/preparazione.log" | grep -q "Generated validation differs\|validation SHA256 mismatch"; then
      fail "la validazione ricostruita NON coincide con quella del professore: i dati non sarebbero confrontabili. Manda preparazione.log"
    fi
    fail "prepare_data.py terminato con codice $rc (spesso un'interruzione di rete). Rilancia: riparte da zero. Ultime righe in preparazione.log"
  fi
  echo "Picco di RAM del processo (MB): $(cut -d, -f2 "$OUT/risorse.csv" | sort -n | tail -1)"
fi

step "4. Verifica: controllo del professore + SHA256 canonici"
if [[ -f "$OUT/sha256_ok" ]]; then
  echo "gia' verificata"
else
  (cd "$REPO" && CUDA_VISIBLE_DEVICES="" "$PY_MAIN" -u train.py --data-dir "$DATA_REL" --validate-data-only) \
    || fail "train.py --validate-data-only ha rifiutato i dati"
  echo "Calcolo gli SHA256 (qualche minuto)..."
  (cd "$DATA" && sha256sum --check ../../baselines/3b/data.sha256) | tee "$OUT/sha256_check.txt"
  if [[ ${PIPESTATUS[0]} -ne 0 ]]; then
    (cd "$DATA" && sha256sum *.bin tokenizer.json) > "$OUT/sha256_miei.txt"
    fail "almeno un file NON coincide con il professore (vedi sha256_check.txt e sha256_miei.txt). Non usare il suo baseline come controllo senza parlarne"
  fi
  cp "$DATA/metadata.json" "$OUT/metadata.json"
  touch "$OUT/sha256_ok"
fi
{
  echo "DATI IDENTICI A QUELLI DEL PROFESSORE: i 4 file di training, la validazione e il tokenizer coincidono con"
  echo "baselines/3b/data.sha256 (commit $COMMIT). Il baseline ufficiale vale come controllo per la traccia A."
  cat "$OUT/sha256_check.txt"; cat "$OUT/durata.txt" 2>/dev/null
} | tee "$OUT/esito.txt"

step "5. Spazio"
du -sh "$DATA" "$HF_HOME" "$VENV" 2>/dev/null
echo "La cache in $HF_HOME non serve piu': puoi cancellarla con  rm -rf $HF_HOME"
echo "Per copiare i dati sulla 3090 segui la sezione 'Copia sulla 3090' del LEGGIMI."
