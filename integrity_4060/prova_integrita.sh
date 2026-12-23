#!/usr/bin/env bash
# Prova di integrita' prima della 3090: ambiente ufficiale, test del professore, patch dei flag di forma,
# misure di memoria/velocita' di baseline, R-like e W-like, valutazione del checkpoint 3B ufficiale.
# Linux x86_64 o WSL2 (Ubuntu 24.04), Python 3.12, GPU NVIDIA. Durata ~2-3 h. Non allena nessun modello.
# Uso: bash prova_integrita.sh            (WORK=/percorso per cambiare cartella di lavoro)
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="${WORK:-$HOME/miniple_prova}"
REPO="$WORK/miniple-challenge"; OUT="$WORK/risultati"; COMMIT=9d61d15
mkdir -p "$OUT/bench"
exec > >(tee -a "$OUT/prova.log") 2>&1
step() { echo; echo "================ $* ($(date '+%H:%M:%S'))"; }
fail() { echo "ERRORE: $*"; exit 1; }

step "0. Sistema"
nvidia-smi || fail "nvidia-smi non funziona: in WSL2 serve il driver NVIDIA di Windows, non installarne uno in Ubuntu"
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv | tee "$OUT/gpu.csv"
python3.12 --version || fail "serve Python 3.12 (sudo apt install python3.12-venv)"
free -g; df -h "$WORK"

step "1. Codice del professore al commit $COMMIT"
[[ -d "$REPO" ]] || git clone https://github.com/spindro/miniple-challenge.git "$REPO" || fail "clone"
git -C "$REPO" checkout -- train.py model.py 2>/dev/null
git -C "$REPO" checkout -q "$COMMIT" || fail "checkout"
git -C "$REPO" rev-parse HEAD | tee "$OUT/commit.txt"

step "2. Ambiente ufficiale (scripts/install.sh: torch 2.8.0 cu128, FlashAttention 2.8.3, Liger 0.8.4)"
[[ -x "$REPO/.venv/bin/python" ]] || (cd "$REPO" && bash scripts/install.sh) || fail "install.sh"
PY="$REPO/.venv/bin/python"
"$PY" -m pip freeze > "$OUT/environment.txt"
"$PY" -c 'import torch,flash_attn,liger_kernel; print("torch",torch.__version__,"| flash",flash_attn.__version__,"| bf16",torch.cuda.is_bf16_supported(),"|",torch.cuda.get_device_name(0))'

step "3. Controlli del professore (nessun dato, nessun training)"
(cd "$REPO" && "$PY" scripts/check_starter.py) || fail "check_starter"
(cd "$REPO" && "$PY" scripts/verify_artifacts.py --checkpoints none) || fail "verify_artifacts"
(cd "$REPO" && "$PY" -m unittest discover -s tests -v) || fail "unittest"

step "4. Patch dei flag di forma (solo train.py) e controllo"
"$PY" "$HERE/patch_shape.py" "$REPO/train.py" || fail "patch"
git -C "$REPO" diff > "$OUT/shape_flags.diff"; git -C "$REPO" diff --stat
(cd "$REPO" && CUDA_VISIBLE_DEVICES="" "$PY" - <<'PY') || fail "controllo patch"
import sys, train
from model import MiniPLE, MiniPLEConfig
keys = ("n_layers", "d_model", "d_ff", "n_heads", "n_kv_heads", "ple_dim", "attention_pattern")
sys.argv = ["train.py", "--data-dir", "x"]; a = train.parse_args()
assert all(getattr(a, k) is None for k in keys), "senza flag deve restare tutto come l'originale"
assert MiniPLEConfig().n_layers == 18 and MiniPLEConfig().ple_dim == 64
sys.argv = ["train.py", "--data-dir", "x", "--n-layers", "25", "--ple-dim", "8",
            "--attention-pattern", "GGLLLGLLLGLLLGLLLGLLLGLLG"]; a = train.parse_args()
assert (a.n_layers, a.ple_dim) == (25, 8)
for name, kw, want in [("baseline", {}, 146_496_016),
                       ("rlike", dict(n_layers=25, ple_dim=8, attention_pattern="GGLLLGLLLGLLLGLLLGLLLGLLG"), 146_746_000),
                       ("wlike", dict(ple_dim=8, d_ff=4590), 146_504_224)]:
    c = MiniPLEConfig(**kw); c.validate(); n = MiniPLE(c).num_parameters()
    assert n == want, (name, n, want)
    assert 131_846_415 <= n <= 161_145_617, (name, "fuori fascia")
    print(f"  {name:9s} {n:,} parametri ({(n - 146_496_016) / 146_496_016:+.3%}) OK")
print("patch OK: senza flag il modello e' identico all'originale")
PY

step "5. Memoria e velocita' (token casuali, bf16 + flash + liger + compile, vocabolario completo)"
run() {  # config mb gc mode
  local tag="$1_mb$2_gc$3_$4"; [[ -f "$OUT/bench/$tag.json" ]] && { echo "gia' fatto: $tag"; return; }
  local extra=(); [[ "$3" == 1 ]] && extra=(--gc)
  echo "--- $tag"
  (cd "$REPO" && timeout 3600 "$PY" "$HERE/prova_bench.py" --repo "$REPO" --config "$1" --micro-batch "$2" \
     --compile-mode "$4" --out "$OUT/bench/$tag.json" "${extra[@]}") > "$OUT/bench/$tag.log" 2>&1 \
     || echo "misura fallita: $tag (vedi bench/$tag.log)"
  tail -n 1 "$OUT/bench/$tag.log"
}
for cfg in baseline rlike wlike; do for mb in 1 2 4; do run "$cfg" "$mb" 0 default; done; done
for cfg in rlike wlike; do for mb in 1 2 4; do run "$cfg" "$mb" 1 default; done; done
for cfg in baseline rlike wlike; do run "$cfg" 2 0 max-autotune-no-cudagraphs; done

step "6. Valutazione del checkpoint 3B ufficiale con evaluate_loss.py"
(cd "$REPO" && "$PY" scripts/download_checkpoints.py --checkpoint 3b && "$PY" scripts/verify_artifacts.py --checkpoints 3b) \
  || echo "download/verifica del checkpoint fallita: salto la valutazione"
if [[ -f "$REPO/baselines/3b/final_l3_mix.pt" ]]; then
  for bs in 20 4; do
    (cd "$REPO" && CUDA_VISIBLE_DEVICES=0 "$PY" scripts/evaluate_loss.py --checkpoint baselines/3b/final_l3_mix.pt \
       --data-dir baselines/validation --batch-size "$bs" --out "$OUT/eval_3b_bs$bs.json") && break \
       || echo "batch $bs non riuscito, provo piu' piccolo"
  done
fi

step "7. Riepilogo"
"$PY" "$HERE/prova_riepilogo.py" "$OUT" | tee "$OUT/riepilogo.txt"
echo; echo "Fatto. Manda la cartella $OUT (soprattutto riepilogo.txt, prova.log, bench/, environment.txt)."
