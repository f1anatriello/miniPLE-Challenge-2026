# Aggiunge a train.py i flag della forma del modello (--n-layers, --d-model, --d-ff, --n-heads,
# --n-kv-heads, --ple-dim, --attention-pattern). Non tocca model.py.
# Senza flag train.py costruisce esattamente il modello originale. Ogni riga aggiunta finisce con "# shape-flags".
# Uso: python patch_shape.py <repo>/train.py
import sys
from pathlib import Path

path = Path(sys.argv[1]); src = path.read_text(); TAG = "  # shape-flags"
if "shape-flags" in src:
    sys.exit(print("train.py gia' modificato (shape-flags)"))
if "cooldown-study" in src:
    sys.exit("train.py contiene gia' le patch di Kaggle: parti da un train.py originale (git checkout -- train.py)")


def sub(old, new):
    global src
    assert src.count(old) == 1, f"patch: testo non trovato una sola volta:\n{old}"
    src = src.replace(old, new)


flags = [(n, t) for n, t in [("n-layers", "int"), ("d-model", "int"), ("d-ff", "int"), ("n-heads", "int"),
                             ("n-kv-heads", "int"), ("ple-dim", "int"), ("attention-pattern", "str")]]
sub('    p.add_argument("--ce-chunk-size", type=int, default=2048)\n',
    '    p.add_argument("--ce-chunk-size", type=int, default=2048)\n'
    + "".join(f'    p.add_argument("--{n}", type={t}, default=None){TAG}\n' for n, t in flags))
sub("        cfg = MiniPLEConfig(vocab_size=vocab_size, max_seq_len=args.seq_len)\n",
    "        shape = {k: getattr(args, k) for k in ('n_layers', 'd_model', 'd_ff', 'n_heads', 'n_kv_heads',"
    " 'ple_dim', 'attention_pattern') if getattr(args, k) is not None}" + TAG + "\n"
    "        cfg = MiniPLEConfig(vocab_size=vocab_size, max_seq_len=args.seq_len, **shape)" + TAG + "\n")
path.write_text(src)
print("train.py modificato (shape-flags)")
