# Rende possibile un modello SENZA Per-Layer Embeddings (PLE) con --ple-dim 0.
# Modifica solo model.py. Con ple_dim > 0 il modello resta identico byte per byte (stessi moduli,
# stessi nomi dei parametri, stesso ordine di inizializzazione). Con ple_dim == 0:
#   - non vengono creati ple_embedding, ple_context_norm, ple_context_proj
#   - ogni blocco non ha il ramo PLEInjection (block.ple = None)
#   - il resto (attenzione, MLP, embedding legato, norme) e' invariato
# Il valore ple_dim=0 finisce nel model_config del checkpoint, quindi evaluate_loss.py, evaluate.py
# e generate.py ricostruiscono da soli il modello giusto (purche' usino questo model.py modificato).
# Ogni riga aggiunta finisce con "# no-ple".  Uso: python patch_nople.py <repo>/model.py
import sys
from pathlib import Path

path = Path(sys.argv[1]); src = path.read_text(); TAG = "  # no-ple"
if "# no-ple" in src:
    sys.exit(print("model.py gia' modificato (no-ple)"))


def sub(old, new):
    global src
    assert src.count(old) == 1, f"patch: testo non trovato una sola volta:\n{old}"
    src = src.replace(old, new)


# 1. validate(): ple_dim puo' essere 0 (nessun PLE), mai negativo
sub('''                     "ple_dim", "ce_chunk_size"):''',
    '''                     "ce_chunk_size"):''' + TAG)
sub('''        if self.n_heads * self.head_dim > self.d_model:''',
    '''        if self.ple_dim < 0:''' + TAG + '''
            raise ValueError("ple_dim must be >= 0 (0 disables PLE)")''' + TAG + '''
        if self.n_heads * self.head_dim > self.d_model:''')

# 2. Blocco: ramo PLE solo se ple_dim > 0
sub('''        self.ple = PLEInjection(cfg)\n''',
    '''        self.ple = PLEInjection(cfg) if cfg.ple_dim > 0 else None''' + TAG + "\n")
sub('''        x = x + self.ple(x, ple).to(x.dtype)\n''',
    '''        if self.ple is not None:''' + TAG + '''
            x = x + self.ple(x, ple).to(x.dtype)\n''')

# 3. Tabelle e proiezione PLE solo se ple_dim > 0
old = '''        self.ple_embedding = nn.Embedding(cfg.vocab_size, cfg.n_layers * cfg.ple_dim)
        self.ple_context_norm = nn.RMSNorm(cfg.d_model, eps=cfg.rms_eps)
        self.ple_context_proj = nn.Linear(
            cfg.d_model, cfg.n_layers * cfg.ple_dim, bias=False
        )
'''
sub(old, '''        if cfg.ple_dim > 0:''' + TAG + "\n" + "".join("    " + l + "\n" for l in old.splitlines()))

# 4. Decoder: niente vettori PLE, ai blocchi si passa None
sub('''        layer_ples = self._build_ple(input_ids, token_emb).unbind(dim=2)\n''',
    '''        if self.cfg.ple_dim > 0:''' + TAG + '''
            layer_ples = self._build_ple(input_ids, token_emb).unbind(dim=2)
        else:''' + TAG + '''
            layer_ples = (None,) * self.cfg.n_layers''' + TAG + "\n")

path.write_text(src)
print("model.py modificato (no-ple)")
