# Architettura di R-like (MiniPLE v2, 25 layer, ple_dim 8)

Fonte: `spindro/miniple-challenge` al commit `9d61d15`, file `model.py` (classi `MiniPLE`, `MiniPLEBlock`, `GQAAttention`, `ReLU2MLP`, `PLEInjection`, `RotaryEmbedding`) e `attention_sinks.py`; flag di forma aggiunti a `train.py` da `patch_shape.py`.
Configurazione: `--n-layers 25 --ple-dim 8 --d-ff 3072 --attention-pattern GGLLLGLLLGLLLGLLLGLLLGLLG --grad-checkpointing`. Tutto il resto è il default di `MiniPLEConfig`.
Conteggi calcolati dalle formule del codice; il totale della baseline torna esattamente con quello dichiarato nel repo (146.496.016).

## 1. Iperparametri

| Voce | R-like | Baseline | W-like |
|---|---|---|---|
| Layer | **25** (8 G + 17 L) | 18 (6 G + 12 L) | 18 (6 G + 12 L) |
| d_model | 640 | 640 | 640 |
| d_ff (MLP) | 3072 | 3072 | **4590** |
| ple_dim | **8** | 64 | **8** |
| Vocabolario | 32.768 | = | = |
| Contesto (max_seq_len) | 2048 | = | = |
| Teste Q / KV (GQA) | 8 / 2 (4 Q per ogni KV) | = | = |
| head_dim | 64 (larghezza attenzione 512) | = | = |
| Finestra locale | 256 token | = | = |
| Parametri totali | **146.746.000** | 146.496.016 | 146.504.224 |

Pattern R-like: `G G L L L G L L L G L L L G L L L G L L L G L L G` → layer globali 1, 2, 6, 10, 14, 18, 22, 25 (numerati da 1). È il pattern della baseline (un globale ogni 4) esteso a 25 layer, chiuso con un globale.

## 2. Schema a blocchi

```
input_ids [B, T]            (T ≤ 2048)
   │
   ├──► token_embedding (32768 × 640) ──► e [B,T,640]
   │                                        │
   │          x₀ = e · √640  ◄──────────────┤          (flusso residuo)
   │                                        │
   │   PLE (una volta sola, prima dei blocchi):
   │     statico   = ple_embedding[id]            (32768 × 25·8)    → [B,T,25,8]
   │     contesto  = Linear(RMSNorm(e))          (640 → 25·8)       → [B,T,25,8]
   │     ple = (statico + contesto) / √2   → diviso in 25 vettori ple_ℓ [B,T,8]
   │
   ▼
┌──────────────────── Blocco ℓ  (× 25) ────────────────────┐
│ ① Attenzione (pre-norm)                                   │
│    h = RMSNorm(x)                                         │
│    q,k,v = Linear_qkv(h)   640 → 512 + 128 + 128          │
│    q = RMSNorm_q(q), k = RMSNorm_k(k)     (QK-norm, 64)   │
│    se L: RoPE su q,k, finestra causale 256                │
│    se G: NoPE (nessuna posizione), causale su tutto T     │
│    softmax(qkᵀ/√64) con attention sink appreso per testa  │
│    o = Linear_out(attn)    512 → 640                      │
│    x = x + o                                              │
│                                                           │
│ ② MLP (pre-norm)                                          │
│    h = RMSNorm(x)                                         │
│    x = x + fc2( ReLU(fc1(h))² )   640 → 3072 → 640        │
│                                                           │
│ ③ Iniezione PLE                                           │
│    g = GELU_tanh( Linear_gate(x) )      640 → 8           │
│    u = Linear_out( g ⊙ RMSNorm(ple_ℓ) ) 8 → 640           │
│    x = x + RMSNorm(u)                   (norm in uscita)  │
└───────────────────────────────────────────────────────────┘
   │
   ▼
final RMSNorm(x) [B,T,640]
   │
   ▼
logit = x · token_embeddingᵀ  (testa LEGATA, niente bias, niente softcap) → [B,T,32768]
   │
   ▼
cross-entropy (Liger fused linear-CE; in training softmax campionata "pr360" fino all'inizio del cooldown, poi vocabolario intero; la validazione usa sempre il vocabolario intero)
```

## 3. Dettagli per componente

**Normalizzazioni.** Tutte `nn.RMSNorm` con guadagno appreso, eps 1e-6, nessun LayerNorm e nessun bias in tutto il modello. Per blocco ce ne sono 6:
- pre-norm prima dell'attenzione e prima dell'MLP (stile "pre-LN");
- QK-norm: RMSNorm su ogni testa (dimensione 64) per q e per k, in ogni layer, applicata prima di RoPE;
- nel ramo PLE: RMSNorm sul vettore ple (dim 8) e una RMSNorm sull'uscita del ramo (dim 640) prima della somma residua (post-norm del ramo, non del flusso);
- fuori dai blocchi: RMSNorm sull'embedding prima della proiezione contestuale PLE, e la `final_norm` prima della testa.

**Attivazioni.** MLP: **ReLU²** (`relu(x).square()`), senza gate (non è SwiGLU). Gate PLE: **GELU (approssimazione tanh)**.

**Attenzione.**
- GQA: 8 teste query, 2 teste K/V condivise da 4 query ciascuna. QKV in un'unica matrice fusa.
- Locale (L): RoPE (base 10.000) e finestra scorrevole causale di 256 token.
- Globale (G): NoPE (`global_nope=True`), causale su tutto il contesto.
- Scala 1/√64. Attention sink: un logit appreso per testa che entra solo nel denominatore della softmax (valore zero), così una testa può "non guardare nulla".
- Backend FlashAttention-2 (fallback SDPA). Dropout 0.

**Embedding e PLE.** L'embedding dei token viene moltiplicato per √640 ≈ 25,3 prima di entrare nel flusso residuo. Le PLE (Per-Layer Embeddings, ispirate a Gemma) danno a ogni token un vettore diverso per ogni layer: una parte statica (tabella indicizzata dal token) e una contestuale (proiezione lineare dell'embedding normalizzato), sommate e divise per √2. Il blocco ℓ riceve solo il suo pezzo `ple_ℓ` di 8 numeri, lo modula con un gate calcolato dallo stato corrente x e lo riproietta a 640.

**Testa di uscita.** Pesi legati all'embedding di input (`F.linear(hidden, token_embedding.weight)`): nessuna matrice di output separata. Non c'è logit softcap.

**Inizializzazione.** Normale con std 0,02 per tutte le Linear e gli Embedding; `out_proj` dell'attenzione e `fc2` dell'MLP inizializzati a zero, così all'inizio ogni blocco è l'identità.

**Training (invariato rispetto alla baseline).** BF16, Muon sulle matrici 2D nascoste e AdamW su embedding, norme e sink, schedule WSD su 3B token. R-like usa in più il gradient checkpointing (solo memoria, non cambia il modello).

## 4. Parametri per componente

| Componente | R-like | Baseline | W-like |
|---|---:|---:|---:|
| Token embedding (= testa, legata) | 20.971.520 | 20.971.520 | 20.971.520 |
| Tabella PLE statica | 6.553.600 | 37.748.736 | 4.718.592 |
| Proiezione PLE contestuale | 128.000 | 737.280 | 92.160 |
| Attenzione QKV | 12.288.000 | 8.847.360 | 8.847.360 |
| Attenzione out_proj | 8.192.000 | 5.898.240 | 5.898.240 |
| MLP (fc1 + fc2) | 98.304.000 | 70.778.880 | 105.753.600 |
| Iniezione PLE (gate + out_proj) | 256.000 | 1.474.560 | 184.320 |
| Tutte le RMSNorm | 52.680 | 39.296 | 38.288 |
| Attention sink | 200 | 144 | 144 |
| **Totale** | **146.746.000** | **146.496.016** | **146.504.224** |
| Parametri per blocco | 4.763.664 | 4.835.400 | 6.706.704 |
| Matrici nascoste (Muon, ≈ costo per token) | 119,2 M | 87,7 M | 120,8 M |

Per blocco R-like: attenzione 819.968 (QKV 491.520, out 327.680, norme 768, sink 8), MLP 3.932.800 (matrici 3.932.160, norma 640), PLE 10.896 (matrici 10.240, norme 656).

## 5. Confronto in una riga

- **Baseline → R-like**: si tolgono ~31,8 M parametri dalle tabelle PLE (ple_dim 64 → 8) e si spendono in 7 layer in più (18 → 25). Stessi parametri, ma +36% di matrici "attive" per token (≈ +30% FLOP).
- **Baseline → W-like**: stesso taglio delle PLE, ma i parametri vanno nell'MLP più largo (d_ff 3072 → 4590) con la stessa profondità.
- R-like e W-like sono quindi quasi pari in parametri e in calcolo (≈ 1,29× e 1,30× la baseline): la differenza è solo **profondità contro larghezza**. Risultato: CE 2,9652 (R) contro 2,9798 (W), baseline 3,0082.
