# Run R-like (Track A): analisi dei risultati

Fonti: `R-like_risultati.tar.gz` (Drive, cartella "FDS PROJECT") e baseline del repo `spindro/miniple-challenge` @ `9d61d15`, `baselines/3b/` (metrics.jsonl, validation.json, evaluation.json). Script dei grafici: `charts.py` in questa cartella.

## Configurazione a confronto

| | Baseline 3B | R-like |
|---|---|---|
| Layer / pattern | 18 / `GGLLLGLLLGLLLGLLLG` | 25 / `GGLLLGLLLGLLLGLLLGLLLGLLG` |
| PLE | 64 canali | 8 canali |
| d_model / d_ff | 640 / 3072 | 640 / 3072 |
| Parametri totali | 146,496,016 | 146,746,000 (+0,17%, nella banda ±10%) |
| Matrici nascoste (Muon) | 87.7 M | 119.2 M (+36%) |
| Parametri AdamW (embedding, PLE, norme) | 58.8 M | 27.6 M |
| Grad checkpointing | no | sì |
| Token, batch, seed, schedule, dati | 2,999,910,400 · 163,840 · 1337 · WSD identica | identici |

In pratica R-like sposta ~31 M parametri dalle tabelle PLE (lookup, quasi gratis in FLOP) a 7 blocchi transformer in più. È iso-parametri e iso-token, **non iso-FLOP**: il costo di calcolo per token è circa +30% (stima 6·N sui parametri di matrice più la testa di output, attenzione esclusa).

## Loss

| Punto | Baseline | R-like | Δ |
|---|---:|---:|---:|
| CE validazione finale (valutatore congelato, bs 20) | 3.0082 | **2.9652** | **−0.0430** |
| Perplexity | 20.25 | 19.40 | −0.85 |
| Criterio di successo (≤ 3.00324) | | superato | margine 0.038 |

Δ CE di validazione per fase (grafico 02):

- fine fase stabile L2 (1.5 B token): −0.031 / −0.035
- fine fase stabile con mix (2.1 B): −0.036
- fine cooldown (3.0 B): −0.043

Il vantaggio cresce in modo monotono (salvo rumore) per tutta la run, senza segni di chiusura a fine budget. La loss di training (stessi batch nei due run, quindi confronto diretto) mostra lo stesso andamento: Δ medio −0.028 nella fase L2, −0.036 nella fase mix, −0.042 nel cooldown, −0.045 negli ultimi 500 step.

Prima validazione schedulata con CE ≤ 3.0082 (CE finale del baseline): step 16,750 = 2.74 B token (precedente: step 16,500, CE 3.0137). Va letto come diagnostica, non come risultato di Track B: il punto cade dentro un cooldown pensato per 3 B token, quindi non equivale a una run più corta. Il protocollo, per B/C, vieta di interpolare il crossing.

Coerenza con il proxy da 41 M su Kaggle: lì R batteva il controllo di 0.055/0.050 nats (2 seed); a 147 M il guadagno è 0.043. Stesso segno e ordine di grandezza.

## Benchmark (zero-shot, suite completa, 0 richieste troncate)

| Task (metrica ufficiale) | Baseline | R-like | Δ (pp) | IC 95% | z |
|---|---:|---:|---:|---:|---:|
| HellaSwag (acc_norm) | 32.60 | 34.30 | **+1.69** | ±1.30 | 2.5 |
| PIQA (acc) | 64.85 | 64.31 | −0.54 | ±3.09 | −0.3 |
| ARC-Easy (acc) | 54.63 | 54.08 | −0.55 | ±2.83 | −0.4 |
| ARC-Challenge (acc_norm) | 26.37 | 26.37 | 0.00 | ±3.57 | 0.0 |

L'IC usa gli errori standard riportati da lm-eval, trattati come indipendenti. È conservativo: un test appaiato sugli stessi item darebbe intervalli più stretti. Solo HellaSwag migliora in modo distinguibile dal rumore, coerente col fatto che è il task più vicino alla modellazione del linguaggio pura. Le altre tre differenze sono dentro il rumore. Per trasparenza, le metriche non ufficiali: HellaSwag acc +1.05, PIQA acc_norm +1.14, ARC-E acc_norm −0.42, ARC-C acc +1.79. Il protocollo vieta di scambiare acc e acc_norm per migliorare la tabella.

## Tempi, throughput, costi

| | Baseline (macchina del docente) | R-like (RunPod) |
|---|---:|---:|
| GPU | RTX 3090 (condivisa, PCIe x8) | RTX 3090 |
| Tempo trainer (start → complete) | 10.58 h | 17.57 h |
| Throughput mediano fase stabile | 83.3 k tok/s | 49.4 k tok/s |
| Throughput nel cooldown (softmax completa) | 75.3 k tok/s | 45.7 k tok/s |
| Picco memoria | 19.25 GiB | 4.54 GiB (con gc) |

Il rallentamento di circa 1.7× si spiega con circa +30% FLOP per token (7 layer in più) e circa +33% di ricalcolo del forward dovuto al gradient checkpointing (1.3 × 1.33 ≈ 1.73). Avvertenza: la baseline girava su un'altra macchina, quindi il confronto di velocità è solo indicativo; non abbiamo misurato la baseline sul pod RunPod. Il gc era necessario solo per prudenza: a 4.5 GiB di picco c'era margine, e senza gc la run avrebbe potuto essere più veloce di circa il 25% (da verificare con un benchmark breve, se serve per il report).

Costo: fase 1 dal lancio alla fine dei benchmark ≈ 17.9 h × ~0.52 $/h ≈ **9.3 $**. Preparazione dati, rivalutazione del baseline e sonda di memoria pesano solo pochi minuti.

## Anomalie e controlli

- Nessuno spike di loss (nessun punto oltre 0.15 nats sopra la mediana mobile), grad norm massima dopo il warmup 0.60 (baseline 0.59), nessun riavvio: un solo segmento continuo.
- I 46 messaggi "Runtime error during autotuning … out of resource" in `train.log` sono innocui: Inductor scarta configurazioni Triton che chiedono più shared memory dei 101 KB della 3090 e usa quelle valide. Compaiono solo durante la compilazione iniziale.
- Le pause di circa 220 s agli step 10,430 e 12,810 sono i cambi del numero di candidati della sampled softmax (ricompilazione). Ci sono anche nella baseline.
- CE del trainer a fine run (2.9652) = CE del valutatore congelato (2.96522): differenza 0, entro la tolleranza di 0.001.
- SHA dei dati OK in `coda.log`; baseline rivalutato sul pod a 3.0082439556717873, identico al valore di riferimento.

## Limiti da dichiarare nel report

1. Un solo seed (1337) a 147 M: il protocollo lo chiama "osservazione preliminare". Il proxy da 41 M a 2 seed aiuta, ma non sostituisce la replica.
2. Iso-parametri ma non iso-FLOP: parte del guadagno può venire semplicemente dal maggiore calcolo per token. La run W-like (fase 2) serve proprio a separare "più profondità" da "più calcolo nell'MLP".
3. La validazione usa 262 k token (128 sequenze): è un set di sviluppo, già usato per le decisioni.

## Grafici per le slide

- `01_ce_validazione.png`: curve di CE di validazione con le fasi WSD e il punto di crossing.
- `02_delta_ce.png`: Δ CE nel tempo; è il grafico più chiaro per dire "il vantaggio cresce".
- `03_benchmark_delta.png`: Δ dei benchmark con IC 95%.
- `04_delta_train_loss.png`: Δ della loss di training, per l'appendice.

Ogni grafico c'è anche in `.svg`.
