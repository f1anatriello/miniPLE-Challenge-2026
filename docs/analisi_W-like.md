# Run W-like (Track A): analisi dei risultati

Generata automaticamente da `analizza_run.py` il 2026-12-09 07:29. Fonti: `runs` (con coda.log); baseline `spindro/miniple-challenge` @ `9d61d15`, `baselines/3b/`. I commenti in corsivo sono regole automatiche: rileggili prima di usarli.

## Configurazione a confronto

| | Baseline 3B | R-like | W-like |
|---|---|---|---|
| Layer / pattern | 18 / `GGLLLGLLLGLLLGLLLG` | 25 / `GGLLLGLLLGLLLGLLLGLLLGLLG` | 18 / `GGLLLGLLLGLLLGLLLG` |
| PLE (canali) | 64 | 8 | 8 |
| d_model / d_ff | 640 / 3072 | 640 / 3072 | 640 / 4590 |
| Parametri totali | 146.496.016 | 146.746.000 (+0.17%) | 146.504.224 (+0.01%) |
| Matrici nascoste (Muon) | 87.7 M | 119.2 M (+36%) | 120.8 M (+38%) |
| Parametri AdamW (embedding, PLE, norme) | 58.8 M | 27.6 M | 25.7 M |
| Grad checkpointing | no | sì | sì |

FLOP per token stimati (6·N su matrici Muon + testa di output, attenzione esclusa): W-like = 1.30× baseline, R-like = 1.29× baseline. Iso-parametri e iso-token, **non iso-FLOP**.

## Loss

| Punto | Baseline | W-like | Δ |
|---|---:|---:|---:|
| CE validazione finale (valutatore congelato) | 3.0082 | **2.9798** | **-0.0284** |
| Perplexity | 20.25 | 19.68 | -0.57 |
| Criterio di successo (≤ 3.00324) | | superato | margine +0.023 |

Δ CE di validazione per fase (grafico 02):

- fine stabile L2 (step 9000, 1.47 B token): -0.019
- fine stabile mix (step 12750, 2.09 B token): -0.022
- fine cooldown (step 18310, 3.00 B token): -0.028

*Il vantaggio cresce lungo la run.*

Loss di training (stessi batch nei due run, quindi confronto diretto), Δ medio per fase: stabile L2 -0.016, stabile mix -0.022, cooldown -0.025, ultimi 500 step -0.028.

Prima validazione schedulata con CE ≤ 3.0082 (CE finale del baseline): step 17,250 = 2.83 B token (precedente: step 17,000, CE 3.0123). Diagnostica, non risultato di Track B: il punto cade dentro un cooldown pensato per 3 B token.

## Benchmark (zero-shot, suite completa, 0 richieste troncate)

| Task (metrica ufficiale) | Baseline | W-like | Δ (pp) | IC 95% | z |
|---|---:|---:|---:|---:|---:|
| HellaSwag (acc_norm) | 32.60 | 33.79 | +1.19 | ±1.30 | 1.8 |
| PIQA (acc) | 64.85 | 65.18 | +0.33 | ±3.08 | 0.2 |
| ARC-Easy (acc) | 54.63 | 53.45 | -1.18 | ±2.83 | -0.8 |
| ARC-Challenge (acc_norm) | 26.37 | 25.17 | -1.19 | ±3.54 | -0.7 |

L'IC usa gli errori standard di lm-eval trattati come indipendenti (conservativo). *Nessuna differenza è distinguibile dal rumore.*
Metriche non ufficiali, per trasparenza: hellaswag acc +0.44, piqa acc_norm +1.03, arc_easy acc_norm -1.01, arc_challenge acc +0.85.

## Tempi, throughput, costi

| | Baseline (macchina del docente) | W-like |
|---|---:|---:|
| Tempo trainer (start → complete) | 10.58 h | 16.87 h |
| Throughput mediano fase stabile | 83.4 k tok/s | 51.2 k tok/s |
| Throughput nel cooldown (softmax completa) | 75.3 k tok/s | 47.4 k tok/s |
| Picco memoria (train.log) | 19.25 GiB | 4.82 GiB |

Rallentamento in fase stabile: 1.63×. La baseline girava su un'altra macchina e senza gc: confronto indicativo.
Costo W-like: dal lancio della fase (2026-12-08T13:38:59+00:00) alla fine dei benchmark (2026-12-09T06:41:01+00:00) ≈ 17.0 h × 0.52 $/h ≈ **8.9 $**.

## Anomalie e controlli

- Spike di loss (oltre 0.15 nats sopra la mediana mobile, dopo lo step 500): 0.
- Grad norm massima dopo lo step 500: 0.84 (baseline 0.59).
- Segmenti di training (eventi start in metrics.jsonl): 1 (nessun riavvio).
- Messaggi "Runtime error during autotuning … out of resource" in train.log: 27 (innocui se solo in compilazione: Inductor scarta configurazioni Triton troppo grandi per la 3090).
- Pause > 120 s tra log consecutivi: step 10440 (147 s), step 12820 (146 s). *Quelle intorno agli step 10,4k e 12,8k sono i cambi di candidati della sampled softmax (ricompilazione), presenti anche nella baseline.*
- CE del trainer a fine run 2.97981 vs CE del valutatore congelato 2.97981: differenza 0.00000 (entro tolleranza 0.001).

## Confronto R-like vs W-like vs baseline

| | Baseline | R-like | W-like | W-like − R-like |
|---|---:|---:|---:|---:|
| CE validazione finale | 3.0082 | 2.9652 | 2.9798 | +0.0146 |
| Δ CE vs baseline | | -0.0430 | -0.0284 | |
| HellaSwag (acc_norm) | 32.60 | 34.30 | 33.79 | -0.51 (±1.31) |
| PIQA (acc) | 64.85 | 64.31 | 65.18 | +0.87 (±3.09) |
| ARC-Easy (acc) | 54.63 | 54.08 | 53.45 | -0.63 (±2.84) |
| ARC-Challenge (acc_norm) | 26.37 | 26.37 | 25.17 | -1.19 (±3.54) |
| FLOP/token vs baseline (stima) | 1.00× | 1.29× | 1.30× | |
| Throughput fase stabile | 83.4 k tok/s | 49.3 k tok/s | 51.2 k tok/s | |
| Tempo trainer | 10.58 h | 17.57 h | 16.87 h | |
| Picco memoria | 19.25 GiB | 4.56 GiB | 4.82 GiB | |
| Costo (lancio fase → fine benchmark) | | 9.3 $ | 8.9 $ | |

*Sulla CE R-like è migliore di 0.0146 nats.* Δ di validazione per fase: fine stabile L2 R-like -0.031 / W-like -0.019; fine stabile mix R-like -0.036 / W-like -0.022; fine cooldown R-like -0.043 / W-like -0.028.
Un solo seed per run: una differenza di ~0.01 nats tra le due varianti va letta accanto alla differenza tra i 2 seed del proxy da 41 M (circa 0.005 nats).

## Lettura (scritta a mano, non generata dallo script)

- **R-like e W-like sono iso-parametri e di fatto iso-FLOP tra loro** (1.29× e 1.30× il baseline, matrici Muon 119.2 M vs 120.8 M). Il confronto tra le due isola quindi la domanda "a parità di calcolo, meglio profondità o larghezza dell'MLP?".
- **Vince la profondità**: R-like ha CE più bassa di 0.0146 nats, e il distacco non si chiude: 0.012 a fine fase L2, 0.014 a fine fase mix, 0.015 a fine cooldown. Sulla loss di training (stessi batch) lo stesso: R-like −0.028/−0.036/−0.042 contro W-like −0.016/−0.022/−0.025.
- **Lettura del guadagno di R-like**: circa due terzi (−0.028 su −0.043) si ottengono anche spendendo gli stessi FLOP in più nell'MLP; la parte restante (≈ −0.015) è attribuibile alla profondità in sé. Entrambe le varianti tolgono le tabelle PLE (64 → 8), quindi il confronto con la baseline mescola "meno PLE" e "più calcolo".
- **Coerenza col proxy da 41 M**: anche lì R batteva W (−0.055/−0.050 contro −0.027/−0.026, 2 seed). Stesso ordine e distacco simile. Con un solo seed a 147 M, 0.0146 nats è circa 3 volte la differenza tra i due seed del proxy: indicativo, non una prova.
- **Benchmark**: per W-like nessun Δ è fuori dal rumore (HellaSwag +1.19 pp, z 1.8). Tra R e W nessuna differenza significativa: i benchmark non distinguono le due varianti, la CE sì.
- **Costi e velocità**: W-like è un po' più veloce (51.2 k contro 49.3 k tok/s in fase stabile, 16.9 h contro 17.6 h) e costa 8.9 $ contro 9.3 $. Picco 4.8 GiB con gc (senza gc la sonda dava 23.2 GiB riservati, troppo vicino al limite della 3090).
- **Anomalie**: nessuna. La grad norm massima 0.84 è un singolo valore allo step 8,710 (loss 3.03, nessuno spike); il secondo valore più alto è 0.67. In `coda.log` c'è una riga "R-like: benchmark" ripetuta alle 06:36 del 9/12: è una ristampa dei valori della fase 1 da parte dello script di coda, non una nuova valutazione.

## Grafici

- `01_ce_validazione`: curve di CE di validazione W-like vs baseline, fasi WSD e crossing.
- `02_delta_ce`: Δ CE W-like − baseline nel tempo.
- `03_benchmark_delta`: Δ dei benchmark con IC 95%.
- `04_delta_train_loss`: Δ della loss di training (appendice).
- `05_ce_confronto`, `06_delta_ce_confronto`, `07_benchmark_confronto`: gli stessi tre grafici con R-like, W-like e baseline insieme.

Ogni grafico c'è in `.png` e `.svg`. I numeri sono anche in `riepilogo.json`.
