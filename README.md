# miniPLE Challenge, Track A: depth vs width under a fixed parameter budget

Project for the course *Foundations of Data Science* (Sapienza University of Rome, A.Y. 2026/27).
Team Fantastic Four: Annika Unmußig, Francesco Anatriello, Valentina Foschi, Ivan Dalla Ragione.

This repository contains the code, scripts and results of our submission to the
[miniPLE Challenge](https://github.com/spindro/miniple-challenge), Track A (lowest validation loss for the same
token budget). It does **not** contain a copy of the challenge code: every script starts from the official
repository at commit `9d61d15` and applies small, documented patches on top of it.

## Question

The official 3B baseline spends about 38.5M of its 146.5M parameters on Per-Layer Embedding (PLE) tables
(`ple_dim 64`). We asked whether those parameters are better spent on more Transformer computation, and if so
whether it is better to add **depth** (more layers) or **width** (a wider MLP), keeping the parameter count,
data, token budget (2,999,910,400 tokens), optimizer and schedule identical to the baseline.

| Model | Layers | d_ff | ple_dim | Parameters | Hidden (Muon) params |
|---|---:|---:|---:|---:|---:|
| Baseline (official) | 18 | 3072 | 64 | 146,496,016 | 87.7M |
| **R-like** (depth) | 25 | 3072 | 8 | 146,746,000 | 119.2M |
| **W-like** (width) | 18 | 4590 | 8 | 146,504,224 | 120.8M |

R-like and W-like have almost the same parameter count and almost the same compute per token
(about 1.29x and 1.30x the baseline), so the comparison between them isolates depth against width.

## Results (single seed 1337, RTX 3090)

| Model | Validation CE | ΔCE vs baseline | HellaSwag | PIQA | ARC-Easy | ARC-Challenge | Train time | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 3.0082 | 0 | 0.3260 | 0.6485 | 0.5463 | 0.2637 | 10.6 h* | |
| **R-like** | **2.9652** | **−0.0430** | 0.3430 | 0.6431 | 0.5408 | 0.2637 | 17.5 h | ~9.3 $ |
| W-like | 2.9798 | −0.0284 | 0.3379 | 0.6518 | 0.5345 | 0.2517 | 16.9 h | ~8.9 $ |

\* Baseline numbers are the official ones published in `baselines/3b` of the challenge repository
(re-evaluated on our 3090, same CE 3.0082). Benchmarks use the official metrics (acc_norm for HellaSwag and
ARC-Challenge, acc for PIQA and ARC-Easy).

- Both variants beat the baseline. R-like meets the success criterion we fixed before the run (CE ≤ 3.00324).
- The gap to the baseline grows during training and is largest at the end of the cooldown.
- At comparable compute, depth gives about 1.5 times the gain of width (R-like better than W-like by 0.0146 nats).
- On the benchmarks only the HellaSwag gain of R-like (+1.7 points) is larger than the sampling noise.
- Limitations. One seed per model. The variants use about 30% more FLOPs per token than the baseline, so the
  comparison with the baseline is iso-parameter and iso-token but not iso-compute. Both runs used gradient
  checkpointing, which was necessary to fit in 24 GB.

### Additional runs (in progress)

Following the feedback received at the presentation, we are running two models **without PLE**
(`ple_dim 0`): one with 18 layers (baseline depth, 106.5M parameters) and one with 25 layers (R-like depth,
139.8M parameters). Results will be added to `results/` when available.

## Repository structure

The folders follow the stages of the work.

```
kaggle_challenge/  first part of the exam: the Kaggle challenge (Pokémon battle prediction), notebooks and report
setup/             everything needed before training
  patch_shape.py     adds model-shape flags to train.py (layers, d_ff, ple_dim, attention pattern)
  patch_nople.py     makes --ple-dim 0 remove the PLE branch entirely (model.py unchanged for ple_dim > 0)
  prova_bench.py     short synthetic benchmark of memory and throughput
  prova_integrita.sh, prepara_dati.sh, prova_gc_extra.sh, prova_riepilogo.py
                     integrity test on a local RTX 4060 before renting the 3090 (environment, patches,
                     memory and speed of the three configurations, evaluation of the official checkpoint)
  bench_4060/        measurements from the integrity test
training/          scripts used on the rented RTX 3090 (RunPod)
  coda_R_W.sh        queue for the two main runs: R-like, then W-like, with memory probe and benchmarks
  coda_noPLE.sh, coda_noPLE25.sh, coda_R_seed.sh   queues for the no-PLE runs and the extra-seed rerun
  noPLE_18L_runpod.ipynb, noPLE_25L_runpod.ipynb   self-contained notebooks for the no-PLE runs
  train_shape.sh     official scripts/train.sh with the shape arguments appended
  stato.sh           progress check during a run
results/
  R-like/, W-like/   final evaluation, validation curve, per-step metrics, benchmark and training logs
  environment/       pip freeze, GPU info, data SHA256, code diffs, queue log of the 3090 runs
  analizza_run.py    compares a run with the official baseline and produces the charts
  slide_charts.py    charts used in the slides
  charts/            figures, riepilogo.json with all numbers
docs/              slides (miniPLE.pdf), report, architecture description and detailed analyses (in Italian)
```

Checkpoints (about 1.3 GB each) are not included. Their SHA256 is in `results/*/final_l3_mix.sha256`.

## How to reproduce

1. Clone the official repository at commit `9d61d15` and install it with `scripts/install.sh`.
2. Prepare the official data (`scripts/download_data.py` or `prepare_data.py`) and check it against
   `baselines/3b/data.sha256`.
3. Create a folder `runpod/` in the repository root containing `training/coda_R_W.sh`,
   `setup/patch_shape.py` and `setup/prova_bench.py` (the queue looks for them in its own folder), then run
   `bash runpod/coda_R_W.sh fase1` (R-like) and `bash runpod/coda_R_W.sh fase2` (W-like).
   Each run takes about 17-18 hours on an RTX 3090.
4. Analyse a finished run with
   `python results/analizza_run.py --runs runs --run W-like --confronta R-like`.

Script comments and log messages are in Italian.

## Kaggle challenge

The material of the first part of the exam (FDS Pokémon Battles Prediction 2026) is in
[`kaggle_challenge/`](kaggle_challenge/).

## Report and slides

- Report: [link]
- Slides: [view](docs/miniPLE.pdf) or [download the PDF](../../raw/main/docs/miniPLE.pdf) (presentation of 18/12/2026)

## Acknowledgements

The miniPLE Challenge code, data pipeline, baseline and evaluation are by the course staff
([spindro/miniple-challenge](https://github.com/spindro/miniple-challenge)).
