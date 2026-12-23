#!/usr/bin/env python3
"""
Analisi di una run MiniPLE (Track A) contro il baseline 3B, con confronto opzionale
con un'altra run. Produce gli stessi grafici e la stessa relazione fatti per R-like.

Uso tipico (Windows, PowerShell, dalla cartella dove hai scaricato i risultati):
    py analizza_run.py --runs risultati.tar.gz --run W-like --confronta R-like

--runs accetta: il file risultati.tar.gz, oppure una cartella che contiene
(anche in sottocartelle) le cartelle R-like/ e W-like/ con metrics.jsonl,
train.log, validation.json, evaluation.json. Se accanto c'e' coda.log lo usa per tempi e costi.

Il baseline viene scaricato da GitHub (spindro/miniple-challenge @ 9d61d15,
baselines/3b) la prima volta, oppure lo passi con --baseline CARTELLA.

Dipendenze: python 3.9+, numpy, matplotlib  (py -m pip install numpy matplotlib)
"""
import argparse, json, math, os, re, statistics, sys, tarfile, tempfile, urllib.request
from datetime import datetime

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import logging
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

COMMIT = "9d61d150b88e394cb5d67ce49965136ca7e7f387"
BASE_URL = f"https://raw.githubusercontent.com/spindro/miniple-challenge/{COMMIT}/baselines/3b/"
BASE_FILES = ["metrics.jsonl", "evaluation.json", "validation.json", "train.log", "timing.json"]
CRIT_DEFAULT = 3.00324
TASKS = [("hellaswag", "acc_norm", "HellaSwag (acc_norm)"), ("piqa", "acc", "PIQA (acc)"),
         ("arc_easy", "acc", "ARC-Easy (acc)"), ("arc_challenge", "acc_norm", "ARC-Challenge (acc_norm)")]
ALT = {"acc": "acc_norm", "acc_norm": "acc"}

GRAY, TXT, TXT2 = "#8c8c8c", "#191919", "#666666"
COLORS = {"R-like": "#257de0", "W-like": "#e8702a", "D-like": "#2a9d5c"}

plt.rcParams.update({
    "font.family": ["Inter", "Segoe UI", "Arial", "DejaVu Sans"], "font.size": 13,
    "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#ececec",
    "grid.linewidth": 0.8, "axes.axisbelow": True, "text.color": TXT, "svg.fonttype": "none"})


# ----------------------------------------------------------------------------- input
def estrai_se_archivio(p):
    if os.path.isfile(p) and (p.endswith(".tar.gz") or p.endswith(".tgz") or p.endswith(".tar")):
        d = tempfile.mkdtemp(prefix="miniple_")
        with tarfile.open(p) as t:
            try:
                t.extractall(d, filter="data")
            except TypeError:  # python < 3.12
                t.extractall(d)
        return d
    return p


def trova_run(radice, nome):
    """Cartella che si chiama `nome` e contiene metrics.jsonl o train.log."""
    for cur, dirs, files in os.walk(radice):
        if os.path.basename(cur) == nome and ("metrics.jsonl" in files or "train.log" in files):
            return cur
    return None


def trova_file(radice, nome):
    for cur, dirs, files in os.walk(radice):
        if nome in files:
            return os.path.join(cur, nome)
    return None


def scarica_baseline(dest):
    os.makedirs(dest, exist_ok=True)
    for f in BASE_FILES:
        p = os.path.join(dest, f)
        if os.path.exists(p) and os.path.getsize(p) > 0:
            continue
        print(f"  scarico baseline/{f} ...")
        try:
            urllib.request.urlretrieve(BASE_URL + f, p)
        except Exception as e:
            if f in ("metrics.jsonl", "evaluation.json"):
                sys.exit(f"Impossibile scaricare {f} del baseline ({e}). Passa --baseline CARTELLA.")
            print(f"  (non scaricato {f}: {e})")
    return dest


def leggi_json(p):
    return json.load(open(p, encoding="utf-8")) if p and os.path.exists(p) else None


def carica_run(cartella, nome):
    r = {"nome": nome, "dir": cartella, "train": {}, "val": {}, "start": None, "complete": None, "n_start": 0}
    mj = os.path.join(cartella, "metrics.jsonl")
    tl = os.path.join(cartella, "train.log")
    if os.path.exists(mj):
        for l in open(mj, encoding="utf-8"):
            l = l.strip()
            if not l:
                continue
            d = json.loads(l)
            e = d.get("event")
            if e == "train":
                r["train"][d["step"]] = d
            elif e == "validation":
                r["val"][d["step"]] = d
            elif e == "start":
                r["n_start"] += 1
                r["start"] = r["start"] or d
            elif e == "complete":
                r["complete"] = d
    elif os.path.exists(tl):
        print(f"  ATTENZIONE: {nome} senza metrics.jsonl, ricostruisco da train.log (niente tempi).")
        last = None
        rx = re.compile(r"step\s+(\d+)/(\d+)\s*\|\s*(\S+)\s*\|\s*tokens\s+([\d.]+)M\s*\|\s*loss\s+([\d.]+).*?grad\s+([\d.]+).*?([\d,]+) tok/s")
        for l in open(tl, encoding="utf-8", errors="replace"):
            m = rx.search(l)
            if m:
                s = int(m.group(1)); last = s
                r["train"][s] = {"step": s, "tokens": float(m.group(4)) * 1e6, "stage": m.group(3),
                                 "loss": float(m.group(5)), "grad_norm": float(m.group(6)),
                                 "tokens_per_second": float(m.group(7).replace(",", ""))}
                continue
            m = re.search(r"validation L2 loss:\s*([\d.]+)", l)
            if m and last is not None:
                r["val"][last] = {"step": last, "tokens": r["train"][last]["tokens"], "loss": float(m.group(1))}
    else:
        sys.exit(f"In {cartella} non trovo metrics.jsonl ne' train.log")
    r["valjson"] = leggi_json(os.path.join(cartella, "validation.json"))
    r["eval"] = leggi_json(os.path.join(cartella, "evaluation.json"))
    r["log"] = open(tl, encoding="utf-8", errors="replace").read() if os.path.exists(tl) else ""
    # info dal train.log
    def num(pat):
        m = re.search(pat, r["log"])
        return int(m.group(1).replace(",", "")) if m else None
    r["params"] = num(r"trainable parameters:\s*([\d,]+)")
    r["muon"] = num(r"optimizer muon:\s*([\d,]+)")
    r["adamw"] = num(r"optimizer adamw:\s*([\d,]+)")
    peaks = [float(x) for x in re.findall(r"peak ([\d.]+) GiB", r["log"])]
    r["peak"] = max(peaks) if peaks else None
    r["autotune_err"] = len(re.findall(r"Runtime error during autotuning", r["log"]))
    mc = (r["start"] or {}).get("model_config", {})
    sch = (r["start"] or {}).get("schedule", {})
    r["mc"], r["sch"] = mc, sch
    r["ce_finale"] = (r["valjson"] or {}).get("loss") or (r["val"][max(r["val"])]["loss"] if r["val"] else None)
    return r


# ----------------------------------------------------------------------------- analisi
def bench(r, task, metr):
    if not r.get("eval"):
        return None, None
    d = r["eval"]["results"].get(task, {})
    v, se = d.get(metr + ",none"), d.get(metr + "_stderr,none")
    return (v, se) if v is not None else (None, None)


def val_al_step(r, step):
    """validazione schedulata con step <= step piu' vicina."""
    ks = [s for s in r["val"] if s <= step]
    return r["val"][max(ks)] if ks else None


def analizza(run, base, crit):
    A = {}
    sch = run["sch"] or base["sch"]
    mix, st1, tot = sch.get("mix_start_steps", 9155), sch.get("stage1_steps", 12817), sch.get("total_steps", 18310)
    A["confini"] = (mix, st1, tot)
    tgt = base["ce_finale"]
    A["ce"], A["ce_base"], A["dce"] = run["ce_finale"], tgt, run["ce_finale"] - tgt
    A["crit"], A["crit_ok"] = crit, run["ce_finale"] <= crit
    # delta per fase sulle validazioni
    fasi = []
    for nome, s in [("fine stabile L2", mix), ("fine stabile mix", st1), ("fine cooldown", tot)]:
        a, b = val_al_step(run, s), val_al_step(base, s)
        if a and b and a["step"] in base["val"]:
            b = base["val"][a["step"]]
            fasi.append((nome, a["step"], a["tokens"] / 1e9, a["loss"] - b["loss"]))
    A["fasi_val"] = fasi
    # crossing
    A["crossing"] = None
    for s in sorted(run["val"]):
        if run["val"][s]["loss"] <= tgt:
            prev = max([x for x in run["val"] if x < s], default=None)
            A["crossing"] = (s, run["val"][s]["tokens"] / 1e9, run["val"][s]["loss"],
                             prev, run["val"][prev]["loss"] if prev is not None else None)
            break
    # delta train loss per fase (stessi batch)
    comuni = sorted(s for s in run["train"] if s in base["train"] and run["train"][s]["tokens"] >= 1e8)
    dl = {s: run["train"][s]["loss"] - base["train"][s]["loss"] for s in comuni}
    def media(f):
        v = [dl[s] for s in comuni if f(s)]
        return statistics.mean(v) if v else float("nan")
    A["fasi_train"] = [("stabile L2", media(lambda s: s <= mix)), ("stabile mix", media(lambda s: mix < s <= st1)),
                       ("cooldown", media(lambda s: s > st1)), ("ultimi 500 step", media(lambda s: s > tot - 500))]
    # benchmark
    rows = []
    for t, m, lab in TASKS:
        v, se = bench(run, t, m); vb, seb = bench(base, t, m)
        if v is None or vb is None:
            continue
        d = (v - vb) * 100; ic = 1.96 * math.hypot(se, seb) * 100
        z = d / (ic / 1.96) if ic else float("nan")
        va, _ = bench(run, t, ALT[m]); vba, _ = bench(base, t, ALT[m])
        alt = (va - vba) * 100 if va is not None and vba is not None else None
        rows.append(dict(task=t, metr=m, lab=lab, base=vb * 100, run=v * 100, d=d, ic=ic, z=z, alt=alt, alt_metr=ALT[m]))
    A["bench"] = rows
    A["troncate"] = (run["eval"] or {}).get("truncated_requests")
    # tempi e throughput
    def thr(r, f):
        v = [d["tokens_per_second"] for s, d in r["train"].items() if s > 200 and f(s, d) and d.get("tokens_per_second")]
        return statistics.median(v) if v else None
    for k, r in (("run", run), ("base", base)):
        A[f"thr_stab_{k}"] = thr(r, lambda s, d: s <= st1)
        A[f"thr_cool_{k}"] = thr(r, lambda s, d: s > st1)
        if r["start"] and r["complete"]:
            A[f"ore_{k}"] = (r["complete"]["time_unix"] - r["start"]["time_unix"]) / 3600
        else:
            A[f"ore_{k}"] = None
    # anomalie
    st = sorted(run["train"])
    loss = np.array([run["train"][s]["loss"] for s in st])
    spikes = []
    for i, s in enumerate(st):
        if s < 500:
            continue
        w = loss[max(0, i - 25): i + 26]
        if loss[i] > np.median(w) + 0.15:
            spikes.append((s, loss[i]))
    A["spikes"] = spikes
    gn = [run["train"][s].get("grad_norm") for s in st if s > 500 and run["train"][s].get("grad_norm") is not None]
    gnb = [base["train"][s].get("grad_norm") for s in base["train"] if s > 500 and base["train"][s].get("grad_norm") is not None]
    A["gn_max"], A["gn_max_base"] = (max(gn) if gn else None), (max(gnb) if gnb else None)
    pause = []
    for a, b in zip(st, st[1:]):
        ta, tb = run["train"][a].get("time_unix"), run["train"][b].get("time_unix")
        if ta and tb and tb - ta > 120 and a > 0:
            pause.append((b, tb - ta))
    A["pause"] = pause
    fin_tr = run["val"][max(run["val"])]["loss"] if run["val"] else None
    A["ce_trainer"] = fin_tr
    # FLOP (stima 6N su matrici Muon + testa di output; attenzione esclusa)
    def flop(r):
        V = (r["mc"] or {}).get("vocab_size", 32768); dm = (r["mc"] or {}).get("d_model", 640)
        return 6 * (r["muon"] + V * dm) if r["muon"] else None
    A["flop_ratio"] = flop(run) / flop(base) if flop(run) and flop(base) else None
    return A


def costi_da_coda(coda_txt, nome, prezzo):
    """Tempo dal lancio della fase di `nome` alla fine dei suoi benchmark, da coda.log."""
    if not coda_txt:
        return None
    righe = coda_txt.splitlines()
    t = lambda l: datetime.fromisoformat(l.split()[0])
    i_avvio = next((i for i, l in enumerate(righe) if f"{nome}: avvio" in l), None)
    i_bench = next((i for i, l in enumerate(righe) if f"{nome}: benchmark" in l), None)
    if i_avvio is None or i_bench is None:
        return None
    i_fase = max([i for i in range(i_avvio) if "=== avvio fase" in righe[i]], default=i_avvio)
    ore = (t(righe[i_bench]) - t(righe[i_fase])).total_seconds() / 3600
    gc = None
    m = re.search(rf"{re.escape(nome)}: avvio.*?(--grad-checkpointing)?\s*$", righe[i_avvio])
    gc = "--grad-checkpointing" in righe[i_avvio]
    return dict(ore=ore, costo=ore * prezzo, gc=gc, inizio=righe[i_fase].split()[0], fine=righe[i_bench].split()[0])


# ----------------------------------------------------------------------------- grafici
def fasi_sfondo(ax, base, label=True):
    sch = base["sch"]
    tps = sch.get("tokens_per_step", 163840)
    mix, st1, tot = sch.get("mix_start_steps", 9155) * tps / 1e9, sch.get("stage1_steps", 12817) * tps / 1e9, sch.get("total_steps", 18310) * tps / 1e9
    for i, (a, b, l) in enumerate([(0, mix, "Stabile · solo L2"), (mix, st1, "Stabile · mix"), (st1, tot, "Cooldown (LR → 0) · mix")]):
        if i % 2 == 1:
            ax.axvspan(a, b, color="#f4f4f4", zorder=0, lw=0)
        if label:
            ax.text((a + b) / 2, 1.0, l, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=10.5, color=TXT2)


def salva(fig, out, nome):
    fig.savefig(os.path.join(out, nome + ".png"), dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(out, nome + ".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def etichetta(r):
    mc = r["mc"] or {}
    s = f"{r['nome']} ({mc.get('n_layers', '?')} layer, PLE {mc.get('ple_dim', '?')}"
    if mc.get("d_ff") and mc.get("d_ff") != 3072:
        s += f", d_ff {mc['d_ff']}"
    return s + ")"


def serie_val(r, steps):
    return np.array([r["val"][s]["tokens"] for s in steps]) / 1e9, np.array([r["val"][s]["loss"] for s in steps])


def g_ce(runs, base, A, out, nome):
    fig, ax = plt.subplots(figsize=(11, 5.6)); fasi_sfondo(ax, base)
    tgt = base["ce_finale"]
    vs = sorted(s for s in base["val"] if all(s in r["val"] for r in runs))
    tok, vb = serie_val(base, vs); m = tok >= 0.2
    ax.plot(tok[m], vb[m], color=GRAY, lw=2, label="Baseline del professore (18 layer, PLE 64)")
    finali = [(vb[-1], GRAY, f"{tgt:.4f}")]
    for r in runs:
        _, v = serie_val(r, vs); c = COLORS.get(r["nome"], "#7a4fd1")
        ax.plot(tok[m], v[m], color=c, lw=2, label=etichetta(r))
        ax.plot([tok[-1]], [v[-1]], "o", ms=8, color=c, mec="white", mew=2)
        finali.append((r["ce_finale"], c, f"{r['ce_finale']:.4f}"))
    ax.plot([tok[-1]], [vb[-1]], "o", ms=8, color=GRAY, mec="white", mew=2)
    # etichette finali senza sovrapposizioni
    finali.sort(key=lambda x: x[0]); ys = []
    for y, c, t in finali:
        yy = y if not ys or y - ys[-1] > 0.022 else ys[-1] + 0.022
        ys.append(yy)
        ax.annotate(t, (tok[-1], y), xytext=(tok[-1] + 0.06, yy), textcoords="data", va="center", fontsize=11.5, color=c,
                    fontweight="semibold")
    ax.hlines(tgt, 0.15, tok[-1], color=TXT, lw=1, ls=(0, (4, 3)))
    ax.text(0.22, tgt - 0.008, f"CE finale baseline {tgt:.4f}", va="top", fontsize=10.5, color=TXT2)
    if len(runs) == 1 and A["crossing"]:
        s, tk, l, *_ = A["crossing"]; c = COLORS.get(runs[0]["nome"], "#7a4fd1")
        ax.plot([tk], [l], "o", ms=8, color=c, mec="white", mew=2)
        ax.annotate(f"{runs[0]['nome']} raggiunge la CE finale\ndel baseline a {tk:.2f} B token", (tk, l), xytext=(-250, -30),
                    textcoords="offset points", fontsize=10.5, color=TXT2, arrowprops=dict(arrowstyle="-", color="#bdbdbd"))
    lo = min(y for y, *_ in finali)
    ax.set_ylim(min(2.93, lo - 0.03), 3.7); ax.set_xlim(0.15, 3.32)
    ax.set_xlabel("Token di training (miliardi)"); ax.set_ylabel("CE di validazione (nats)")
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 0.93)); salva(fig, out, nome)


def g_delta(runs, base, out, nome):
    fig, ax = plt.subplots(figsize=(11, 5.0)); fasi_sfondo(ax, base)
    ax.axhline(0, color=TXT, lw=1)
    vs = sorted(s for s in base["val"] if all(s in r["val"] for r in runs))
    tok, vb = serie_val(base, vs); lo = 0
    ax.text(0.02, 0.0015, f"Baseline del professore (CE finale {base['ce_finale']:.4f})", fontsize=10.5, color=TXT2, va="bottom")
    for r in runs:
        _, v = serie_val(r, vs); d = v - vb; c = COLORS.get(r["nome"], "#7a4fd1")
        ax.plot(tok[1:], d[1:], color=c, lw=2, marker="o", ms=4, label=f"{r['nome']} − baseline")
        ax.annotate("%+.3f" % d[-1], (tok[-1], d[-1]), xytext=(0, -18), textcoords="offset points", ha="center", fontsize=11,
                    color=TXT, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
        lo = min(lo, d[1:].min())
    ax.set_ylim(min(-0.055, lo - 0.01), 0.01); ax.set_xlim(0, 3.1)
    ax.set_xlabel("Token di training (miliardi)")
    ax.set_ylabel("Δ CE validazione (nats)" if len(runs) > 1 else f"Δ CE validazione, {runs[0]['nome']} − baseline (nats)")
    nome_txt = "il modello" if len(runs) > 1 else runs[0]["nome"]
    ax.text(0.02, 0.04, f"Sotto lo zero = {nome_txt} migliore. Primo punto (0.04 B token) fuori scala.", transform=ax.transAxes,
            fontsize=10, color=TXT2)
    if len(runs) > 1:
        ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 1.0), ncol=len(runs), fontsize=11.5)
    salva(fig, out, nome)


def g_bench(runs, base, out, nome):
    fig, ax = plt.subplots(figsize=(10, 4.6 if len(runs) == 1 else 5.4))
    off = [0] if len(runs) == 1 else np.linspace(0.2, -0.2, len(runs))
    xmax = 4.0
    for k, (t, mm, lab) in enumerate(TASKS):
        y0 = len(TASKS) - 1 - k
        for r, o in zip(runs, off):
            v, se = bench(r, t, mm); vb, seb = bench(base, t, mm)
            if v is None or vb is None:
                continue
            c = COLORS.get(r["nome"], "#7a4fd1"); y = y0 + o
            dv = (v - vb) * 100; ic = math.hypot(se, seb) * 100 * 1.96
            xmax = max(xmax, abs(dv) + ic)
            ax.plot([dv - ic, dv + ic], [y, y], color=c, lw=2, solid_capstyle="round")
            ax.plot([dv], [y], "o", ms=9, color=c, mec="white", mew=2)
            ax.annotate("%+.2f pp" % dv, (dv, y), xytext=(0, 8), textcoords="offset points", ha="center", va="bottom",
                        fontsize=11.5 if len(runs) == 1 else 10, color=TXT)
        if len(runs) == 1:
            v, _ = bench(runs[0], t, mm); vb, _ = bench(base, t, mm)
            if v is not None and vb is not None:
                ax.text(xmax + 0.2, y0, "%.1f → %.1f" % (vb * 100, v * 100), va="center", fontsize=11, color=TXT2)
    ax.axvline(0, color=TXT, lw=1); ax.set_yticks(range(len(TASKS)))
    ax.text(0.08, -0.5, "baseline del professore", fontsize=10, color=TXT2, va="center"); ax.set_yticklabels([l for *_, l in TASKS][::-1])
    ax.set_xlim(-xmax - 0.2, xmax + (1.8 if len(runs) == 1 else 0.3)); ax.set_ylim(-0.6, 3.6); ax.grid(axis="y", visible=False)
    if len(runs) == 1:
        ax.set_xlabel(f"Δ accuratezza {runs[0]['nome']} − baseline (punti percentuali, IC 95%)")
        ax.text(xmax + 0.2, 3.55, f"baseline → {runs[0]['nome']} (%)", fontsize=10, color=TXT2)
    else:
        ax.set_xlabel("Δ accuratezza rispetto al baseline (punti percentuali, IC 95%)")
        from matplotlib.lines import Line2D
        ax.legend([Line2D([], [], color=COLORS.get(r["nome"], "#7a4fd1"), marker="o", lw=2) for r in runs],
                  [r["nome"] for r in runs], frameon=False, loc="lower right")
    salva(fig, out, nome)


def g_train(run, base, out, nome):
    st = sorted(s for s in run["train"] if s in base["train"])
    tt = np.array([run["train"][s]["tokens"] for s in st]) / 1e9
    dl = np.array([run["train"][s]["loss"] - base["train"][s]["loss"] for s in st])
    k = 25; sm = np.convolve(dl, np.ones(k) / k, mode="valid"); ts = tt[k - 1:]
    c = COLORS.get(run["nome"], "#7a4fd1")
    fig, ax = plt.subplots(figsize=(11, 4.6)); fasi_sfondo(ax, base)
    ax.axhline(0, color=TXT, lw=1)
    ax.plot(tt, dl, color=c, lw=0.6, alpha=0.25); ax.plot(ts, sm, color=c, lw=2)
    lo = sm[ts >= 0.1].min() if (ts >= 0.1).any() else -0.05
    ax.set_ylim(min(-0.06, lo - 0.01), 0.01); ax.set_xlim(0.1, 3.1)
    ax.set_xlabel("Token di training (miliardi)"); ax.set_ylabel(f"Δ loss di training, {run['nome']} − baseline (nats)")
    ax.text(0.02, 0.05, "Chiara: ogni 10 step. Scura: media mobile su 250 step. Stessi batch e stesso obiettivo nei due run; primi 0.1 B token esclusi.",
            transform=ax.transAxes, fontsize=10, color=TXT2)
    salva(fig, out, nome)


# ----------------------------------------------------------------------------- relazione
def f(x, n=4, segno=False):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n.d."
    return (("%+." if segno else "%.") + str(n) + "f") % x


def migl(x):
    return "n.d." if x is None else f"{x:,}".replace(",", ".")


def relazione(run, base, A, cmp, Ac, costo, costo_c, prezzo, out, fonti):
    N = run["nome"]; mc, mb = run["mc"], base["mc"]
    L = []
    w = L.append
    w(f"# Run {N} (Track A): analisi dei risultati\n")
    w(f"Generata automaticamente da `analizza_run.py` il {datetime.now():%Y-%m-%d %H:%M}. Fonti: {fonti}; baseline "
      f"`spindro/miniple-challenge` @ `{COMMIT[:7]}`, `baselines/3b/`. I commenti in corsivo sono regole automatiche: rileggili prima di usarli.\n")
    w("## Configurazione a confronto\n")
    cols = [("Baseline 3B", base)] + ([(cmp["nome"], cmp)] if cmp else []) + [(N, run)]
    w("| | " + " | ".join(c for c, _ in cols) + " |"); w("|---" * (len(cols) + 1) + "|")
    def riga(lab, fn):
        w(f"| {lab} | " + " | ".join(fn(r) for _, r in cols) + " |")
    riga("Layer / pattern", lambda r: f"{r['mc'].get('n_layers')} / `{r['mc'].get('attention_pattern')}`")
    riga("PLE (canali)", lambda r: str(r["mc"].get("ple_dim")))
    riga("d_model / d_ff", lambda r: f"{r['mc'].get('d_model')} / {r['mc'].get('d_ff')}")
    riga("Parametri totali", lambda r: migl(r["params"]) + ("" if r is base or not r["params"] or not base["params"] else f" ({(r['params'] / base['params'] - 1) * 100:+.2f}%)"))
    riga("Matrici nascoste (Muon)", lambda r: (f"{r['muon'] / 1e6:.1f} M" if r["muon"] else "n.d.") + ("" if r is base or not r["muon"] or not base["muon"] else f" ({(r['muon'] / base['muon'] - 1) * 100:+.0f}%)"))
    riga("Parametri AdamW (embedding, PLE, norme)", lambda r: f"{r['adamw'] / 1e6:.1f} M" if r["adamw"] else "n.d.")
    riga("Grad checkpointing", lambda r: "sì" if r["mc"].get("gradient_checkpointing") else "no")
    w("")
    if A["flop_ratio"]:
        w(f"FLOP per token stimati (6·N su matrici Muon + testa di output, attenzione esclusa): {N} = "
          f"{A['flop_ratio']:.2f}× baseline" + (f", {cmp['nome']} = {Ac['flop_ratio']:.2f}× baseline" if cmp and Ac.get("flop_ratio") else "")
          + ". Iso-parametri e iso-token, " + ("*quasi iso-FLOP*." if abs(A["flop_ratio"] - 1) < 0.05 else "**non iso-FLOP**.") + "\n")

    w("## Loss\n")
    w(f"| Punto | Baseline | {N} | Δ |"); w("|---|---:|---:|---:|")
    w(f"| CE validazione finale (valutatore congelato) | {f(A['ce_base'])} | **{f(A['ce'])}** | **{f(A['dce'], 4, True)}** |")
    w(f"| Perplexity | {math.exp(A['ce_base']):.2f} | {math.exp(A['ce']):.2f} | {math.exp(A['ce']) - math.exp(A['ce_base']):+.2f} |")
    w(f"| Criterio di successo (≤ {A['crit']}) | | {'superato' if A['crit_ok'] else 'NON superato'} | margine {A['crit'] - A['ce']:+.3f} |\n")
    w("Δ CE di validazione per fase (grafico 02):\n")
    for nome, s, tk, d in A["fasi_val"]:
        w(f"- {nome} (step {s}, {tk:.2f} B token): {d:+.3f}")
    ds = [d for *_, d in A["fasi_val"]]
    if len(ds) >= 2:
        w("\n*" + ("Il vantaggio cresce lungo la run." if all(b < a for a, b in zip(ds, ds[1:])) else
                  "Il Δ non è monotono tra le fasi: guarda il grafico 02.") + "*")
    w("\nLoss di training (stessi batch nei due run, quindi confronto diretto), Δ medio per fase: " +
      ", ".join(f"{n} {f(v, 3, True)}" for n, v in A["fasi_train"]) + ".\n")
    if A["crossing"]:
        s, tk, l, p, lp = A["crossing"]
        w(f"Prima validazione schedulata con CE ≤ {A['ce_base']:.4f} (CE finale del baseline): step {s:,} = {tk:.2f} B token"
          + (f" (precedente: step {p:,}, CE {lp:.4f})" if p is not None else "") +
          ". Diagnostica, non risultato di Track B: il punto cade dentro un cooldown pensato per 3 B token.\n")
    else:
        w(f"{N} non scende mai sotto la CE finale del baseline durante la run.\n")

    w("## Benchmark (zero-shot, suite completa" + (f", {A['troncate']} richieste troncate" if A["troncate"] is not None else "") + ")\n")
    w(f"| Task (metrica ufficiale) | Baseline | {N} | Δ (pp) | IC 95% | z |"); w("|---|---:|---:|---:|---:|---:|")
    for b in A["bench"]:
        bold = "**" if abs(b["z"]) >= 1.96 else ""
        w(f"| {b['lab']} | {b['base']:.2f} | {b['run']:.2f} | {bold}{b['d']:+.2f}{bold} | ±{b['ic']:.2f} | {b['z']:.1f} |")
    sig = [b["lab"].split(" ")[0] for b in A["bench"] if abs(b["z"]) >= 1.96]
    w("\nL'IC usa gli errori standard di lm-eval trattati come indipendenti (conservativo). *" +
      (("Fuori dal rumore: " + ", ".join(sig) + ".") if sig else "Nessuna differenza è distinguibile dal rumore.") + "*")
    w("Metriche non ufficiali, per trasparenza: " + ", ".join(f"{b['task']} {b['alt_metr']} {f(b['alt'], 2, True)}" for b in A["bench"]) + ".\n")

    w("## Tempi, throughput, costi\n")
    w(f"| | Baseline (macchina del docente) | {N} |"); w("|---|---:|---:|")
    w(f"| Tempo trainer (start → complete) | {f(A['ore_base'], 2)} h | {f(A['ore_run'], 2)} h |")
    k = lambda x: "n.d." if x is None else f"{x / 1000:.1f} k tok/s"
    w(f"| Throughput mediano fase stabile | {k(A['thr_stab_base'])} | {k(A['thr_stab_run'])} |")
    w(f"| Throughput nel cooldown (softmax completa) | {k(A['thr_cool_base'])} | {k(A['thr_cool_run'])} |")
    w(f"| Picco memoria (train.log) | {f(base['peak'], 2)} GiB | {f(run['peak'], 2)} GiB |\n")
    if A["thr_stab_run"] and A["thr_stab_base"]:
        w(f"Rallentamento in fase stabile: {A['thr_stab_base'] / A['thr_stab_run']:.2f}×. La baseline girava su un'altra macchina e senza gc: confronto indicativo.")
    if costo:
        w(f"Costo {N}: dal lancio della fase ({costo['inizio']}) alla fine dei benchmark ({costo['fine']}) ≈ {costo['ore']:.1f} h × {prezzo} $/h ≈ **{costo['costo']:.1f} $**.\n")
    elif A["ore_run"]:
        w(f"Costo {N} (solo trainer, coda.log non trovato): ≈ {A['ore_run']:.1f} h × {prezzo} $/h ≈ **{A['ore_run'] * prezzo:.1f} $**.\n")

    w("## Anomalie e controlli\n")
    w(f"- Spike di loss (oltre 0.15 nats sopra la mediana mobile, dopo lo step 500): {len(A['spikes'])}" +
      (" (" + ", ".join(f"step {s} loss {l:.3f}" for s, l in A["spikes"][:8]) + ")" if A["spikes"] else "") + ".")
    w(f"- Grad norm massima dopo lo step 500: {f(A['gn_max'], 2)} (baseline {f(A['gn_max_base'], 2)}).")
    w(f"- Segmenti di training (eventi start in metrics.jsonl): {run['n_start']}" + (" (nessun riavvio)." if run["n_start"] == 1 else " (**c'è stato un resume**)."))
    w(f"- Messaggi \"Runtime error during autotuning … out of resource\" in train.log: {run['autotune_err']} (innocui se solo in compilazione: Inductor scarta configurazioni Triton troppo grandi per la 3090).")
    w("- Pause > 120 s tra log consecutivi: " + (", ".join(f"step {s} ({d:.0f} s)" for s, d in A["pause"]) if A["pause"] else "nessuna") +
      ". *Quelle intorno agli step 10,4k e 12,8k sono i cambi di candidati della sampled softmax (ricompilazione), presenti anche nella baseline.*")
    if A["ce_trainer"] is not None:
        diff = abs(A["ce_trainer"] - A["ce"])
        w(f"- CE del trainer a fine run {A['ce_trainer']:.5f} vs CE del valutatore congelato {A['ce']:.5f}: differenza {diff:.5f} ({'entro' if diff <= 0.001 else 'FUORI'} tolleranza 0.001).")
    w("")

    if cmp:
        C = cmp["nome"]
        w(f"## Confronto {C} vs {N} vs baseline\n")
        w(f"| | Baseline | {C} | {N} | {N} − {C} |"); w("|---|---:|---:|---:|---:|")
        w(f"| CE validazione finale | {f(A['ce_base'])} | {f(Ac['ce'])} | {f(A['ce'])} | {f(A['ce'] - Ac['ce'], 4, True)} |")
        w(f"| Δ CE vs baseline | | {f(Ac['dce'], 4, True)} | {f(A['dce'], 4, True)} | |")
        bc = {b["task"]: b for b in Ac["bench"]}
        for b in A["bench"]:
            c = bc.get(b["task"])
            if not c:
                continue
            vr, ser = bench(run, b["task"], b["metr"]); vc, sec = bench(cmp, b["task"], b["metr"])
            dd = (vr - vc) * 100; ic = 1.96 * math.hypot(ser, sec) * 100
            w(f"| {b['lab']} | {b['base']:.2f} | {c['run']:.2f} | {b['run']:.2f} | {dd:+.2f} (±{ic:.2f}) |")
        w(f"| FLOP/token vs baseline (stima) | 1.00× | {f(Ac.get('flop_ratio'), 2)}× | {f(A['flop_ratio'], 2)}× | |")
        w(f"| Throughput fase stabile | {k(A['thr_stab_base'])} | {k(Ac['thr_stab_run'])} | {k(A['thr_stab_run'])} | |")
        w(f"| Tempo trainer | {f(A['ore_base'], 2)} h | {f(Ac['ore_run'], 2)} h | {f(A['ore_run'], 2)} h | |")
        w(f"| Picco memoria | {f(base['peak'], 2)} GiB | {f(cmp['peak'], 2)} GiB | {f(run['peak'], 2)} GiB | |")
        if costo and costo_c:
            w(f"| Costo (lancio fase → fine benchmark) | | {costo_c['costo']:.1f} $ | {costo['costo']:.1f} $ | |")
        w("")
        meglio = C if Ac["ce"] < A["ce"] else N
        w(f"*Sulla CE {meglio} è migliore di {abs(A['ce'] - Ac['ce']):.4f} nats.* Δ di validazione per fase: " +
          "; ".join(f"{a[0]} {C} {a[3]:+.3f} / {N} {b[3]:+.3f}" for a, b in zip(Ac["fasi_val"], A["fasi_val"])) + ".")
        w("Un solo seed per run: una differenza di ~0.01 nats tra le due varianti va letta accanto alla differenza tra i 2 seed del proxy da 41 M (circa 0.005 nats).\n")

    w("## Grafici\n")
    w(f"- `01_ce_validazione`: curve di CE di validazione {N} vs baseline, fasi WSD e crossing.")
    w(f"- `02_delta_ce`: Δ CE {N} − baseline nel tempo.")
    w(f"- `03_benchmark_delta`: Δ dei benchmark con IC 95%.")
    w(f"- `04_delta_train_loss`: Δ della loss di training (appendice).")
    if cmp:
        w(f"- `05_ce_confronto`, `06_delta_ce_confronto`, `07_benchmark_confronto`: gli stessi tre grafici con {cmp['nome']}, {N} e baseline insieme.")
    w("\nOgni grafico c'è in `.png` e `.svg`. I numeri sono anche in `riepilogo.json`.")
    p = os.path.join(out, f"analisi_{N}.md")
    open(p, "w", encoding="utf-8").write("\n".join(L) + "\n")
    return p


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, help="risultati.tar.gz oppure cartella con R-like/ e W-like/")
    ap.add_argument("--run", default="W-like", help="run da analizzare (default W-like)")
    ap.add_argument("--confronta", default="R-like", help="run con cui confrontare ('' per nessuna)")
    ap.add_argument("--baseline", default=None, help="cartella con metrics.jsonl/evaluation.json del baseline (default: scarica)")
    ap.add_argument("--out", default=None, help="cartella di output (default analisi_<run>)")
    ap.add_argument("--prezzo", type=float, default=0.52, help="$/h del Pod (default 0.52)")
    ap.add_argument("--criterio", type=float, default=CRIT_DEFAULT)
    a = ap.parse_args()

    radice = estrai_se_archivio(a.runs)
    out = a.out or f"analisi_{a.run}"
    os.makedirs(out, exist_ok=True)
    d = trova_run(radice, a.run)
    if not d:
        sys.exit(f"Non trovo la cartella {a.run}/ (con metrics.jsonl o train.log) dentro {a.runs}")
    print(f"{a.run}: {d}")
    run = carica_run(d, a.run)
    bdir = a.baseline or scarica_baseline(os.path.join(out, "baseline_3b"))
    base = carica_run(bdir, "baseline")
    cmp = None
    if a.confronta:
        dc = trova_run(radice, a.confronta)
        if dc:
            print(f"{a.confronta}: {dc}"); cmp = carica_run(dc, a.confronta)
        else:
            print(f"  (non trovo {a.confronta}/: niente confronto)")
    for r in [run] + ([cmp] if cmp else []):
        if not r["eval"]:
            print(f"  ATTENZIONE: {r['nome']} senza evaluation.json, niente benchmark.")
    coda_p = trova_file(radice, "coda.log")
    coda = open(coda_p, encoding="utf-8", errors="replace").read() if coda_p else ""

    A = analizza(run, base, a.criterio)
    Ac = analizza(cmp, base, a.criterio) if cmp else None
    costo = costi_da_coda(coda, a.run, a.prezzo)
    costo_c = costi_da_coda(coda, cmp["nome"], a.prezzo) if cmp else None

    g_ce([run], base, A, out, "01_ce_validazione")
    g_delta([run], base, out, "02_delta_ce")
    g_bench([run], base, out, "03_benchmark_delta")
    g_train(run, base, out, "04_delta_train_loss")
    if cmp:
        ordine = [cmp, run]
        g_ce(ordine, base, A, out, "05_ce_confronto")
        g_delta(ordine, base, out, "06_delta_ce_confronto")
        g_bench(ordine, base, out, "07_benchmark_confronto")
    fonti = f"`{os.path.basename(os.path.abspath(a.runs))}`" + (" (con coda.log)" if coda else "")
    md = relazione(run, base, A, cmp, Ac, costo, costo_c, a.prezzo, out, fonti)
    riep = {"run": a.run, "analisi": A, "costo": costo}
    if cmp:
        riep.update({"confronto": cmp["nome"], "analisi_confronto": Ac, "costo_confronto": costo_c})
    json.dump(riep, open(os.path.join(out, "riepilogo.json"), "w", encoding="utf-8"), indent=1, default=float)

    print(f"\nCE {a.run} {A['ce']:.4f} (Δ vs baseline {A['dce']:+.4f})" +
          (f", {cmp['nome']} {Ac['ce']:.4f} (Δ {Ac['dce']:+.4f})" if cmp else ""))
    for b in A["bench"]:
        print(f"  {b['lab']:<26} {b['base']:.2f} -> {b['run']:.2f}  Δ {b['d']:+.2f} pp (±{b['ic']:.2f})")
    print(f"\nFatto. Relazione: {md}\nGrafici in: {os.path.abspath(out)}")


if __name__ == "__main__":
    main()
