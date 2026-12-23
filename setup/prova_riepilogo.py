# Legge le misure di prova_bench.py e stampa: memoria di picco, stima per micro-batch 20 (la run vera),
# velocita' relativa al baseline. Calibra la stima con il picco reale del baseline sulla 3090 (19,25 GiB,
# baselines/3b/train.log). Nessuna dipendenza oltre la libreria standard.
# Uso: python prova_riepilogo.py <cartella risultati>
import json, sys
from pathlib import Path

D = Path(sys.argv[1])
BASE_3090_PEAK = 19.25      # GiB, picco allocato del baseline ufficiale a micro-batch 20 sulla 3090
BASE_3090_HOURS = 10.58     # ore del baseline ufficiale (38.090 s)
LIMIT = 23.5                # GiB utilizzabili circa su una 3090 da 24 GB
R = [json.loads(p.read_text()) for p in sorted((D / "bench").glob("*.json"))]
R.sort(key=lambda r: (r["config"], r["compile_mode"], r["grad_checkpointing"], r["micro_batch"]))
ok = [r for r in R if r.get("status") == "ok"]

print("\n=== Misure grezze sulla", ok[0]["gpu"] if ok else "GPU")
print(f"{'config':9s} {'mb':>3s} {'gc':>3s} {'compile':27s} {'stato':6s} {'picco GiB':>9s} {'s/step':>7s} {'tok/s':>8s} {'1a loss':>8s}")
for r in R:
    print(f"{r['config']:9s} {r['micro_batch']:3d} {'si' if r['grad_checkpointing'] else 'no':>3s} {r['compile_mode']:27s} "
          f"{r['status']:6s} {r.get('peak_allocated_gib', float('nan')):9.2f} {r.get('step_s', float('nan')):7.3f} "
          f"{r.get('tokens_per_s', float('nan')):8.0f} {r.get('first_loss', float('nan')):8.3f}")

def pick(cfg, mb, gc, mode="default"):
    for r in ok:
        if (r["config"], r["micro_batch"], r["grad_checkpointing"], r["compile_mode"]) == (cfg, mb, gc, mode):
            return r

def curve(cfg, gc):
    return sorted((r["micro_batch"], r["peak_allocated_gib"], r["peak_reserved_gib"]) for r in ok
                  if (r["config"], r["grad_checkpointing"], r["compile_mode"]) == (cfg, gc, "default"))

def at20(cfg, gc):
    """Memoria a micro-batch 20: misurata se c'e' il punto a 20, altrimenti retta per i due micro-batch piu' grandi.
    Restituisce (allocata, scarto riservata-allocata, come e' stata ottenuta) oppure None."""
    pts = curve(cfg, gc)
    if pts and pts[-1][0] == 20:
        m, alloc, res = pts[-1]
        return alloc, res - alloc, "misurata a mb 20"
    if len(pts) < 2:
        return None
    (m1, p1, _), (m2, p2, r2) = pts[-2], pts[-1]
    note = f"retta per mb {m1} e {m2}"
    if gc and m2 < 8:
        note += ", INAFFIDABILE: con il checkpointing a mb <= 4 il picco e' piatto"
    return p2 + (p2 - p1) / (m2 - m1) * (20 - m2), r2 - p2, note

print("\n=== Picco per micro-batch con gradient checkpointing (aumento per sequenza in piu')")
for cfg in ("rlike", "wlike"):
    pts = curve(cfg, True)
    if pts:
        row = "  ".join(f"mb {m}: {a:.2f}" for m, a, _ in pts)
        steps = "  ".join(f"{(a2 - a1) / (m2 - m1) * 1024:+.0f}" for (m1, a1, _), (m2, a2, _) in zip(pts, pts[1:]))
        print(f"  {cfg:9s} {row} GiB | MiB per sequenza tra punti consecutivi: {steps}")
        if max(r for _, _, r in pts) > 7.3:
            print(f"  {cfg:9s} attenzione: memoria riservata vicina agli 8 GB della 4060. Se s/step cresce molto piu' del"
                  " micro-batch, la GPU puo' aver usato la RAM di sistema: la memoria misurata resta valida, il tempo no.")

base = at20("baseline", False)
k = BASE_3090_PEAK / base[0] if base else None
print("\n=== Memoria a micro-batch 20 sulla 3090 (allocata, calibrata sul baseline; tra parentesi come e' ottenuta)")
if k:
    print(f"Baseline: stima {base[0]:.2f} GiB contro 19,25 reali sulla 3090 -> fattore di calibrazione {k:.3f}")
for cfg in ("baseline", "rlike", "wlike"):
    for gc in (False, True):
        e = at20(cfg, gc)
        if e is None:
            continue
        m, gap, note = e
        if k:
            cal = m * k
            verdict = "ENTRA" if cal + gap < LIMIT - 1 else "AL LIMITE" if cal + gap < LIMIT else "NON ENTRA"
            print(f"  {cfg:9s} gc={'si' if gc else 'no'}: grezza {m:6.2f} | calibrata {cal:6.2f} GiB"
                  f" | + riservata in piu' {gap:4.2f} = {cal + gap:6.2f} GiB -> {verdict}  ({note})")
        else:
            print(f"  {cfg:9s} gc={'si' if gc else 'no'}: grezza {m:6.2f} GiB  ({note})")
print("  Verdetto su calibrata + scarto riservata-allocata misurato sulla 4060; soglia 23,5 GiB. AL LIMITE = trattalo come NON ENTRA.")

print("\n=== Velocita' relativa al baseline (stesso micro-batch, il piu' grande riuscito) e tempo indicativo sulla 3090")
for cfg in ("baseline", "rlike", "wlike"):
    for gc in (False, True):
        for mb in (4, 2, 1):  # il baseline senza checkpointing non entra oltre mb 4 negli 8 GB
            r, b = pick(cfg, mb, gc), pick("baseline", mb, False)
            if r and b:
                rel = b["tokens_per_s"] / r["tokens_per_s"]
                print(f"  {cfg:9s} gc={'si' if gc else 'no'} (mb {mb}): tempo x{rel:.2f} -> circa {BASE_3090_HOURS * rel:.1f} h sulla 3090 (indicativo)")
                break

print("\n=== Throughput con checkpointing a micro-batch grandi (sulla 3090 si lavora a mb 20)")
for cfg in ("rlike", "wlike"):
    rs = sorted((r for r in ok if r["config"] == cfg and r["grad_checkpointing"] and r["compile_mode"] == "default"),
                key=lambda r: r["micro_batch"])
    if rs:
        print(f"  {cfg:9s} " + "  ".join(f"mb {r['micro_batch']}: {r['tokens_per_s']:.0f} tok/s" for r in rs))

print("\n=== Compilazione max-autotune (quella della run vera)")
for r in R:
    if r["compile_mode"].startswith("max-autotune"):
        print(f"  {r['config']:9s}: {r['status']} | primo step con compilazione {r.get('first_step_s_incl_compile', float('nan')) / 60:.1f} min")

ev = sorted(D.glob("eval_3b_bs*.json"))
print("\n=== Valutazione del checkpoint 3B ufficiale (atteso 3.0082439556717873 a batch 20)")
for p in ev:
    d = json.loads(p.read_text())
    ce = next((d[k] for k in ("loss", "ce", "validation_loss", "val_loss") if k in d), None)
    print(f"  {p.name}: {ce if ce is not None else json.dumps(d)[:300]}"
          + (f"  (differenza {ce - 3.0082439556717873:+.6f})" if isinstance(ce, float) else ""))
if not ev:
    print("  nessuna valutazione trovata")
