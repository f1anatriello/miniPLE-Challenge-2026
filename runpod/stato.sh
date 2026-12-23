#!/usr/bin/env bash
cd /workspace/miniple-challenge
if pgrep -f "coda_R_W.sh" >/dev/null; then echo "STATO: IN CORSO"; else echo "STATO: FERMO (finito o interrotto: guarda l'ultima riga qui sotto)"; fi
echo "--- ultime righe di coda.log"; tail -n 3 runs/coda.log
for r in W-like R-like; do
  [[ -f runs/$r/train.log ]] || continue
  line=$(grep "^step" runs/$r/train.log | tail -n 1); [[ -n $line ]] || continue
  echo "--- $r"; echo "$line"
  echo "$line" | python3 -c "
import sys,re
l=sys.stdin.read(); s,t=map(int,re.search(r'step\s+(\d+)/(\d+)',l).groups()); v=float(re.search(r'([\d,]+) tok/s',l).group(1).replace(',',''))
h=(t-s)*163840/max(v,1)/3600; print(f'avanzamento {100*s/t:.1f}% | mancano circa {h:.1f} h')"
  break
done
