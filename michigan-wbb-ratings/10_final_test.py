"""Final model on 2026-27 games, Nov 23 to Dec 21, using only earlier games each week. Compare with and without pace."""
import numpy as np, pandas as pd, lab
lab.WIN["season"]=[(2027,"2026-11-23","2026-12-21",7)]; import os; os.environ["LAB_CONFIRM"]="lead"
o=lab.run({"no pace":lambda c:lab.baseline(c,use_pace=False)},"season").rename(columns={"baseline":"final"})
for n in ("no pace","final"): e=o[n]-o.margin; print(f"{n:8s} games {len(o)}  average miss {e.abs().mean():.2f}  winners {(np.sign(o[n])==np.sign(o.margin)).mean():.1%}  RMSE {(e**2).mean()**.5:.1f}")
