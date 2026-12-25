"""Predict one game. Usage: python 07_predict_game.py HOME_ID AWAY_ID [neutral]   (Michigan 130, USC 30, Ohio State 194)
Ratings: the flat model. Minutes: from games about as close as this one should be, with a slightly shorter bench."""
import sys, importlib, numpy as np, pandas as pd, rapm, box, minutes, pace
from scipy.stats import norm
bt=importlib.import_module("03_backtest"); data,R,B=bt.data,bt.R,bt.B; F=bt.FINAL
h,a=int(sys.argv[1]),int(sys.argv[2]); neutral="neutral" in sys.argv; bs=B[B.season==2027]; rows=np.ones(len(R),bool); BM=bt.boxmodel()
nm=bs.drop_duplicates("team_id").set_index("team_id").team_location; pn=bs.drop_duplicates("athlete_id").set_index("athlete_id").athlete_display_name
t=rapm.fit(data,rows,2027,F["tlam"],by="team",decay=F["decay"]); pr=box.predict(box.features(bs,t),BM).combine_first(box.predict(box.features(B,t),BM)); m=rapm.fit(data,rows,2027,F["lam"],prior=pr,decay=F["decay"])
H=minutes.history(bs[bs.team_id.isin([h,a])],bt.f.home-bt.f.away); pc=pace.Pace(R.date.max()+pd.Timedelta(days=1),2027); P=pc.possessions(h,a); hc=0 if neutral else t.attrs["hca"]
p=.71*(t.net[h]-t.net[a]+2*hc); SD=13.3   # typical size of a miss (RMSE) on 2026-27 test games
print(f"Data through {R.date.max().date()}. {nm[a]} at {nm[h]}{' (neutral court)' if neutral else ''}. Expected pace: {P:.0f} possessions each.")
print(f"Second opinion, using team ratings only: {nm[h] if p>0 else nm[a]} by {abs(p):.1f}")
for lab,c in (("prediction",dict(similar=10,shorten=.15)),):
    v={}; T={}
    for x in (h,a):
        ids,mi=minutes.expect(H[x],p,**c); k=pd.DataFrame(dict(player=pn.reindex(ids).values,minutes=mi,O=m.O.reindex(ids).fillna(0).values,D=m.D.reindex(ids).fillna(0).values)); T[x]=k.assign(impact=k.O+k.D).sort_values("minutes",ascending=False)
        for z in "OD": v[x,z]=(k.minutes/40*k[z]).sum()
    mu=m.attrs["mu"]; margin=.71*(v[h,"O"]+v[h,"D"]-v[a,"O"]-v[a,"D"]+2*hc)*pc.factor(h,a); mid=P/100*(mu+(v[h,"O"]-v[h,"D"]+v[a,"O"]-v[a,"D"])/2); A=mid+margin/2; Z=mid-margin/2
    fav,other=(h,a) if A>=Z else (a,h)
    print(f"\nPredicted score: {nm[h]} {A:.0f}, {nm[a]} {Z:.0f}\n{nm[fav]} by {abs(A-Z):.1f}, {norm.cdf(abs(A-Z)/SD):.0%} to win. A typical miss is about 10 points.\nExpected minutes:")
    for x in (h,a): print("  ",nm[x]+":","; ".join(f"{q.player} {q.minutes:.0f}" for q in T[x].itertuples() if q.minutes>=3))
