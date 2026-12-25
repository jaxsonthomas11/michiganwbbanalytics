"""Step 5: rate Michigan's lineups. Predicted = the five players' ratings added up. Actual = what happened."""
import numpy as np, pandas as pd
TEAM=130; R=pd.read_parquet("data/rows.parquet"); R=R[(R.season==2027)&R.off_d1&R.def_d1]
P=pd.read_csv("data/player_stats_2026_27.csv").set_index("athlete_id"); im=pd.read_parquet("data/impact.parquet").net
o=R[R.off_id==TEAM].copy(); d=R[R.def_id==TEAM].copy(); o["k"]=o.off.map(tuple); d["k"]=d["def"].map(tuple)
d["opp"]=[im.reindex(x).sum() for x in d.off]
a=o.groupby("k")[["poss","pts"]].sum(); b=d.assign(w=d.opp*d.poss).groupby("k")[["poss","pts","w"]].sum()
L=a.join(b,lsuffix="_for",rsuffix="_against",how="outer").fillna(0); L["poss"]=(L.poss_for+L.poss_against)/2
L["predicted"]=[im.reindex(k).sum() for k in L.index]
L["actual_raw"]=100*(L.pts_for/L.poss_for-L.pts_against/L.poss_against); L["opponent_strength"]=L.w/L.poss_against; L["actual_adjusted"]=L.actual_raw+L.opponent_strength
L["noise_95"]=1.96*100*np.sqrt(1.1/L.poss_for+1.1/L.poss_against)     # one possession varies by about 1.05 points
L.index=[", ".join(P.player.reindex(k).str.split().str[-1]) for k in L.index]
L=L.sort_values("poss",ascending=False)[["poss","predicted","actual_adjusted","noise_95","actual_raw","opponent_strength"]].round(1); L.to_csv("data/michigan_lineups.csv",index_label="lineup")
print(len(L),"lineups used;",(L.poss>=50).sum(),"with 50+ possessions"); print(L.head(10).to_string())
