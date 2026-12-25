"""Optional version: possessions against strong teams count more. Tuned on last season, then checked on this one."""
import numpy as np, pandas as pd, importlib, rapm, box, sys
bt=importlib.import_module("03_backtest"); data,R,B,G=bt.data,bt.R,bt.B,bt.G; F=bt.FINAL
def fit_all(rows,b,bs,season,BM,k,how):
    t0=rapm.fit(data,rows,season,F["tlam"],by="team",decay=F["decay"])
    m=None if k==0 else rapm.strength_weight(data,rows,t0,k,how)
    t=t0 if m is None else rapm.fit(data,rows,season,F["tlam"],by="team",decay=F["decay"],mult=m)
    pr=box.predict(box.features(bs,t),BM).combine_first(box.predict(box.features(b,t),BM))
    return rapm.fit(data,rows,season,F["lam"],prior=pr,decay=F["decay"],mult=m),t,t0,m
def run(season,start,end,cfg,step,BM):
    out=[]; cut=pd.Timestamp(start); end=pd.Timestamp(end)+pd.Timedelta(days=1)
    while cut<end:
        nxt=min(cut+pd.Timedelta(days=step),end); te=G[(G.season==season)&(G.date>=cut)&(G.date<nxt)]; rows=(R.date<cut).values; b=B[B.date<cut]; bs=b[b.season==season]; have=set(bs.team_id)
        M={n:fit_all(rows,b,bs,season,BM,*c) for n,c in cfg.items()}; rk=next(iter(M.values()))[2].net.rank(ascending=False)
        for gid,g in te.iterrows():
            if g.home_id not in have or g.away_id not in have: continue
            row=dict(game_id=gid,date=g.date,margin=g.margin)
            for n,(m,t,_,_) in M.items(): row[n]=.71*(bt.lineup_value(bs,g.home_id,m.net,0)-bt.lineup_value(bs,g.away_id,m.net,0)+(0 if g.neutral_site==True else 2*t.attrs["hca"]))
            row["_worse"]=max(rk.get(g.home_id,999),rk.get(g.away_id,999)); out.append(row)
        cut=nxt
    return pd.DataFrame(out).dropna()
def table(o):
    c=[x for x in o if x!="_worse"]; a=bt.score(o[c]); s=bt.score(o.loc[o._worse<=60,c]); return a[["MAE","winners","games"]].join(s[["MAE","winners","games"]],rsuffix="_top60")
if __name__=="__main__":
    BM=bt.boxmodel(); cfg={"even":(0,"both")}
    for how in ("both","weaker"):
        for k in (.25,.5,1.0): cfg[f"{how}_{k}"]=(k,how)
    print("TUNING 2025-26\n",table(run(2026,"2025-11-22","2026-01-31",cfg,24,BM)).to_string(),flush=True)
    o=run(2027,"2026-11-23","2026-12-21",cfg,7,BM); o.to_parquet("data/test_strong.parquet"); print("CHECK 2026-27\n",table(o).to_string())
    for n in list(cfg)[1:]:
        for lab,q in (("all",o),("top60",o[o._worse<=60])):
            d=(q["even"]-q.margin).abs()-(q[n]-q.margin).abs(); print(n,lab,"gain",round(d.mean(),3),"+/-",round(1.96*d.std()/len(d)**.5,3))
    rows=np.ones(len(R),bool); bs=B[B.season==2027]; P=pd.read_csv("data/player_stats_2026_27.csv").set_index("athlete_id"); out=P[["player","team","team_id","poss"]].copy()
    for n in cfg:
        m,t,t0,w=fit_all(rows,B,bs,2027,BM,*cfg[n]); out[n]=m.net.reindex(out.index)
        tr=t[t.index!=-1].net.rank(ascending=False); print(n,"Michigan rank",int(tr[130]),"net",round(t.net[130],1))
        if w is not None:
            k=(R.season==2027)&(R.off_id==130); print("   weights",pd.Series(w[k]).groupby(R.def_id[k].values).mean().round(2).to_dict())
    out.to_csv("data/strong_opponent_ratings.csv"); print(out[out.team_id==130].sort_values("even",ascending=False).round(1).to_string())
