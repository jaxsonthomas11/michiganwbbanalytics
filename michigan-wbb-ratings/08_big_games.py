"""Which version predicts BIG games best? Fresh games: Feb 1 to the end of 2025-26, never used for tuning."""
import importlib, numpy as np, pandas as pd, rapm, box
s=importlib.import_module("06_strong_opponents"); bt,data,R,B,G=s.bt,s.data,s.R,s.B,s.G; F=bt.FINAL
P=pd.read_parquet("data/poss_stint.parquet"); g=[]
for y in (2025,2026,2027):
    p=pd.read_parquet(f"data/play_by_play_{y}.parquet",columns=["game_id","possession_number","is_garbage_time"]); p["is_garbage_time"]=p.is_garbage_time.fillna(False).astype(bool); g.append(p.groupby(["game_id","possession_number"]).is_garbage_time.max().reset_index())
g=pd.concat(g).merge(P,on=["game_id","possession_number"]).groupby(["game_id","stint","off_id"]).is_garbage_time.mean()
gs=g.reindex(pd.MultiIndex.from_frame(R[["game_id","stint","off_id"]])).fillna(0).values; print("garbage share of possessions",round(np.average(gs,weights=R.poss),3))
def fit(rows,b,bs,season,BM,k,garb):
    t0=rapm.fit(data,rows,season,F["tlam"],by="team",decay=F["decay"]); m=np.ones(len(R))
    if k: m=rapm.strength_weight(data,rows,t0,k,"weaker")
    if garb is not None: m=m*(1-(1-garb)*gs)
    t=rapm.fit(data,rows,season,F["tlam"],by="team",decay=F["decay"],mult=m)
    pr=box.predict(box.features(bs,t),BM).combine_first(box.predict(box.features(b,t),BM)); return rapm.fit(data,rows,season,F["lam"],prior=pr,decay=F["decay"],mult=m),t,t0
cfg={"flat":(0,None),"medium":(.5,None),"heavy":(1.,None),"no garbage time":(0,.05),"medium + no garbage":(.5,.05)}
def run(season,start,end,step,BM):
    out=[]; cut=pd.Timestamp(start); end=pd.Timestamp(end)+pd.Timedelta(days=1)
    while cut<end:
        nxt=min(cut+pd.Timedelta(days=step),end); te=G[(G.season==season)&(G.date>=cut)&(G.date<nxt)]; rows=(R.date<cut).values; b=B[B.date<cut]; bs=b[b.season==season]; have=set(bs.team_id)
        M={n:fit(rows,b,bs,season,BM,*c) for n,c in cfg.items()}; rk=M["flat"][2].net.rank(ascending=False)
        for gid,x in te.iterrows():
            if x.home_id not in have or x.away_id not in have: continue
            r=dict(game_id=gid,date=x.date,margin=x.margin,home=x.home_id,away=x.away_id,worse=max(rk.get(x.home_id,999),rk.get(x.away_id,999)))
            for n,(m,t,_) in M.items(): r[n]=.71*(bt.lineup_value(bs,x.home_id,m.net,0)-bt.lineup_value(bs,x.away_id,m.net,0)+(0 if x.neutral_site==True else 2*t.attrs["hca"]))
            out.append(r)
        cut=nxt
    return pd.DataFrame(out).dropna()
BM=bt.boxmodel()     # box weights were learned on 2025-26, the same for every version here
A=run(2026,"2026-02-01","2026-04-05",16,BM); C=run(2027,"2026-11-23","2026-12-21",15,BM); A.to_parquet("data/big_a.parquet"); C.to_parquet("data/big_c.parquet")
def show(o,lab):
    print("\n"+lab,len(o))
    for n in cfg:
        e=(o[n]-o.margin).abs(); d=(o.flat-o.margin).abs()-e; print(f"  {n:22s} miss {e.mean():6.2f}  winners {(np.sign(o[n])==np.sign(o.margin)).mean():.3f}  better than flat by {d.mean():+.2f} +/- {1.96*d.std()/len(d)**.5:.2f}")
for o,l in ((A,"Feb-Apr 2026"),(C,"Nov 23-Dec 21 2026"),(pd.concat([A,C]),"both")):
    for c,t in ((999,"all games"),(60,"both teams top 60"),(25,"both teams top 25")): show(o[o.worse<=c],f"{l}, {t}")
