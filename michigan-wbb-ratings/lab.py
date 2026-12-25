"""Shared test bench. An idea is a function build(ctx) -> predict(game) giving the home margin.
ctx holds ONLY information from before ctx.cut. Agents may use the 'tune' games only; 'confirm' is locked."""
import importlib, os, time, numpy as np, pandas as pd, rapm, box, minutes, pace
from types import SimpleNamespace as NS
bt=importlib.import_module("03_backtest"); data,R,B,G=bt.data,bt.R,bt.B,bt.G; F=bt.FINAL; MARGIN=bt.f.home-bt.f.away
WIN={"tune":[(2026,"2025-11-22","2026-01-31",14)],"confirm":[(2026,"2026-02-01","2026-04-05",14),(2027,"2026-11-23","2026-12-21",7)]}
POS=0.71
def boxmodel_before(cut,season):
    """box score weights learned only from games before the cutoff"""
    full=[s for s in (2026,) if s<season]
    if full: return bt.boxmodel()
    rows=(R.date<cut).values; b=B[B.date<cut]; t=rapm.fit(data,rows,season,150,by="team"); X=box.features(b,t)
    return box.learn(X,rapm.fit(data,rows,season,2000,prior=bt.team_prior(b,t)),minposs=400)
def context(season,cut):
    rows=(R.date<cut).values; b=B[B.date<cut]; bs=b[b.season==season]
    c=NS(season=season,cut=cut,rows=rows,box=b,box_season=bs,teams=set(bs.team_id)); c.bm=boxmodel_before(cut,season)
    c.team=rapm.fit(data,rows,season,F["tlam"],by="team",decay=F["decay"]); c.hca=c.team.attrs["hca"]
    c.prior=box.predict(box.features(bs,c.team),c.bm).combine_first(box.predict(box.features(b,c.team),c.bm))
    c.player=rapm.fit(data,rows,season,F["lam"],prior=c.prior,decay=F["decay"]); c.hist=minutes.history(bs,MARGIN[MARGIN.index.isin(bs.game_id.unique())]); return c
def baseline(c,use_pace=True):
    N={t:np.nan_to_num(c.player.net.reindex(h[1]).values) for t,h in c.hist.items()}
    pc=pace.Pace(c.cut,c.season)
    def predict(g):
        hc=0 if g.neutral_site==True else 2*c.hca; p=POS*(c.team.net.get(g.home_id,0)-c.team.net.get(g.away_id,0)+hc); v=0
        for t,s in ((g.home_id,1),(g.away_id,-1)): v+=s*(minutes.expect(c.hist[t],p,similar=10,shorten=.15)[1]/40*N[t]).sum()
        return POS*(v+hc)*(pc.factor(g.home_id,g.away_id) if use_pace else 1)
    return predict
_C={}
def contexts(which="tune"):
    if which!="tune" and os.environ.get("LAB_CONFIRM")!="lead": raise PermissionError("confirm games are locked; only the lead may use them")
    if which not in _C:
        L=[]
        for season,a,z,step in WIN[which]:
            cut=pd.Timestamp(a); end=pd.Timestamp(z)+pd.Timedelta(days=1)
            while cut<end:
                nxt=min(cut+pd.Timedelta(days=step),end); c=context(season,cut); te=G[(G.season==season)&(G.date>=cut)&(G.date<nxt)]; rk=c.team.net.rank(ascending=False)
                te=te[te.home_id.isin(c.teams)&te.away_id.isin(c.teams)]; te=te.assign(worse=np.maximum(rk.reindex(te.home_id).values,rk.reindex(te.away_id).values)); L.append((c,te.dropna(subset=["margin"]))); cut=nxt
        _C[which]=L
    return _C[which]
def run(ideas,which="tune"):
    """ideas: dict name -> build function. Returns one row per game with a column per idea plus 'baseline'."""
    out=[]
    for c,te in contexts(which):
        P={"baseline":baseline(c),**{n:f(c) for n,f in ideas.items()}}
        for gid,g in te.iterrows(): out.append(dict(game_id=gid,date=g.date,margin=g.margin,worse=g.worse,home_id=g.home_id,away_id=g.away_id,**{n:float(f(g)) for n,f in P.items()}))
    return pd.DataFrame(out)
def report(o,names=None):
    names=names or [c for c in o if c not in("game_id","date","margin","worse","home_id","away_id","baseline")]; r=[]
    for lab,q in (("all",o),("top60",o[o.worse<=60]),("top25",o[o.worse<=25])):
        b=(o.baseline-o.margin).abs().loc[q.index]; r.append((lab,"baseline",len(q),b.mean(),0,0,(np.sign(q.baseline)==np.sign(q.margin)).mean()))
        for n in names: e=(q[n]-q.margin).abs(); d=b-e; r.append((lab,n,len(q),e.mean(),d.mean(),1.96*d.std()/len(d)**.5,(np.sign(q[n])==np.sign(q.margin)).mean()))
    return pd.DataFrame(r,columns=["games","idea","n","miss","gain","gain_95","winners"]).round(3)
if __name__=="__main__":
    t=time.time(); o=run({}); print(report(o).to_string(),"\nseconds",round(time.time()-t))
