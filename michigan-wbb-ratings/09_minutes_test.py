import importlib, itertools, numpy as np, pandas as pd, rapm, box, minutes
bt=importlib.import_module("03_backtest"); data,R,B,G=bt.data,bt.R,bt.B,bt.G; F=bt.FINAL
AM=R.groupby("game_id").first()[["home_id","away_id"]]; f=bt.f; AM=(f.home-f.away)
BM=bt.boxmodel(); act={k:x.set_index("athlete_id")["min"] for k,x in B.groupby(["game_id","team_id"])}
def prepare(season,start,end,step):
    J=[]; cut=pd.Timestamp(start); end=pd.Timestamp(end)+pd.Timedelta(days=1)
    while cut<end:
        nxt=min(cut+pd.Timedelta(days=step),end); te=G[(G.season==season)&(G.date>=cut)&(G.date<nxt)]; rows=(R.date<cut).values; b=B[B.date<cut]; bs=b[b.season==season]
        t=rapm.fit(data,rows,season,F["tlam"],by="team",decay=F["decay"]); pr=box.predict(box.features(bs,t),BM).combine_first(box.predict(box.features(b,t),BM)); m=rapm.fit(data,rows,season,F["lam"],prior=pr,decay=F["decay"])
        J.append((te,m.net,t.net,t.attrs["hca"],minutes.history(bs,AM),t.net.rank(ascending=False))); cut=nxt
    return J
def run(J,cfg):
    out=[]
    for te,net,tn,hca,H,rk in J:
        N={t:np.nan_to_num(net.reindex(h[1]).values) for t,h in H.items()}
        for gid,x in te.iterrows():
            if x.home_id not in H or x.away_id not in H: continue
            hc=0 if x.neutral_site==True else 2*hca; p=.71*(tn.get(x.home_id,0)-tn.get(x.away_id,0)+hc); r=dict(game_id=gid,margin=x.margin,p=p,worse=max(rk.get(x.home_id,999),rk.get(x.away_id,999)))
            for n,c in cfg.items():
                v=0; e=0
                for t,sg in ((x.home_id,1),(x.away_id,-1)):
                    ids,m=minutes.expect(H[t],p,**c); v+=sg*(m/40*N[t]).sum(); a=act.get((gid,t))
                    if a is not None: a=200*a/a.sum(); q=pd.Series(m,ids); e+=q.sub(a,fill_value=0).abs().sum()/20
                r[n]=.71*(v+hc); r["m_"+n]=e
            out.append(r)
    return pd.DataFrame(out).dropna()
def show(o,cfg,lab):
    b=next(iter(cfg)); print(f"\n{lab}: {len(o)} games")
    for n in cfg:
        e=(o[n]-o.margin).abs(); d=(o[b]-o.margin).abs()-e; q=o["m_"+b]-o["m_"+n]; print(f"  {n:26s} margin miss {e.mean():6.3f} (gain {d.mean():+.3f} +/- {1.96*d.std()/len(d)**.5:.3f})  minutes miss {o['m_'+n].mean():.3f} (gain {q.mean():+.3f} +/- {1.96*q.std()/len(q)**.5:.3f})  winners {(np.sign(o[n])==np.sign(o.margin)).mean():.3f}")
sub=lambda o:[(o,"all"),(o[o.p.abs()<=8],"expected within 8"),(o[o.worse<=60],"both top 60"),(o[o.worse<=25],"both top 25")]
T=prepare(2026,"2025-11-22","2026-01-31",10); base={"last 6 games (current)":dict(last6=True)}
cfg=dict(base); cfg["recent only"]=dict()
for s in (5,10,20): cfg[f"similar {s}"]=dict(similar=s)
for k in (.15,.3,.5): cfg[f"shorten {k}"]=dict(shorten=k)
for s,k in ((5,.15),(10,.15),(10,.3)): cfg[f"similar {s} + shorten {k}"]=dict(similar=s,shorten=k)
for rc in (4,16): cfg[f"similar 10 rec {rc}"]=dict(similar=10,recency=rc)
o=run(T,cfg)
for q,l in sub(o): show(q,cfg,"TUNING "+l)
# choose on tuning by minutes miss in games expected within 8
q=o[o.p.abs()<=8]; pick=lambda pre:min([n for n in cfg if pre(n)],key=lambda n:q["m_"+n].mean()); S=pick(lambda n:n.startswith("similar") and "+" not in n); K=pick(lambda n:n.startswith("shorten")); C=pick(lambda n:"+" in n); print("\nchosen:",S,"|",K,"|",C)
fin={**base,"recent only":cfg["recent only"],"SIMILAR":cfg[S],"SHORTEN":cfg[K],"BOTH":cfg[C]}
A=run(prepare(2026,"2026-02-01","2026-04-05",10),fin); D=run(prepare(2027,"2026-11-23","2026-12-21",7),fin); A.to_parquet("data/min_a.parquet"); D.to_parquet("data/min_d.parquet")
for o,l in ((A,"FRESH Feb-Apr 2026"),(D,"FRESH Nov-Dec 2026"),(pd.concat([A,D]),"FRESH combined")):
    for q,z in sub(o): show(q,fin,f"{l}, {z}")
