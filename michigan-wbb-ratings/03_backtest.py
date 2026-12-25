"""Step 3: does it predict games it has not seen? Only information from before each game is used."""
import numpy as np, pandas as pd, rapm, box, sys, time
R0=pd.read_parquet("data/rows.parquet"); data=rapm.Data(R0,pd.read_parquet("data/shooting.parquet")); R=data.R
B=box.loadbox(); B=B[B["min"]>0]
G=R.groupby("game_id").first()[["season","date","home_id","away_id","neutral_site"]]
f=pd.concat([pd.read_parquet(f"data/team_box_{y}.parquet") for y in (2025,2026,2027)]).drop_duplicates(["game_id","team_home_away"]).pivot(index="game_id",columns="team_home_away",values="team_score").astype(float)
G["margin"]=(f.home-f.away).reindex(G.index)
D1=R.groupby(["season","off_id"]).off_d1.first().to_dict()
G=G[[D1.get((s,h),False) and D1.get((s,a),False) for s,h,a in zip(G.season,G.home_id,G.away_id)]]
def team_prior(b,t):
    k=b.sort_values("date").groupby("athlete_id").team_id.last(); return pd.DataFrame(dict(O=k.map(t.O).fillna(0)/5,D=k.map(t.D).fillna(0)/5))
def boxmodel(season=2026,lam=2000):
    rows=data.season==season; b=B[B.season==season]; t=rapm.fit(data,rows,season,150,by="team")
    return box.learn(box.features(b,t),rapm.fit(data,rows,season,lam,prior=team_prior(b,t)))
def lineup_value(bs,t,net,fill):
    x=bs[bs.team_id==t]; x=x[x.game_id.isin(x.sort_values("date").game_id.drop_duplicates().tail(6))]
    m=x.groupby("athlete_id")["min"].sum(); return float((5*m/m.sum()*net.reindex(m.index).fillna(fill)).sum())
def run(season,start,end,cfg,step,BM):
    out=[]; cut=pd.Timestamp(start); end=pd.Timestamp(end)+pd.Timedelta(days=1)
    while cut<end:
        nxt=min(cut+pd.Timedelta(days=step),end); te=G[(G.season==season)&(G.date>=cut)&(G.date<nxt)]; rows=(R.date<cut).values; b=B[B.date<cut]; bs=b[b.season==season]; M={}; T={}
        for n,c in cfg.items():
            key=(c.get("tlam",150),c["decay"],c.get("luck",True))
            if key not in T: T[key]=rapm.fit(data,rows,season,key[0],by="team",decay=key[1],luck=key[2])
            t=T[key]
            if c["kind"]=="team": M[n]=("team",t.net,t.attrs["hca"]); continue
            if c["kind"]=="raw":
                r=R[rows&(data.season==season)]; z=[r[[k,"pts","poss"]].explode(k).groupby(k)[["pts","poss"]].sum() for k in ("off","def")]
                M[n]=("p",(100*(z[0].pts/z[0].poss-z[1].pts/z[1].poss)/5).dropna(),t.attrs["hca"]); continue
            pr={"zero":lambda:None,"teamprior":lambda:team_prior(b,t),"box":lambda:box.predict(box.features(bs,t),BM).combine_first(box.predict(box.features(b,t),BM))}[c["kind"]]()
            m=pr.assign(net=pr.O+pr.D) if c.get("lam") is None else rapm.fit(data,rows,season,c["lam"],prior=pr,decay=c["decay"],luck=c.get("luck",True)); M[n]=("p",m.net,t.attrs["hca"])
        have=set(bs.team_id)
        for gid,g in te.iterrows():
            if g.home_id not in have or g.away_id not in have: continue
            row=dict(game_id=gid,date=g.date,margin=g.margin)
            for n,(k,net,h) in M.items():
                v=net.get(g.home_id,0)-net.get(g.away_id,0) if k=="team" else lineup_value(bs,g.home_id,net,0)-lineup_value(bs,g.away_id,net,0)
                row[n]=.71*(v+(0 if g.neutral_site==True else 2*h))
            out.append(row)
        cut=nxt
    return pd.DataFrame(out).dropna()
def score(o):
    return pd.DataFrame({n:dict(MAE=(o[n]-o.margin).abs().mean(),RMSE=((o[n]-o.margin)**2).mean()**.5,winners=(np.sign(o[n])==np.sign(o.margin)).mean(),slope=np.polyfit(o[n],o.margin,1)[0],games=len(o)) for n in o.columns[3:]}).T.round(3)
if __name__=="__main__" and "tune" in sys.argv:
    t0=time.time(); BM=boxmodel(); print("setup",time.time()-t0,flush=True); c={}
    for lam in (500,1500,4000): c[f"zero_{lam}"]=dict(kind="zero",lam=lam,decay=.5); c[f"team_{lam}"]=dict(kind="teamprior",lam=lam,decay=.5); c[f"box_{lam}"]=dict(kind="box",lam=lam,decay=.5)
    c["box_only"]=dict(kind="box",decay=.5); c["box_1500_d.2"]=dict(kind="box",lam=1500,decay=.2); c["box_1500_d.8"]=dict(kind="box",lam=1500,decay=.8); c["box_1500_noluck"]=dict(kind="box",lam=1500,decay=.5,luck=False); c["raw+-"]=dict(kind="raw",decay=.5)
    for tl in (40,150,500): c[f"TEAM{tl}"]=dict(kind="team",tlam=tl,decay=.5)
    print("TUNING on 2025-26\n",score(run(2026,"2025-11-22","2026-01-31",c,24,BM)).to_string()); print(time.time()-t0)
if __name__=="__main__" and "tune2" in sys.argv:
    BM=boxmodel(); c={}
    for tl in (8,20,40):
        for lam in (400,1000): c[f"box_t{tl}_{lam}"]=dict(kind="box",lam=lam,decay=.7,tlam=tl); c[f"box_t{tl}_{lam}_noluck"]=dict(kind="box",lam=lam,decay=.7,tlam=tl,luck=False)
        c[f"TEAM{tl}"]=dict(kind="team",tlam=tl,decay=.7)
    print("TUNING 2 on 2025-26\n",score(run(2026,"2025-11-22","2026-01-31",c,24,BM)).to_string())
FINAL=dict(kind="box",lam=1000,decay=.7,tlam=8)
if __name__=="__main__" and "test" in sys.argv:
    BM=boxmodel(); c={"Raw plus-minus":dict(kind="raw",decay=.7,tlam=8),"RAPM, shrink to zero (textbook)":dict(kind="zero",lam=500,decay=.7,tlam=8),"Team ratings only":dict(kind="team",tlam=8,decay=.7),"Box score only":dict(kind="box",decay=.7,tlam=8),"RAPM, shrink to box + team (ours)":FINAL}
    o=run(2027,"2026-11-23","2026-12-21",c,7,BM); o.to_parquet("data/test_predictions.parquet"); s=score(o); s.to_csv("data/test_scores.csv"); print("TEST on 2026-27\n",s.to_string())
    d=(o["Raw plus-minus"]-o.margin).abs()-(o["RAPM, shrink to box + team (ours)"]-o.margin).abs(); print("gain vs raw",d.mean(),"+/-",1.96*d.std()/len(d)**.5)
    d=(o["Team ratings only"]-o.margin).abs()-(o["RAPM, shrink to box + team (ours)"]-o.margin).abs(); print("gain vs team",d.mean(),"+/-",1.96*d.std()/len(d)**.5)
