"""Step 4: final ratings plus a BBall Index style stat sheet, built only from women's college data."""
import numpy as np, pandas as pd, importlib, rapm, box
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss
bt=importlib.import_module("03_backtest"); data,R,B=bt.data,bt.R,bt.B; SE=2027; F=bt.FINAL
# ---------- 1. impact ----------
BM=bt.boxmodel(); rows=np.ones(len(R),bool); cur=B[B.season==SE]
team=rapm.fit(data,rows,SE,F["tlam"],by="team",decay=F["decay"])
pr=box.predict(box.features(cur,team),BM).combine_first(box.predict(box.features(B,team),BM))
im=rapm.fit(data,rows,SE,F["lam"],prior=pr,decay=F["decay"])
def spread(ids_wanted):
    """how uncertain is each rating? (ridge regression read as a Bayesian model)"""
    from scipy.sparse.linalg import cg; import scipy.sparse as sp
    X,ids=data.P; m=len(ids); wt=data.poss*F["decay"]**(SE-data.season); y=100*(data.pts+data.luck(rows))/data.poss
    b=np.r_[im.O,im.D,im.attrs["mu"],im.attrs["hca"]]; s2=np.average((y-X@b)**2*data.poss,weights=wt)/1; pen=np.r_[np.full(2*m,float(F["lam"])),1e-3,1e-3]
    A=(X.T.multiply(wt).tocsr()@X).tocsr()+sp.diags(pen); P=sp.diags(1/A.diagonal()); out={}
    for i in ids_wanted:
        k=ids.get_loc(i); e=np.zeros(2*m+2); e[k]=e[m+k]=1; z,_=cg(A,e,rtol=1e-5,M=P); out[i]=(s2*(e@z))**.5
    return pd.Series(out)
# ---------- 2. shots: how hard was it, and did she beat that? ----------
C=["game_id","season","possession_number","type_text","text","team_id","athlete_id_1","athlete_id_2","points_attempted","is_field_goal","is_free_throw","scoring_play","shot_family","coordinate_x","coordinate_y","is_driving","is_pullup","is_step_back","is_floater","is_turnaround","is_running","is_cutting","is_putback","is_transition","turnover_type_std","is_shooting_foul"]
p=pd.concat([pd.read_parquet(f"data/play_by_play_{y}.parquet",columns=C) for y in (2026,2027)]); p=p[p.game_id.isin(R.game_id.unique())]
for c in [c for c in C if c.startswith("is_")]+["scoring_play"]: p[c]=p[c].fillna(False).astype(bool)
fg=p[p.is_field_goal]; three=fg.text.str.contains("three point",case=False,na=False)|(fg.points_attempted==3)   # labels sometimes sit only in the text
s=fg.assign(points_attempted=np.where(three,3,2)).copy(); s["made"]=s.scoring_play.astype(int)
s["dist"]=np.hypot(41.75-s.coordinate_x.abs(),s.coordinate_y); s["angle"]=np.degrees(np.arctan2(s.coordinate_y.abs(),(41.75-s.coordinate_x.abs()))); s["three"]=(s.points_attempted==3).astype(int)
for f in ("layup","hook","tip"): s[f]=(s.shot_family==f).astype(int)
s["rim"]=((s.three==0)&((s.dist<=4)|s.shot_family.isin(["layup","dunk","tip"]))).astype(int)
FX=["dist","angle","three","layup","hook","tip","is_driving","is_pullup","is_step_back","is_floater","is_turnaround","is_running","is_cutting","is_putback","is_transition"]
clf=HistGradientBoostingClassifier(max_depth=4,learning_rate=.06,max_iter=200,min_samples_leaf=300).fit(s.loc[s.season==2026,FX].astype(float),s[s.season==2026].made)
s["xfg"]=clf.predict_proba(s[FX].astype(float))[:,1]; s["xpts"]=s.xfg*s.points_attempted; s["pts"]=s.made*s.points_attempted
v=s[s.season==SE]; base=s[s.season==2026].groupby("three").made.mean(); print("shot model log loss on 2026-27",round(log_loss(v.made,v.xfg),4),"vs 2P/3P average only",round(log_loss(v.made,v.three.map(base)),4),"calibration",round(v.made.mean(),4),round(v.xfg.mean(),4))
def pad_size(made,att,minatt=30):
    """how many league-average attempts to add. Bigger when real skill gaps are small compared with luck."""
    k=att>=minatt; mk,n=made[k],att[k]; mu=mk.sum()/n.sum(); r=mk/n; var=np.average((r-mu)**2,weights=n)-mu*(1-mu)*len(n)/n.sum(); return mu,mu*(1-mu)/max(var,1e-6)-1
S26=s[s.season==2026]; pads={}
for n,q in (("3P%",S26[S26.three==1]),("rim FG%",S26[S26.rim==1])):
    g=q.groupby("athlete_id_1").made.agg(["sum","size"]); pads[n]=pad_size(g["sum"],g["size"])
ft=p[p.is_free_throw]; g=ft[ft.season==2026].groupby("athlete_id_1").scoring_play.agg(["sum","size"]); pads["FT%"]=pad_size(g["sum"],g["size"]); print("league average, padding attempts:",{k:(round(a,3),round(b)) for k,(a,b) in pads.items()})
z=S26.assign(o=S26.pts-S26.xpts).groupby("athlete_id_1").o.agg(["mean","var","size"]); z=z[z["size"]>=50]; nv=np.average(z["var"],weights=z["size"]); tv=np.average(z["mean"]**2,weights=z["size"])-nv*len(z)/z["size"].sum(); padSM=nv/tv; print("shot making padding (shots):",round(padSM))
# ---------- 3. what happened while each player was on the floor ----------
r=R[(R.season==SE)&R.off_d1&R.def_d1].copy(); r["key"]=np.arange(len(r)); cols=["poss","fga","fta","tov","orb","miss","rim"]
on=r[["off"]+cols].explode("off").groupby("off")[cols].sum(); dn=r[["def"]+cols].explode("def").groupby("def")[cols].sum()
games=set(r.game_id); b=cur[cur.game_id.isin(games)]; bx=b.groupby("athlete_id")[["fga","fta","tov","ast","orb","drb","stl","blk","pf","pts","min","tpa","tpm","ftm"]].sum()
sv=v[v.game_id.isin(games)]; sh=sv.groupby("athlete_id_1").agg(shots=("made","size"),xp=("xpts","sum"),pt=("pts","sum"),rimA=("rim","sum"),rimM=("made",lambda q:q[sv.loc[q.index,"rim"]==1].sum()))
sv=sv.assign(asd=sv.athlete_id_2.notna()&(sv.made==1)); un=sv[sv.made==1].groupby("athlete_id_1").asd.mean()
a=sv[sv.asd]; hv=a[(a.rim==1)|(a.three==1)].groupby("athlete_id_2").size(); ap=a.groupby("athlete_id_2").pts.sum()
bp=p[(p.season==SE)&p.game_id.isin(games)&p.turnover_type_std.isin(["bad_pass","out_of_bounds_bad_pass"])].groupby("athlete_id_1").size()
T=pd.DataFrame(index=bx.index[bx["min"]>0]); q=lambda x:x.reindex(T.index); nz=lambda x:q(x).fillna(0); PO,PD=nz(on.poss),nz(dn.poss)
T["poss"]=(PO+PD)/2; T["mpg"]=q(bx["min"])/q(b.groupby("athlete_id").game_id.nunique())
T["O_impact"]=q(im.O);T["D_impact"]=q(im.D);T["impact"]=q(im.net)
T["usage"]=100*(q(bx.fga)+.44*q(bx.fta)+q(bx.tov))/(q(on.fga)+.44*q(on.fta)+q(on.tov))
T["self_created"]=100*(1-q(un)); T["shot_quality"]=100*q(sh.xp/sh.shots); T["shot_making"]=100*(nz(sh.pt)-nz(sh.xp))/(nz(sh.shots)+padSM)
steady=lambda m,n,k:100*(nz(m)+pads[k][0]*pads[k][1])/(nz(n)+pads[k][1])
T["steady_3P"]=steady(bx.tpm,bx.tpa,"3P%"); T["3PA_per75"]=75*q(bx.tpa)/PO; T["steady_FT"]=steady(bx.ftm,bx.fta,"FT%")
T["rim_per75"]=75*nz(sh.rimA)/PO; T["steady_rim"]=steady(sh.rimM,sh.rimA,"rim FG%"); T["FTA_per75"]=75*q(bx.fta)/PO
T["assist_pts_per75"]=75*nz(ap)/PO; T["high_value_ast_per75"]=75*nz(hv)/PO; T["bad_pass_per_ast"]=nz(bp)/q(bx.ast).clip(lower=1)
T["orb_pct"]=100*q(bx.orb)/q(on.miss); T["drb_pct"]=100*q(bx.drb)/q(dn.miss); T["stl_per75"]=75*q(bx.stl)/PD; T["blk_per75"]=75*q(bx.blk)/PD; T["pf_per75"]=75*q(bx.pf)/PD
# adjusted team effects: same ridge machinery, different target
ok=(R.season==SE).values&(R.fga>0).values; rr=rapm.fit(data,ok,SE,1500,y=(100*R.rim/R.fga.clip(lower=1)).values,w=R.fga.clip(lower=1).values.astype(float)); T["rim_deterrence"]=q(rr.D)
tt=rapm.fit(data,(R.season==SE).values,SE,1500,y=(100*R.tov/R.poss).values); T["forced_tov"]=-q(tt.D)   # D means "lowers the opponent number", so flip it
# context: how good were her teammates and opponents?
n=im.net; oa=np.array(r.off.tolist()); da=np.array(r["def"].tolist()); vo=n.reindex(oa.ravel()).values.reshape(oa.shape); vd=n.reindex(da.ravel()).values.reshape(da.shape)
e=pd.DataFrame(dict(id=oa.ravel(),w=np.repeat(r.poss.values,5),tm=((vo.sum(1,keepdims=True)-vo)/4).ravel(),op=np.repeat(vd.mean(1),5))); g=e.assign(tm=e.tm*e.w,op=e.op*e.w).groupby("id")[["tm","op","w"]].sum(); T["teammates"]=q(g.tm/g.w); T["opponents"]=q(g.op/g.w)
inf=cur.sort_values("date").groupby("athlete_id")[["athlete_display_name","team_id","team_location","athlete_position_abbreviation"]].last(); T=inf.join(T,how="right").rename(columns={"athlete_display_name":"player","team_location":"team","athlete_position_abbreviation":"pos"})
T=T[T.team_id.isin(set(r.off_id))]; Q=T[T.poss>=300]; num=[c for c in T.columns[4:] if c not in("poss","mpg")]
low={"bad_pass_per_ast","pf_per75"}; pc=(Q[num].rank(pct=True)*100); 
for c in low: pc[c]=100-pc[c]
T=T.join(pc.round(0).add_suffix("_pct")); M=T[T.team_id==130].index; T.loc[M,"impact_sd"]=spread([i for i in M if i in im.index])
T.index=T.index.astype(int); T.sort_values("impact",ascending=False).round(3).to_csv("data/player_stats_2026_27.csv",index_label="athlete_id")
t=team.join(inf.groupby("team_id").team_location.first()); t=t[t.index!=-1]; t=t[t.index.isin(set(r.off_id))].sort_values("net",ascending=False); t["rank"]=range(1,len(t)+1); t.round(2).to_csv("data/team_ratings.csv"); im.to_parquet("data/impact.parquet")
if __name__=="__main__":
    pd.set_option("display.width",250,"display.max_columns",60); print(t.head(12).to_string()); print("hca",2*im.attrs["hca"],"qualified",len(Q))
    print(T[T.poss>=300].sort_values("impact",ascending=False)[["player","team","pos","poss","O_impact","D_impact","impact"]].head(15).round(1).to_string())
    print(T.loc[M].sort_values("impact",ascending=False).drop(columns=[c for c in T if c.endswith("_pct") and c[:-4] in num]+["team","team_id"]).round(1).T.to_string())
