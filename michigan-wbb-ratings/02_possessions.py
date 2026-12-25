"""Step 2: clean the stints and count the shots taken in each one.

- Drops games whose lineups disagree with the box score, and stints without 5 a side.
- Saves every three and free throw so the model can build "luck-adjusted" points: a three counts as 3 x the shooter's own steadied 3P%
  and a free throw as her own steadied FT%, whether or not that one went in.
  The percentages are computed later, from games before the cutoff only.
Output: data/rows.parquet, one row per stint per offense.
"""
import numpy as np, pandas as pd
YR=(2025,2026,2027)

def load():
    S=pd.read_parquet("data/stints_raw.parquet"); Q=pd.read_parquet("data/quality.parquet"); M=pd.read_parquet("data/calc_minutes.parquet")
    B=pd.concat([pd.read_parquet(f"data/player_box_{y}.parquet",columns=["game_id","athlete_id","minutes"]) for y in YR])
    B["minutes"]=pd.to_numeric(B.minutes,errors="coerce")
    m=B.merge(M,on=["game_id","athlete_id"]); err=(m.minutes-m.calc_min).abs().groupby(m.game_id).max()
    good=set(err[err<=3].index)&set(Q[(Q.bad=="")&(Q.off_floor/Q.acts<=.03)].game_id)
    print("games kept",len(good),"of",len(Q))
    return S[S.game_id.isin(good)&S.ok]

def main():
    S=load(); P=pd.read_parquet("data/poss_stint.parquet"); ev=[]
    for y in YR:
        p=pd.read_parquet(f"data/play_by_play_{y}.parquet",columns=["game_id","season","game_date","possession_number","type_text","text","athlete_id_1","points_attempted","is_field_goal","is_free_throw","scoring_play","shot_family","coordinate_x","coordinate_y","is_turnover","is_offensive_rebound"])
        ev.append(p[p.game_id.isin(S.game_id.unique())])
    p=pd.concat(ev); fg=p.is_field_goal.fillna(False).astype(bool); ft=p.is_free_throw.fillna(False).astype(bool); mk=p.scoring_play.fillna(False).astype(bool)
    d=np.hypot(41.75-p.coordinate_x.abs(),p.coordinate_y)
    three=p.text.str.contains("three point",case=False,na=False)|(p.points_attempted==3)   # 2024-25 labels threes only in the text
    p["t3"]=(fg&three).astype(int); p["m3"]=(p.t3==1)&mk; p["fta"]=ft.astype(int); p["ftm"]=ft&mk
    p["rim"]=(fg&(p.t3==0)&((d<=4)|p.shot_family.isin(["layup","dunk","tip"]))).astype(int); p["fga"]=fg.astype(int)
    p["tov"]=p.type_text.eq("Lost Ball Turnover").astype(int); p["orb"]=p.type_text.eq("Offensive Rebound").astype(int)
    p["miss"]=(fg&~mk).astype(int)
    q=p[(p.t3==1)|(p.fta==1)].merge(P,on=["game_id","possession_number"])
    q=q.rename(columns={"athlete_id_1":"shooter"})[["game_id","stint","off_id","season","shooter","t3","m3","fta","ftm"]]
    q.groupby(["game_id","stint","off_id","season","shooter"]).sum().reset_index().to_parquet("data/shooting.parquet")
    g=p.merge(P,on=["game_id","possession_number"]).groupby(["game_id","stint","off_id"])[["t3","fga","rim","fta","tov","orb","miss"]].sum().reset_index()
    R=[]
    for o,q in (("home","away"),("away","home")):
        k=o[0]; r=S[["game_id","season","date","stint","sec","garbage","home_id","away_id"]].copy()
        r["off_id"]=S[f"{o}_id"]; r["def_id"]=S[f"{q}_id"]; r["off"]=S[o]; r["def"]=S[q]; r["poss"]=S[f"poss_{k}"]; r["pts"]=S[f"pts_{k}"]; r["is_home"]=1 if o=="home" else -1; R.append(r)
    R=pd.concat(R); R=R[R.poss>0].merge(g,on=["game_id","stint","off_id"],how="left").fillna({c:0 for c in ["t3","fga","rim","fta","tov","orb","miss"]})
    N=pd.concat([pd.read_parquet(f"data/wbb_schedule_{y}.parquet",columns=["game_id","neutral_site"]) for y in YR]).drop_duplicates("game_id")
    N["game_id"]=N.game_id.astype(int); R=R.merge(N,on="game_id",how="left"); R["hca"]=np.where(R.neutral_site.fillna(False).astype(bool),0,R.is_home)
    # Division I teams play many games in this data; one-off opponents (D2, D3, NAIA) do not
    c=R.groupby(["season","off_id"]).game_id.nunique(); n=c.reset_index(name="n"); cut={2025:4,2026:15,2027:5}
    d1={(r.season,r.off_id) for r in n.itertuples() if r.n>=cut[r.season]}
    print({y:sum(1 for k in d1 if k[0]==y) for y in YR},"teams counted as D1")
    R["off_d1"]=[(s,t) in d1 for s,t in zip(R.season,R.off_id)]; R["def_d1"]=[(s,t) in d1 for s,t in zip(R.season,R.def_id)]
    R["date"]=pd.to_datetime(R.date); R.to_parquet("data/rows.parquet"); print(len(R),"rows; pts/100",100*R.pts.sum()/R.poss.sum())
if __name__=="__main__": main()
