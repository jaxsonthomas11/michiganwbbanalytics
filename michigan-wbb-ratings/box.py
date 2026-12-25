"""Box score starting guess, the idea behind LEBRON's box component, refit on women's college data."""
import numpy as np, pandas as pd
RAW={"three_point_field_goals_made":"tpm","three_point_field_goals_attempted":"tpa","field_goals_made":"fgm","field_goals_attempted":"fga","free_throws_made":"ftm","free_throws_attempted":"fta","offensive_rebounds":"orb","defensive_rebounds":"drb","assists":"ast","steals":"stl","blocks":"blk","turnovers":"tov","fouls":"pf","points":"pts","minutes":"min"}
F=["tpm","tpmiss","twom","twomiss","ftm","ftmiss","orb","drb","ast","stl","blk","tov","pf","teamO","teamD"]
def loadbox():
    b=pd.concat([pd.read_parquet(f"data/player_box_{y}.parquet") for y in (2025,2026,2027)]).rename(columns=RAW)
    b=b[["game_id","season","game_date","athlete_id","athlete_display_name","team_id","team_location","opponent_team_id","athlete_position_abbreviation"]+list(RAW.values())]
    for c in RAW.values(): b[c]=pd.to_numeric(b[c],errors="coerce").fillna(0)
    b["date"]=pd.to_datetime(b.game_date); return b
def features(b,team,pace=71.0,pad=250):
    """per-100-possession rates, padded with `pad` possessions of league-average play"""
    c=[v for v in RAW.values()]; g=b.groupby("athlete_id")[c].sum(); g["poss"]=g["min"]/40*pace
    g["tpmiss"]=g.tpa-g.tpm; g["twom"]=g.fgm-g.tpm; g["twomiss"]=(g.fga-g.tpa)-g.twom; g["ftmiss"]=g.fta-g.ftm
    f=F[:-2]; lg=g[f].sum()/g.poss.sum(); X=(g[f]+pad*lg).div(g.poss+pad,axis=0)*100
    t=b.sort_values("date").groupby("athlete_id").team_id.last(); X["teamO"]=t.map(team.O).fillna(0)/5; X["teamD"]=t.map(team.D).fillna(0)/5
    X["poss"]=g.poss; return X
def learn(X,rapm,minposs=400,l2=30.):
    j=X.join(rapm[["O","D"]],how="inner"); j=j[j.poss>=minposs]; Z=j[F]; mu,sd=Z.mean(),Z.std(); A=((Z-mu)/sd).values; w=np.sqrt(j.poss.values/j.poss.mean()); W={}
    for k in "OD":
        y=j[k].values; ym=np.average(y,weights=w**2); W[k]=(np.linalg.solve((A*w[:,None]**2).T@A+l2*np.eye(len(F)),(A*w[:,None]**2).T@(y-ym)),ym)
    return dict(mu=mu,sd=sd,W=W)
def predict(X,m):
    A=((X[F]-m["mu"])/m["sd"]).values; return pd.DataFrame({k:A@m["W"][k][0]+m["W"][k][1] for k in "OD"},index=X.index)
