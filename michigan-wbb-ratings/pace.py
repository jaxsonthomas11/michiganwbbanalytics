"""Game pace. The same edge per possession is worth more points when there are more possessions.
Expected possessions = average + home team's pace effect + away team's pace effect, fit to box scores before the cutoff
(last season counts a quarter as much). The margin is scaled by expected possessions / the average Division I game."""
import numpy as np, pandas as pd, scipy.sparse as sp
_TB=None
def _box():
    global _TB
    if _TB is None:
        c={"field_goals_attempted":"fga","offensive_rebounds":"orb","total_turnovers":"tov","free_throws_attempted":"fta"}
        b=pd.concat([pd.read_parquet(f"data/team_box_{y}.parquet") for y in (2025,2026,2027)]).drop_duplicates(["game_id","team_id"]).rename(columns=c)
        for k in c.values(): b[k]=pd.to_numeric(b[k],errors="coerce")
        b["date"]=pd.to_datetime(b.game_date); b=b[(b.fga>20)&b.tov.notna()]; b["p"]=b.fga-b.orb+b.tov+.44*b.fta
        g=b.merge(b[["game_id","team_id","p"]],left_on=["game_id","opponent_team_id"],right_on=["game_id","team_id"],suffixes=("","_o"))
        g["poss"]=(g.p+g.p_o)/2; _TB=g[(g.poss>40)&(g.team_id<g.opponent_team_id)][["game_id","season","date","team_id","opponent_team_id","poss"]]
    return _TB
def fit(cut,season,lam=2.,decay=.25):
    """each team's pace effect, the average D1 game, and the overall average, from games before `cut`"""
    b=_box(); b=b[(b.date<cut)&(b.season<=season)&(b.season>=season-1)]; n=len(b); ids=np.unique(np.r_[b.team_id,b.opponent_team_id]); m=len(ids); r=np.arange(n)
    X=sp.csr_matrix((np.ones(3*n),(np.r_[r,r,r],np.r_[np.searchsorted(ids,b.team_id),np.searchsorted(ids,b.opponent_team_id),np.full(n,m)])),shape=(n,m+1)); w=decay**(season-b.season.values)
    s=np.linalg.solve((X.T.multiply(w)@X).toarray()+np.diag(np.r_[np.full(m,lam),1e-6]),X.T@(w*b.poss.values)); e=pd.Series(s[:m],ids)
    # centre on Division I pairings already played this season (a team with at least half the median game count), so the average game is not rescaled
    q=b[b.season==season]; k=pd.concat([q.team_id,q.opponent_team_id]).value_counts(); d1=k.index[k>=.5*k[k>=3].median()] if (k>=3).any() else k.index
    q=q[q.team_id.isin(d1)&q.opponent_team_id.isin(d1)]; return e,s[m]+(e.reindex(q.team_id).values+e.reindex(q.opponent_team_id).values).mean(),s[m]
class Pace:
    def __init__(s,cut,season): s.e,s.mu,s.lg=fit(cut,season); s.avg=(s.mu-s.lg)/2
    def possessions(s,h,a): return s.lg+s.e.get(h,s.avg)+s.e.get(a,s.avg)
    def factor(s,h,a): return s.possessions(h,a)/s.mu
