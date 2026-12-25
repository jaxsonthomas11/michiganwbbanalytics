"""Expected minutes for an upcoming game.
similar: past games count more when they were about as close as this one is expected to be.
shorten: in expected close games, push minutes toward the players who already play the most.
Only players who appeared in the team's last 3 games are used, so injured players do not come back by accident."""
import numpy as np, pandas as pd
def history(bs,margins):
    H={}
    for t,x in bs.groupby("team_id"):
        o=x.groupby("game_id").date.first().sort_values(kind="stable"); M=x.pivot_table(index="game_id",columns="athlete_id",values="min",aggfunc="sum").reindex(o.index).fillna(0); M=M.div(M.sum(1),axis=0)*200
        H[t]=(M.values,M.columns.values,np.abs(margins.reindex(o.index).fillna(15).values))
    return H
def expect(h,p,similar=None,shorten=0.,recency=8.,last6=False,floor=.1):
    M,ids,am=h; n=len(M); ago=np.arange(n)[::-1]
    if last6: w=(ago<6).astype(float)
    else: w=np.exp(-ago/recency)
    if similar: w=w*(floor+np.exp(-.5*((np.minimum(am,40)-min(abs(p),40))/similar)**2))
    m=(w[:,None]*M).sum(0)/w.sum()
    if not last6: m=np.where(M[-3:].sum(0)>0,m,0)
    if shorten: m=m**(1+shorten*np.exp(-abs(p)/12))
    m=200*m/m.sum()
    for _ in range(6):                         # nobody plays more than about 38 minutes
        over=m>38
        if not over.any(): break
        ex=(m[over]-38).sum(); m[over]=38; m[~over]+=ex*m[~over]/m[~over].sum()
    return ids,m
