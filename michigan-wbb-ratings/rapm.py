"""The model: weighted ridge regression that shrinks toward a starting guess (a "prior").

Each row is one stint of one team's offense:
    points per 100 = average + sum(5 offense players' O) - sum(5 defenders' D) + home edge
Weight = possessions. Penalty = lam * (rating - prior)^2, so players with little data stay near the prior.
"""
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.sparse.linalg import cg
NON=-1                                 # one shared "player" for every non-Division I opponent
PAD3,PADF=120,40                       # league-average attempts added before trusting a player's 3P% / FT%

class Data:
    def __init__(s,R,shots):
        s.R=R=R.sort_values(["date","game_id","stint","off_id"]).reset_index(drop=True)
        s.poss=R.poss.values.astype(float); s.pts=R.pts.values.astype(float); s.season=R.season.values; s.date=R.date.values
        s.P=s._design(np.where(R.off_d1.values[:,None],np.array(R.off.tolist()),NON),np.where(R.def_d1.values[:,None],np.array(R["def"].tolist()),NON))
        s.T=s._design(np.where(R.off_d1.values[:,None],R.off_id.values[:,None],NON),np.where(R.def_d1.values[:,None],R.def_id.values[:,None],NON))
        k=pd.MultiIndex.from_frame(R[["game_id","stint","off_id"]]); s.sh=shots.copy()
        s.sh["row"]=k.get_indexer(pd.MultiIndex.from_frame(shots[["game_id","stint","off_id"]])); s.sh=s.sh[s.sh.row>=0]
    def _design(s,O,D):
        n,k=O.shape; ids=np.unique(np.r_[O.ravel(),D.ravel()]); m=len(ids); r=np.repeat(np.arange(n),k)
        X=sp.csr_matrix((np.r_[np.ones(n*k),-np.ones(n*k)],(np.r_[r,r],np.r_[np.searchsorted(ids,O.ravel()),m+np.searchsorted(ids,D.ravel())])),shape=(n,2*m))
        return sp.hstack([X,sp.csr_matrix(np.c_[np.ones(n),s.R.hca.values.astype(float)])]).tocsr(),pd.Index(ids)
    def luck(s,rows):
        """points to add per row so threes and free throws count at each shooter's steadied rate (uses only `rows`)"""
        q=s.sh[rows[s.sh.row.values]]; a=q.groupby(["season","shooter"])[["t3","m3","fta","ftm"]].sum(); L=a.groupby("season").sum(); y=a.index.get_level_values(0)
        a["x3"]=(a.m3+PAD3*(L.m3/L.t3).reindex(y).values)/(a.t3+PAD3); a["xf"]=(a.ftm+PADF*(L.ftm/L.fta).reindex(y).values)/(a.fta+PADF)
        x=a[["x3","xf"]].reindex(pd.MultiIndex.from_frame(q[["season","shooter"]])).values
        return np.bincount(q.row,3*(q.t3*x[:,0]-q.m3)+q.fta*x[:,1]-q.ftm,minlength=len(s.R))

def ridge(X,y,w,pen,prior):
    """minimise  sum w (y - Xb)^2  +  sum pen (b - prior)^2"""
    r=y-X@prior; XtW=X.T.multiply(w).tocsr(); A=(XtW@X).tocsr()+sp.diags(pen)
    d,info=cg(A,XtW@r,rtol=1e-6,maxiter=4000,M=sp.diags(1/A.diagonal())); assert info==0
    return prior+d

def strength_weight(data,rows,team,k,how):
    """extra weight for games against good teams. k=0 means none; averages 1 so lam keeps its meaning.
    how='both': average strength of the two teams. how='weaker': strength of the weaker team, so blowouts of weak teams fade."""
    n=team.net.clip(lower=team.net.quantile(.02)); sd=n[n.index!=NON].std(); f=float(n.min())
    a=data.R.off_id.map(n).where(data.R.off_d1,f).fillna(f).values; b=data.R.def_id.map(n).where(data.R.def_d1,f).fillna(f).values
    z=((a+b)/2 if how=='both' else np.minimum(a,b))/sd; m=np.exp(k*np.clip(z,-3,3)); return m/np.average(m[rows],weights=data.poss[rows])

def fit(data,rows,season,lam,by="player",decay=.5,prior=None,luck=True,y=None,w=None,mult=None):
    X,ids=data.P if by=="player" else data.T; m=len(ids); X=X[rows]
    poss=data.poss[rows] if w is None else w[rows]; wt=poss*decay**(season-data.season[rows])*(1 if mult is None else mult[rows])
    if y is None: yy=100*(data.pts+(data.luck(rows) if luck else 0))[rows]/poss
    else: yy=y[rows]
    b0=np.zeros(2*m+2); b0[-2]=np.average(yy,weights=wt); pen=np.r_[np.full(2*m,float(lam)),1e-3,1e-3]
    if prior is not None: q=prior.reindex(ids); b0[:m]=q.O.fillna(0); b0[m:2*m]=q.D.fillna(0)
    i=np.where(ids==NON)[0]; pen[i]=pen[m+i]=1.0       # plenty of data on the pooled non-D1 player: let it speak
    b=ridge(X,yy,wt,pen,b0); out=pd.DataFrame(dict(O=b[:m],D=b[m:2*m]),index=ids)
    c=data.season[rows]==season; out["poss"]=np.asarray(X[c][:,:m].T@data.poss[rows][c]).ravel()
    out["net"]=out.O+out.D; out.attrs.update(mu=float(b[-2]),hca=float(b[-1])); return out
