import numpy as np, scipy.sparse as sp
def prep(y, p):
    """Sort once; return group index (descending unique scores) for weighted AP with ties."""
    order=np.argsort(-p.astype(np.float64),kind="mergesort")
    ps=p[order]; newg=np.r_[True, ps[1:]!=ps[:-1]]; g=np.cumsum(newg)-1
    grp=np.empty(len(p),int); grp[order]=g
    K=g[-1]+1
    G=sp.csr_matrix((np.ones(len(p)),(np.arange(len(p)),grp)),shape=(len(p),K))
    return G
def wap(W, y, G):
    """Weighted AP (sklearn definition) for each row of weight matrix W (B x N)."""
    tp=np.asarray((W*y) @ G); fp=np.asarray((W*(1-y)) @ G)
    ctp=np.cumsum(tp,1); cfp=np.cumsum(fp,1); P=ctp.sum(1)[:,None] if False else ctp[:,-1:]
    prec=np.divide(ctp,ctp+cfp,out=np.zeros_like(ctp),where=(ctp+cfp)>0)
    rec=np.divide(ctp,P,out=np.zeros_like(ctp),where=P>0)
    drec=np.diff(np.c_[np.zeros(len(W)),rec],axis=1)
    return (drec*prec).sum(1)
