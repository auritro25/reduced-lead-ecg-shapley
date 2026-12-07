import sys, numpy as np, pandas as pd, math, time, itertools
sys.path.insert(0,"/home/claude/work"); from boot_ap import prep, wap
B=int(sys.argv[2]); fold=sys.argv[1]; SEED=int(sys.argv[3]); rng=np.random.default_rng(20261119)
D={4:None}
base=f"/home/claude/pz/erm/holdout_{fold}/seed_{SEED}"
z=np.load(base+"/y_true.npz"); Y=z["y_true"]; ci=list(z["class_index"])
man=pd.read_csv(f"/home/claude/up/core72_code_audit/lodo/holdout_{fold}.csv",dtype=str,usecols=["record_id","patient_id","split"])
man=man[man.split=="test"]; assert len(man)==len(Y), (len(man),len(Y))
pid=pd.factorize(man["patient_id"].values)[0]; npat=pid.max()+1
P=np.stack([np.load(f"{base}/probs/b{c:03d}.npz")["p"] for c in range(1,256)])  # 255 x N x 5
V=np.zeros((len(ci),B+1,256)); t=time.time()
for start in range(0,B+1,250):
    nb=min(250,B+1-start)
    cnt=np.vstack([np.ones(npat)] if start==0 else [])[:0] if False else None
    C=rng.multinomial(npat,np.full(npat,1/npat),size=nb).astype(np.float32)
    if start==0: C[0]=1.0           # row 0 = original sample
    W=C[:,pid]
    for j,c in enumerate(ci):
        y=Y[:,c].astype(np.float32)
        V[j,start:start+nb,0]=(W@y)/W.sum(1)
        for m in range(255):
            V[j,start:start+nb,m+1]=wap(W,y,prep(Y[:,c],P[m,:,j]))
    print(fold,"bootstrap rows",start+nb,f"{time.time()-t:.0f}s",flush=True)
np.savez_compressed(f"/home/claude/ex/boot_{fold}_s{SEED}.npz",V=V,class_index=np.array(ci),npat=npat,n=len(pid))
