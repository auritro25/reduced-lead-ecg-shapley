import pandas as pd, numpy as np, math, os
RES=os.environ.get("V8_OUT","/home/claude/v8/results")
B8=["I","II","V1","V2","V3","V4","V5","V6"]; n=8
D={733534002:"CLBBB",713427006:"CRBBB",270492004:"IAVB",426783006:"NSR",284470004:"PAC"}
EXCL={("NSR","cpsc_extra"),("CLBBB","cpsc_extra")}
ex=pd.read_csv(os.environ.get("EX_CSV","/home/claude/ex/ex.csv")); ex["dx"]=ex.class_code.map(D); ex=ex[ex.dx.notna()]
ex["code"]=ex.lead_names.map(lambda s: sum(1<<b for b,x in enumerate(B8) if x in set(s.split(","))))
w={k:math.factorial(k)*math.factorial(n-k-1)/math.factorial(n) for k in range(n)}; pc=[bin(c).count("1") for c in range(256)]
M=np.zeros((8,256))
for i in range(8):
    for S in range(256):
        if S>>i&1: continue
        M[i,S|1<<i]+=w[pc[S]]; M[i,S]-=w[pc[S]]
rows=[]
for dx in ["CRBBB","CLBBB","IAVB","NSR","PAC"]:
    ph=[]
    for f,g in ex[ex.dx==dx].groupby("fold"):
        if (dx,f) in EXCL: continue
        u=np.zeros(256); u[g.code.values]=g.auroc.values; u[0]=0.5; ph.append(u@M.T)
    p=np.mean(ph,0)
    for i,l in enumerate(B8): rows.append(dict(dx=dx,lead=l,shapley_auroc=p[i],share=p[i]/p.sum()))
pd.DataFrame(rows).to_csv(f"{RES}/S_auroc_shapley.csv",index=False)
# Supplementary Data 2: AUPRC/AUROC of all 255 subsets, five diagnoses, six sources (ERM seed 42)
sd=ex[["fold","dx","lead_names","lead_count","positives","n_records","prevalence","auprc","auroc"]].sort_values(["dx","fold","lead_count","lead_names"])
sd.to_csv(f"{RES}/SupplementaryData2_exhaustive255_auprc.csv",index=False)
print(pd.DataFrame(rows).pivot(index="lead",columns="dx",values="share").round(3).loc[B8]); print(len(sd))
