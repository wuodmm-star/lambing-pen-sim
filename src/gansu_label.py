"""all sheep in the Gansu pictures -> class: 0 ewe up, 1 ewe lying, 2 flat, 3 lamb, -1 unsure (painted over before training) : data/real/gansu/labels.json, plus honest check by leaving clips out"""
import json,re,numpy as np
z=np.load("data/real/gansu/crops.npz"); F,B,X=z["F"],z["B"],z["X"].astype(np.float64); D="data/real/gansu/"; R=lambda n:[int(x) for x in open(D+n).read().split()]
Y,N,U=R("lamb_yes.txt"),R("lamb_no.txt"),set(R("lamb_unsure.txt")); U-=set(Y)|set(N); clip=np.array([re.sub(r"_\d+\.jpg$","",f) for f in F]); kind=B[:,5].astype(int); mu=X.mean(0); Z=(X-mu)*8
def fit(A,y,w=None,n=500,l2=2e-3):
    y=np.asarray(y,float); w=np.where(y>0,.5/max(1,y.sum()),.5/max(1,(1-y).sum())) if w is None else w; W=np.zeros(Z.shape[1]); b=0.; Q=Z[A]
    for _ in range(n): p=1/(1+np.exp(-(Q@W+b))); W-=2.*(Q.T@((p-y)*w)+l2*W); b-=2.*((p-y)*w).sum()
    return lambda I:1/(1+np.exp(-(Z[I]@W+b)))
own=np.where(kind>1)[0]; g=np.random.default_rng(0); add=g.choice(own,1500,False); A=np.r_[Y,N,add]; y=np.r_[np.ones(len(Y)),np.zeros(len(N)+len(add))]
fold=np.array([hash(c)%5 for c in range(5000)]); cid={c:i for i,c in enumerate(sorted(set(clip)))}; fo=np.array([cid[c]%5 for c in clip]); q=np.zeros(len(A))
for k in range(5): m=fo[A]!=k; q[~m]=fit(A[m],y[m])(A[~m])
for t in(.3,.5,.7,.85): print("lamb, left-out clips: at",t,"found",round((q[y>0]>t).mean(),2),"of",len(Y),"| wrongly lamb",int((q[y==0]>t).sum()),"of",int((y==0).sum()))
pl=fit(A,y)(np.arange(len(F)))
up=np.where(np.isin(kind,(2,4,5)))[0]; ly=np.where(kind==3)[0]; A=np.r_[up,ly]; y=np.r_[np.zeros(len(up)),np.ones(len(ly))]; q=np.zeros(len(A))
for k in range(5): m=fo[A]!=k; q[~m]=fit(A[m],y[m])(A[~m])
print("lying, left-out clips: >.7 right",round((q[y>0]>.7).mean(),2),"of",len(ly),"| up <.3 right",round((q[y==0]<.3).mean(),2),"of",len(up)); pd=fit(A,y)(np.arange(len(F))); O={}
YS,NS=set(Y),set(N)
for i in range(len(F)):
    if kind[i]>1: c=0 if kind[i] in(2,4,5) else 1 if kind[i]==3 else (1 if pd[i]>.8 else 0 if pd[i]<.2 else -1)
    elif i in YS: c=3
    elif i in U: c=-1
    elif i not in NS and pl[i]>.8: c=3
    elif (i not in NS and pl[i]>.12) or B[i,0]<.35: c=-1
    else: c=1 if pd[i]>.8 else 0 if pd[i]<.2 else -1
    O.setdefault(str(F[i]),[]).append([int(kind[i]>1),c,*[round(float(v),1) for v in B[i,1:5]],i])
json.dump(O,open(D+"labels.json","w")); import collections
for s in("train","val","test"): print(s,collections.Counter(("marked " if q[0] else "")+{0:"up",1:"lying",3:"lamb",-1:"unsure"}[q[1]] for f,L in O.items() if f"/{s}/" in f for q in L),"pictures with lamb",sum(any(q[1]==3 for q in L) for f,L in O.items() if f"/{s}/" in f))
open("/tmp/claude-1000/s/503063987698/scratchpad/t3.txt","w").write(" ".join(str(q[6]) for f,L in O.items() if "/test/" in f for q in L if not q[0] and (q[1]==3 or pl[q[6]]>.12)))
