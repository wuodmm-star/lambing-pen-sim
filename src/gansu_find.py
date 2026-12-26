"""crops most like the lambs marked so far: gansu_find.py <out list> <how many> (labels in data/real/gansu/lamb_yes.txt / lamb_no.txt)"""
import sys,re,numpy as np
z=np.load("data/real/gansu/crops.npz"); F,B,X=z["F"],z["B"],z["X"].astype(np.float64); R=lambda n:[int(x) for x in open("data/real/gansu/"+n).read().split()]
Y,N=R("lamb_yes.txt"),R("lamb_no.txt"); mine=B[:,5]<=1; own=np.where(~mine)[0]; g=np.random.default_rng(0)
A=np.r_[Y,N,g.choice(own,1200,False)]; y=np.r_[np.ones(len(Y)),np.zeros(len(N)+1200)]; w=np.r_[np.full(len(Y),600/len(Y)),np.full(len(N),600/max(1,len(N))),np.full(1200,.5)]
mu=X.mean(0); Z=(X-mu)*8; W=np.zeros(Z.shape[1]); b=0.; Q=Z[A]
for _ in range(400): p=1/(1+np.exp(-(Q@W+b))); G=Q.T@((p-y)*w)/w.sum()+2e-3*W; W-=2.*G; b-=2.*((p-y)*w).sum()/w.sum()
s=1/(1+np.exp(-(Z@W+b))); np.save("data/real/gansu/p_lamb.npy",s); s2=s.copy(); s2[~mine]=-1; s2[[("/test/" in f) for f in F]]=-1; done=set(Y)|set(N); seen=set(); O=[]
key=lambda i:(re.sub(r"_\d+\.jpg$","",str(F[i])),round(B[i,1]/90),round(B[i,2]/90))
for i in done: seen.add(key(i))
for i in np.argsort(-s2):
    if s2[i]<0 or len(O)>=int(sys.argv[2]): break
    if key(i) in seen: continue
    seen.add(key(i)); O.append(i)
open(sys.argv[1],"w").write(" ".join(map(str,O))); print("p of the last shown",s[O[-1]].round(3),"boxes above .5:",int((s2>.5).sum()))
