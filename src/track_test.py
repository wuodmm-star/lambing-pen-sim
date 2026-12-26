"""only the numbers: does every ewe keep hers? python src/track_test.py <pen> <pictures per second> <minutes> <hidden share> [ideal]  (positions between the simulated seconds are interpolated)"""
import sys,json,math,time,numpy as np; sys.path.insert(0,"src"); import pen_sim as P; from herd import Herd; F=P.FI
f,fps,mins,hid=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]); ideal=len(sys.argv)>5; z=np.load(f,allow_pickle=True); S=z["S"]; m=json.loads(str(z["meta"])); E=np.where(~np.array(m["is_lamb"],bool))[0]; n=len(E); g=np.random.default_rng(5)
SB=.05     # slow error that differs between neighbours; the part they share does not matter for telling them apart
X=S[:,E,:2].astype(float); pa=S[:,E,F["pa"]].astype(int); C=np.where(np.isin(pa,list(P.FLAT)),2,np.where(np.isin(pa,list(P.DOWN)),1,0)); W=Herd(n); dt=1/fps; BI=g.normal(0,SB,(n,2)); rho=math.exp(-dt/60); H=np.zeros(n,bool); own=np.arange(n); sw=[]; t0=time.time(); N=int(mins*60*fps); tm=0; look=[]
for k in range(N):
    t=k*dt; a=int(t); q=t-a; x=X[a]*(1-q)+X[min(a+1,len(X)-1)]*q; BI=rho*BI+g.normal(0,SB*math.sqrt(1-rho**2),(n,2)); fl=g.random(n)<dt/60.; H[fl]=g.random(fl.sum())<hid
    if k==0: H[:]=False
    I=np.where(~H&((g.random(n)>.05) if not ideal and k else True))[0]; o=x[I]+(0 if ideal else BI[I]+g.normal(0,.03,(len(I),2))); c=C[a][I].copy(); h=S[a,E[I],F["hd"]].astype(float)+(0 if ideal else g.normal(0,.3,len(I))+math.pi*(g.random(len(I))<.03))
    if not ideal: r=g.random(len(I))<.05; c[r]=np.clip(c[r]+g.choice([-1,1],r.sum()),0,2)
    W.now_true=I; T=[(o[j,0],o[j,1],int(c[j]),int(I[j]),float(h[j])) for j in range(len(I))]; u=time.time(); W.step(t,T,[],[]); tm+=time.time()-u        # field 4 carries the real name, only read below
    for e in W.E:
        if e.last==t:
            w=e.now[3] if hasattr(e,"now") else own[e.no-1]
            if w!=own[e.no-1]: sw.append(t); own[e.no-1]=w; look.append((round(t,1),e.no,int(w),int(C[a][w])))
    if k==0: first=own.copy()
print(f"{f[-8:-4]} {fps:g} per s, {mins:g} min, hidden {hid:.1%}{' ideal' if ideal else ''}: right number {np.mean(own==np.arange(n)):.0%} of {n}, swaps {len(sw)}, {1000*tm/N:.1f} ms per step",look[:6] if ideal else "")
