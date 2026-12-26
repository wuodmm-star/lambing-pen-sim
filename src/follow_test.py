"""Which way of following keeps the numbers? Old way (join.. herd.assign) and new way (follow.py) on exactly the same boxes.
python src/follow_test.py <views.npz> <old|new> <pictures per second> [minutes=15] [module=follow]"""
import sys,json,math,time,collections,importlib,numpy as np; sys.path.insert(0,"src")
f,way,fps=sys.argv[1],sys.argv[2],float(sys.argv[3]); o=dict(a.split("=") for a in sys.argv[4:]); z=np.load(f); D=z["D"].astype(float); C,F_,E,X,kind,n=z["C"],z["f"],z["E"],z["X"],z["kind"],int(z["n"]); f0=float(z["fps"]); sk=round(f0/fps); K=int(D[:,0].max())+1; cut=np.searchsorted(D[:,0],np.arange(K+1)); N=min(K,int(float(o.get("minutes",99))*60*f0)); KN=["white","black","goat"]
import pen_sim as P; from follow import HZ
start=[(X[0,i,0],X[0,i,1],2 if X[0,i,3] in P.FLAT else int(X[0,i,3] in P.DOWN),float(X[0,i,2])) for i in range(n)]; idx={int(e):i for i,e in enumerate(E)}; own=list(range(n)); pend={}; ev=[]; unseen=0; tm=0.
if way=="new": T=importlib.import_module(o.get("module","follow")).Follow(C,F_,start,**({'px':float(o['px'])*480/1280} if 'px' in o else {}))
else:
    from eyes import join; from herd import Herd; T=Herd(n); T.birth=lambda *a:None; T.lambs=lambda *a:None; T.step(0,[(x,y,c,None,h,i) for i,(x,y,c,h) in enumerate(start)],[],[])
    def floors(c,B):
        g=[]
        for k in(3,5): r=np.c_[(B[:,k]-240)/F_[c],-(B[:,k+1]-135)/F_[c],-np.ones(len(B))]@C[c][:,:3].T; q=(HZ[B[:,7].astype(int)]-C[c][2,3])/np.minimum(r[:,2],-.05); g.append(np.c_[C[c][0,3]+q*r[:,0],C[c][1,3]+q*r[:,1],q*np.hypot(r[:,0],r[:,1])])
        a,b=g; return [(int(B[j,2]),(a[j,0]+b[j,0])/2,(a[j,1]+b[j,1])/2,math.atan2(a[j,1]-b[j,1],a[j,0]-b[j,0]),int(B[j,7]),B[j,9],a[j,2],(.05+.03*a[j,2])*(1 if B[j,10] else 2),KN[int(B[j,8])]) for j in range(len(B))]
t0=time.time(); right=[]; moments=0
for k in range(sk,N,sk):
    t=k/f0; B=D[cut[k]:cut[k+1]]; V=[B[B[:,1]==c] for c in range(len(F_))]; now=[None]*n
    if way=="new":
        R=T.step(t,[v[:,[3,4,5,6,7,8,10]] for v in V]); votes=collections.defaultdict(collections.Counter)
        for v,r in zip(V,R):
            for j in np.where(r>=0)[0]: votes[int(r[j])][int(v[j,2])]+=1
        for i,c in votes.items(): now[i]=c.most_common(1)[0][0]
    else:
        G=join([floors(c,v) for c,v in enumerate(V)]); T.step(t,[(g[0],g[1],g[2],None,g[4],g[5],g[6],0) for g in G],[],[])
        for e in T.E:
            if e.last==t and hasattr(e,"now"): now[e.no-1]=e.now[5]
    at=(lambda i:T.S[i,:2]) if way=='new' else (lambda i:np.array([T.E[i].x,T.E[i].y])); moments+=1; unseen+=sum(q is None for q in now); s=X[int(t)]
    for i,q in enumerate(now):
        if q is None: continue
        b=idx[q]; c=own[i]
        if b==c or np.hypot(*(at(i)-s[c,:2]))<np.hypot(*(at(i)-s[b,:2])): pend.pop(i,None); continue      # the number still marks the right place
        p=pend.setdefault(i,dict(t=t,n=0,to=b));
        if p["to"]!=b: pend[i]=p=dict(t=t,n=0,to=b)
        p["n"]+=1
        if p["n"]>=2*fps: ev.append((round(p["t"],1),i,c,b,round(float(np.hypot(*(s[c,:2]-s[b,:2]))),2),P.POSES[int(s[c,3])],P.POSES[int(s[b,3])])); own[i]=b; pend.pop(i)
el=time.time()-t0; h=N/f0/3600; r=dict(file=f.split("/")[-1][:-10],way=way,fps=fps,ewes=n,minutes=round(h*60,1),right=round(float(np.mean([own[i]==i for i in range(n)])),3),changes=len(ev),per_ewe_hour=round(len(ev)/n/h,3),not_seen=round(unseen/moments/n,3),ms=round(1000*el/moments,1)); print(json.dumps(r))
if o.get("show")=="1": [print("  ",e) for e in ev]
