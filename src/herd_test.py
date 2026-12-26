"""Tests the states of the register (herd.py) on a whole night: where the numbers are comes from night.py (camera boxes -> follow.py);
pushing, parts at the rear and lambs are made from the simulated truth with misses, errors and false ones, only when a camera can see them.
python src/herd_test.py <pen.npz> [net=mix] [tag=] [push=0|1] [hit=.6] [fa=.03] [show=1] [any rule of herd.DEF=value]   -> one line of numbers (JSON)"""
import sys,json,math,numpy as np; sys.path.insert(0,"src"); import pen_sim as P, herd; F=P.FI
f=sys.argv[1]; o=dict(a.split("=") for a in sys.argv[2:]); push=o.get("push","1")=="1"; HIT,FA=float(o.get("hit",.6)),float(o.get("fa",.03))      # share of the moments of pushing that are recognised, share of the other moments on her side taken for pushing: ASSUMED, no model has shown it yet
z=np.load(f,allow_pickle=True); S=z["S"]; m=json.loads(str(z["meta"])); tr=json.load(open(f[:-4]+"_truth.json")); E=np.where(~np.array(m["is_lamb"],bool))[0]; n=len(E); g=np.random.default_rng(3)
q=np.load(f[:-4]+f"_{o.get('net','mix')}{o.get('tag','')}.night.npz"); Z,RE,BA,CH=q["Z"],q["RE"],q["baby"],q["ev"]; dt=float(q["step"]); T=min(len(S)-1,int(len(Z)*dt)); cut=np.searchsorted(BA[:,0],np.arange(len(Z)+1)); LIB={}
def ext(k,ps):
    """how far the lamb has come out (m) after ps seconds"""
    if k not in LIB:
        r=json.load(open("runs/lib/"+m["lib"][k])); A=np.array(r["T"],float); c=r["cols"]; q=lambda a:A[:,c.index(a)]; case=r["case"]
        LIB[k]=(A[:,0],q("tail")-.04 if case=="breech" else np.maximum(q("hoofH"),q("hips")+.24) if case=="posterior" else q("nose") if case=="both_legs_back" else np.maximum(q("hoofF"),q("nose")),case)
    t,e,case=LIB[k]; return max(float(np.interp(ps,t,e)),.05 if case!="breech" and ps<240 else 0.)
# which ewe carries which number, from the changes that night.py wrote down
own=[(0.,np.arange(n))]
for t,i,_,b in CH: v=own[-1][1].copy(); v[int(i)]=int(b); own.append((t,v))
OT=np.array([t for t,_ in own]); carry=lambda i,t:own[int(np.searchsorted(OT,t,"right"))-1][1][i]
def number(ewe,t): v=np.where(own[int(np.searchsorted(OT,t,"right"))-1][1]==ewe)[0]; return int(v[0]) if len(v) else -1
W=herd.Herd(n,**{k:float(v) for k,v in o.items() if k in herd.DEF})
for k in range(1,len(Z)):
    t=k*dt; s=S[int(t)]; r=Z[k]; c=r[:,3].astype(int); now=r[:,4].astype(int); seen=r[:,5]>.5; U=[None]*n; parts=[]
    if push:
        for i in np.where((c==2)&(now>=0))[0]: U[i]=int(g.random()<(HIT if s[E[now[i]],F["strain"]]>.6 else FA))
    for i in E[RE[k]]:
        if s[i,F["part_s"]]<0: continue
        e=ext(int(s[i,F["lib"]]),s[i,F["part_s"]])
        if e>.02 and g.random()<.5: a=s[i,F["hd"]]; parts.append((s[i,0]-.45*math.cos(a)+g.normal(0,.1),s[i,1]-.45*math.sin(a)+g.normal(0,.1),max(.02,e*g.normal(1,.15)+g.normal(0,.02))))
    la=[tuple(b) for b in BA[cut[k]:cut[k+1],1:].tolist()]+[(g.uniform(0,m["W"]),g.uniform(0,m["D"])) for _ in range(g.poisson(.004*dt))]; parts+=[(g.uniform(0,m["W"]),g.uniform(0,m["D"]),.1) for _ in range(g.poisson(.002*dt))]
    W.step(t,[(r[i,0],r[i,1],c[i],U[i],bool(now[i]>=0 and RE[k,now[i]]),seen[i]) for i in range(n)],parts,la)
idx={int(i):k for k,i in enumerate(E)}; end=own[-1][1]; at1=own[int(np.searchsorted(OT,3600,"right"))-1][1]; R=dict(pen=f[-8:-4],hours=T/3600,ewes=n,id1h=float((at1==np.arange(n)).mean()),id5h=float((end==np.arange(n)).mean()))
labours=[]; used=set()
for x in tr:
    for j,a in enumerate(x.get("stage2_real",[])):
        b=x["born"][j] if j<len(x["born"]) else T
        if a>T-1200: continue
        labours.append(dict(ewe=idx[x["ewe"]],a=a,b=b,first=x["signs_from"],born=j<len(x["born"]),case=x["case"] if j==0 else "normal",j=j))
def mine(q,l,t0,t1):
    if not(t0<=q["t"]<=t1): return False
    i=E[l["ewe"]]; s=S[min(T-1,int(q["t"])),i]; return math.hypot(s[0]-q["pos"][0],s[1]-q["pos"][1])<1.2 and carry(q["no"]-1,q["t"]) in(-1,l["ewe"])
N=dict(labour=[0,0,[]],hard=[0,0,[]],lamb=[0,0,[]]); early=0; soon_labour=[]
for l in labours:
    M=[(k,q) for k,q in enumerate(W.out)]
    h=[(k,q) for k,q in M if q["kind"] in("labour","again") and mine(q,l,l["first"]-60,l["b"]+60)]; N["labour"][0]+=1; N["labour"][1]+=bool([q for _,q in h if q["t"]<=l["a"]+300]) ; N["labour"][2]+=[min(q["t"] for _,q in h)-l["a"]] if h else []; used|={k for k,_ in h}
    if l["j"]==0: z=[q for _,q in h if q["t"]<l["a"]-600]; soon_labour.append([bool(z),round((l["a"]-z[0]["t"])/60) if z else 0,z[0]["why"] if z else ""])      # "in labour" more than 10 min before the first push: too early
    l["same"]=bool(number(l["ewe"],l["a"])==number(l["ewe"],min(l["b"],T-1)))
    h=[(k,q) for k,q in M if q["kind"]=="hard" and mine(q,l,l["first"]-60,l["b"]+60)]; used|={k for k,_ in h}
    if not l["born"] and l["b"]-l["a"]>1200: N["hard"][0]+=1; N["hard"][1]+=bool(h); N["hard"][2]+=[min(q["t"] for _,q in h)-l["a"]] if h else []
    elif h: early+=1
    if l["born"]:
        h=[(k,q) for k,q in M if q["kind"]=="lamb" and k not in used and mine(q,l,l["b"]-30,l["b"]+900)]; N["lamb"][0]+=1; N["lamb"][1]+=bool(h); N["lamb"][2]+=[h[0][1]["t"]-l["b"]] if h else []; used|={h[0][0]} if h else set()
first={}
for l in labours: first.setdefault(l["ewe"],l)
so=[(l,[q["t"] for q in W.out if q["kind"]=="soon" and mine(q,l,l["first"]-60,l["a"])]) for l in first.values()]; R["soon"]=[len(so),sum(bool(x) for _,x in so),[l["a"]-min(x) for l,x in so if x]]; used|={j for j,q in enumerate(W.out) if q["kind"]=="soon" and any(mine(q,l,l["first"]-60,l["b"]+7200) for l in labours)}
fin=[l for l in labours if l["born"] and l["b"]<T-1800]; done=[q for q in W.out if q["kind"]=="done"]; mums={l["ewe"] for l in fin}
R.update({k:[v[0],v[1],[round(float(u)) for u in v[2]]] for k,v in N.items()}); R["normal_called_hard"]=[early,sum(l["born"] for l in labours)]; R["labour_too_early"]=[len(soon_labour),sum(x[0] for x in soon_labour),[x[1:] for x in soon_labour if x[0]]]; R["finished"]=[len(mums),sum(any(mine(q,dict(ewe=e),0,T) for q in done) for e in mums)]
R["same_number_during_labour"]=[len(labours),sum(l["same"] for l in labours)]; R["false"]={k:sum(1 for j,q in enumerate(W.out) if q["kind"]==k and j not in used) for k in("soon","labour","hard","lamb")}
if o.get("show")=="1":
    for l in labours: print({k:v for k,v in l.items()},[(q["kind"],q["t"]-l["a"],*([q["why"]] if q["why"] else [])) for q in W.out if mine(q,l,l["first"]-60,l["b"]+1500)])
    print("not used",[(q["kind"],q["t"],q["no"],np.round(q["pos"],1).tolist()) for j,q in enumerate(W.out) if j not in used and q["kind"]!="done"])
print(json.dumps(R))
