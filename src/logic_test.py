"""tests only the alert rules: what the cameras would report is made from the truth, with misses, position errors and false boxes.
python src/logic_test.py <seconds between pictures> [key=value]"""
import sys,json,glob,numpy as np; sys.path.insert(0,"src"); import watch as W, pen_sim as P; F=P.FI
dt=int(sys.argv[1]); p={k:float(v) for k,v in(a.split("=") for a in sys.argv[2:])}; ideal=p.pop("ideal",0); H,SD,PL,PF,PP=(0,.0,1,1,1) if ideal else (.15,.2,.65,.75,.5); VERB=p.pop("v",0); W.merge=lambda v,K,p:v; tot={}; import collections; why=collections.Counter(); five=collections.Counter(); late={}
for f in sorted(glob.glob("runs/logic/s*.npz")):
    z=np.load(f,allow_pickle=True); S=z["S"]; m=json.loads(str(z["meta"])); tr=json.load(open(f[:-4]+"_truth.json")); il=np.array(m["is_lamb"],bool); g=np.random.default_rng(1); T=len(S); D=[]; hid={}
    for t in range(0,T,dt):
        s=S[t]; o=dict(lamb=[],part=[],flat=[])
        for i in range(s.shape[0]):
            if s[i,F["on"]]<.5: continue
            k=(i,t//600)                                        # some animals stay hidden behind others for ten minutes
            if k not in hid: hid[k]=g.random()<H
            if hid[k]: continue
            q=(s[i,0]+g.normal(0,1)*SD,s[i,1]+g.normal(0,1)*SD,.6)
            if il[i]: o["lamb"]+= [q] if g.random()<PL else []
            else:
                if int(s[i,F["pa"]]) in P.FLAT and g.random()<PF: o["flat"].append(q)
                if s[i,F["part_s"]]>.12 and g.random()<PP: o["part"].append(q)
        for k,r in(("lamb",.05),("part",.02),("flat",.05)): o[k]+=[(g.uniform(0,m["W"]),g.uniform(0,m["D"]),.5) for _ in range(0 if ideal else g.poisson(r))]
        D.append((t,o))
    a=W.watch(D,None,p); r=W.score(a,tr,T); r["hours"]=T/3600
    B=[b for x in tr for b in x["born"]]; used=set()
    for q in [q for q in a if q["kind"]=="born"]:
        c=[b for b in B if b not in used and b-60<=q["t"]<=b+1800]
        if c: used.add(c[0]); continue
        s=S[min(T-1,q["t"])]; L=[(float(np.hypot(s[i,0]-q["pos"][0],s[i,1]-q["pos"][1])),i) for i in range(len(il)) if il[i] and s[i,F["on"]]>.5]; d,i=min(L) if L else (9,-1); age=q["t"]-int(np.argmax(S[:,i,F["on"]]>.5)) if i>=0 else -1
        w=S[max(0,q["t"]-900):q["t"],i,:2] if i>=0 else np.zeros((1,2)); why[(q["why"],"real lamb" if d<.9 else "nothing there","moved >1 m in 15 min" if np.ptp(w,0).max()>1 else "stayed")]+=1
    if VERB:
        for b in B:
            h=[(q["t"]-b,q["why"]) for q in a if q["kind"]=="born" and b-60<=q["t"]<=b+1800]; i=min((i for i in range(len(il)) if il[i]),key=lambda i:abs(int(np.argmax(S[:,i,F["on"]]>.5))-b)); q=S[b+1:b+1200:60,i,:2]; print(f[-8:-4],"birth",b,"messages",h[:3],"lamb moved in 20 min",[round(float(np.hypot(*(x-q[0]))),1) for x in q[::3]])
        for q in a:
            if q["kind"]=="born" and not any(b-60<=q["t"]<=b+1800 for b in B): print(f[-8:-4],"FALSE at",q["t"],q["why"],np.round(q["pos"],1))
    ST=[(q["t"],q["pos"]) for q in a if q["kind"]=="stuck"]; use=set()
    for x in tr:
        for j,s0 in enumerate(x.get("stage2_real",[])):
            e=x["born"][j] if j<len(x["born"]) else T; k="hard" if e-s0>1800 else "normal"
            if s0>T-600: continue
            h=[(t,n) for n,(t,_) in enumerate(ST) if n not in use and x["signs_from"]-60<=t<=e+60 and np.hypot(S[min(t,T-1),x["ewe"],0]-ST[n][1][0],S[min(t,T-1),x["ewe"],1]-ST[n][1][1])<2.2]; five[k+" labours"]+=1
            if h: five[k+" urgent message"]+=1; use.update(n for _,n in h); late.setdefault(k,[]).append(h[0][0]-s0)
    for n,(t,q) in enumerate(ST):
        if n in use: continue
        y=[x for x in tr if x["signs_from"]-60<=t<=(x["born"][-1] if x["born"] else T)+300 and np.hypot(S[min(t,T-1),x["ewe"],0]-q[0],S[min(t,T-1),x["ewe"],1]-q[1])<2.2]; five["a second urgent message for a ewe in labour" if y else "urgent message, ewe not in labour"]+=1
    miss=[b for b in B if b<T-300 and not any(q["kind"]=="born" and b-60<=q["t"]<=b+1800 for q in a)]; why["births with no message"]+=len(miss)
    for k,v in r.items(): tot[k]=tot.get(k,[] if isinstance(v,list) else 0)+v
print(f"one picture every {dt} s:",{k:(v if not isinstance(v,list) else "median %.0f max %.0f s"%(np.median(v),max(v)) if v else None) for k,v in tot.items()})
print("   false births:",dict(why))
print("   5-minute rule:",dict(five),{k:"after the start of pushing: median %.0f, max %.0f s"%(np.median(v),max(v)) for k,v in late.items()})
