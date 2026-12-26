"""Turns the detections of all cameras of one pen into the three messages for the farmer. No truth is used here.
signs  : a ewe lies flat on her side again and again, or something shows at her rear       -> 要生了
stuck  : labour goes on and no lamb comes: for `stuck` seconds (the farmer's decision 12-26: 5 minutes at most) she pushes on her
         side or something shows at her rear                                                 -> 疑似难产 (urgent)
born   : a newborn lamb lies where there was none                                           -> 已经生了
Every camera has been measured once (where it hangs, where it looks, its lens); so a box in a picture is a place on the floor."""
import json, math, os, zlib, glob, numpy as np
DEF=dict(c_lamb=.40,c_part=.35,c_flat=.45,far=7.,r_lamb=.55,r_part=.7,r_ewe=.7,
         win=600,need=.4,minhit=4,sig_win=1500,part_need=4,flat_need=.40,stuck=300,push=.5,hold=90,near=1.5,rec=.25,again=2400)
def calib(raw,out):
    """what one would measure when the cameras are put up; copied from the render files without looking at any label"""
    K={}
    for f in sorted(glob.glob(raw+"/*.json")):
        tag=os.path.basename(f)[:-5].rsplit("_",1)[0]
        if tag in K: continue
        j=json.load(open(f)); g=np.random.default_rng(zlib.crc32(tag.encode())); g.uniform(.16,.27); K[tag]=dict(C=j["C"],fov=j["fov"],res=j["res"],k1=float(g.uniform(.0,.16)*(j["fov"]>70)))
    json.dump(K,open(out,"w")); return K
def floor(k,x,y,z):
    """picture point -> (X,Y,horizontal distance) on the level z above the floor"""
    w,h=k["res"]; f0=w/2; u,v=(x-w/2)/f0,(y-h/2)/f0; s=(1+k["k1"]*(u*u+v*v))/(1+k["k1"]*(1+(h/w)**2)); u,v=u*s*f0,v*s*f0; C=np.array(k["C"]); f=f0/math.tan(math.radians(k["fov"])/2); d=C[:,:3]@np.array([u/f,-v/f,-1.]); e=C[:,3]
    if d[2]>-.05: return None
    q=(z-e[2])/d[2]; return float(e[0]+q*d[0]),float(e[1]+q*d[1]),float(q*math.hypot(d[0],d[1]))
HZ={0:.55,1:.30,2:.25,3:.08,4:.12}
def iou(a,c): i=max(0,min(a[2],c[2])-max(a[0],c[0]))*max(0,min(a[3],c[3])-max(a[1],c[1])); return i/((a[2]-a[0])*(a[3]-a[1])+(c[2]-c[0])*(c[3]-c[1])-i+1e-9)
def merge(views,K,p):
    """views: {camera: [[cls,conf,x0,y0,x1,y1],...]} of one moment -> {'lamb':[(X,Y,conf)],'part':..,'flat':..}; one animal seen by several cameras counts once"""
    out=dict(lamb=[],part=[],flat=[])
    for name,cls,c0,rad in(("lamb",3,p["c_lamb"],p["r_lamb"]),("part",4,p["c_part"],p["r_part"]),("flat",2,p["c_flat"],p["r_ewe"])):
        G=[]
        for cam,det in views.items():
            keep=[]
            for d in sorted((d for d in det if d[0]==cls and d[1]>=c0),key=lambda d:-d[1]):
                if any(iou(d[2:],o[2:])>.5 for o in keep): continue
                keep.append(d); q=floor(K[cam],(d[2]+d[4])/2,(d[3]+d[5])/2,HZ[cls])
                if q and q[2]<=p["far"]: G.append((d[1]/(1+.15*q[2]),q[0],q[1],d[1],cam))
        P=[]
        for g in sorted(G,reverse=True):
            c=min((x for x in P if g[4] not in x["cams"]),key=lambda x:math.hypot(x["x"]-g[1],x["y"]-g[2]),default=None)
            if c and math.hypot(c["x"]-g[1],c["y"]-g[2])<rad: c["cams"].add(g[4]); c["c"]=1-(1-c["c"])*(1-g[3])
            else: P.append(dict(x=g[1],y=g[2],c=g[3],cams={g[4]}))
        out[name]=[(x["x"],x["y"],x["c"]) for x in P]
    return out
def walked(d,gap,dt):
    """how likely is it that a known lamb, out of sight for `gap` seconds, turned up at a spot `d` metres away just now? (how far lambs go was measured: 97 % stay within 10 s, 57 % within 10 min; the farthest 2.2 m in 10 s, 6 m in 1 min)"""
    gap=max(gap,dt); R=min(10.,.75*math.sqrt(gap))+.5; go=min(.6,.006*gap**.66)
    if d<.9: return 1.
    return go*(.6/R)**2/.15*min(1.,dt/gap) if d<R else 0.                   # .15: a lamb that did not walk is out of sight that often anyway
def follow(L,seen,t,p):
    """L: the lambs known so far and candidates (not yet sure); seen: [(x,y,conf)] now"""
    from scipy.optimize import linear_sum_assignment as pair
    ok=[]
    if L and seen: C=np.array([[math.hypot(a["x"]-x,a["y"]-y)/(p["r_lamb"]*1.6) for x,y,_ in seen] for a in L]); I,J=pair(np.where(C<1,C-(.5*np.array([a["sure"] for a in L]))[:,None],50.)); ok=[(i,j) for i,j in zip(I,J) if C[i,j]<1]
    for i,j in ok: a=L[i]; x,y,_=seen[j]; a["x"]+=.4*(x-a["x"]); a["y"]+=.4*(y-a["y"]); a["last"]=t; a["hit"].append(t)
    got={j for _,j in ok}; L+=[dict(x=x,y=y,x0=x,y0=y,t0=t,last=t,hit=[t],sure=False) for j,(x,y,_) in enumerate(seen) if j not in got]
    for a in list(L):
        a["hit"]=[u for u in a["hit"] if u>t-p["win"]]
        if not a["sure"] and (t-a["last"]>max(200,3*p["dt"]) or not a["hit"]): L.remove(a)
def watch(D,K,p=None):
    """D: list of (t, {camera: detections}) in time order"""
    p={**DEF,**(p or {})}; out=[]; lambs=[]; cases=[]; moved=[]; dt=(D[-1][0]-D[0][0])/max(1,len(D)-1); t00=D[0][0]; nw=max(1,p["win"]/dt); p["dt"]=dt
    for t,views in D:
        m=merge(views,K,p); follow(lambs,m["lamb"],t,p)
        for kd in("part","flat"):                                     # signs of labour, kept apart by place
            for x,y,c in m[kd]:
                q=min(cases,key=lambda a:math.hypot(a["x"]-x,a["y"]-y),default=None)
                if q is None or math.hypot(q["x"]-x,q["y"]-y)>p["near"]: q=dict(x=x,y=y,part=[],flat=[],alert=None,stuck=False,done=-9e9,last=None); cases.append(q)
                q["x"]+=.5*(x-q["x"]); q["y"]+=.5*(y-q["y"]); q[kd].append(t) if not q[kd] or q[kd][-1]!=t else None
        # a new lamb: seen often enough, and it is not one of the known lambs that went out of sight and is found again
        for a in [a for a in lambs if not a["sure"] and t-a["t0"]>=p["hold"] and len(a["hit"])>=max(p["minhit"],p["need"]*min(nw,(t-a["t0"])/dt+1))]:
            a["sure"]=True
            if t-t00<p["win"]*1.2: continue
            near=[c for c in cases if math.hypot(c["x"]-a["x0"],c["y"]-a["y0"])<p["near"] and ((c["alert"] is not None and a["t0"]-max(c["part"]+c["flat"]+[-9e9])<1200) or a["t0"]-c["done"]<3600)]
            birth=dt/3000.*.16 if near else dt*1.5e-7                                     # one ewe in labour lambs within about 50 minutes; at just this spot around her: .16; a birth without any sign is rare
            lost=[(walked(math.hypot(b["x"]-a["x0"],b["y"]-a["y0"]),a["t0"]-b["last"],dt),b) for b in lambs if b["sure"] and b is not a and b["last"]<a["t0"]]; w,b=max(lost,key=lambda q:q[0],default=(0,None))
            if w>birth: moved.append((b["x"],b["y"],a)); lambs.remove(b); continue      # the same lamb, only somewhere else
            q=next((m for m in moved if m[2] in lambs and math.hypot(m[0]-a["x0"],m[1]-a["y0"])<.9),None); where=q[2] if q else a      # it never left: then the other one was the newborn
            if q: moved.remove(q)
            out.append(dict(t=t,kind="born",pos=(where["x"],where["y"]),why="ewe" if near else "count"))
            for c in near: c["done"]=t; c["part"]=[]; c["flat"]=[]; c["alert"]=None; c["stuck"]=False
        for c in list(cases):
            c["part"]=[u for u in c["part"] if u>t-p["sig_win"]]; c["flat"]=[u for u in c["flat"] if u>t-p["sig_win"]]
            if not c["part"] and not c["flat"]:
                if t-c["done"]>p["again"]: cases.remove(c)
                continue
            rp=[u for u in c["part"] if u>t-600]; rf=len(c["flat"])*dt/p["sig_win"]; hp=len(rp)>=max(2,min(p["part_need"],.4*600/dt),.12*600/dt)
            if c["alert"] is None and (hp or rf>=p["flat_need"]):
                c["alert"]=t; c["s0"]=min(c["part"]+c["flat"]); c["p0"]=None
                if c["last"] is None or t-c["last"]>p["again"]: out.append(dict(t=t,kind="signs",pos=(c["x"],c["y"]),why="part" if hp else "flat"))
                c["last"]=t
            ev=sorted(set(c["part"]+c["flat"])); w=[u for u in ev if u>t-p["stuck"]-dt*.5]
            if not c["stuck"] and w and t-ev[0]>=p["stuck"]-dt and len(w)>=max(3,p["push"]*(p["stuck"]/dt)): c["stuck"]=True; out.append(dict(t=t,kind="stuck",pos=(c["x"],c["y"])))
    return out
def score(al,truth,T,late=600,early=60):
    """compare with the truth: births found + delay, false messages, difficult births found"""
    B=[(b,x) for x in truth for b in x["born"] if b<T-late/2]; used=set(); r=dict(births=len(B),found=0,delay=[],false_born=0,hard=0,hard_found=0,hard_delay=[],false_stuck=0,labour=0,labour_found=0,lead=[],false_signs=0)
    for a in [a for a in al if a["kind"]=="born"]:
        c=[i for i,(b,_) in enumerate(B) if i not in used and b-early<=a["t"]<=b+1800]
        if c: used.add(c[0]); r["found"]+=a["t"]<=B[c[0]][0]+late; r["delay"].append(a["t"]-B[c[0]][0])
        else: r["false_born"]+=1
    iv=[]
    for x in truth:
        for j,s in enumerate(x.get("stage2_real",[])): e=x["born"][j] if j<len(x["born"]) else T; iv.append((s,e,x)); 
    for s,e,x in iv:
        if e-s>1800+300 and s+1800+600<T:
            r["hard"]+=1; h=[a["t"] for a in al if a["kind"]=="stuck" and s+900<=a["t"]<=max(e,s+4500)]; r["hard_found"]+=bool(h); r["hard_delay"]+=[h[0]-s] if h else []
    for a in al:
        if a["kind"]=="stuck": r["false_stuck"]+=not any(s+1200<=a["t"]<=e+900 and e-s>1500 for s,e,_ in iv)
        if a["kind"]=="signs": r["false_signs"]+=not any(x["signs_from"]-300<=a["t"]<=(x["born"][-1] if x["born"] else T)+900 for x in truth)
    for x in truth:
        e=x["born"][0] if x["born"] else T
        if x.get("stage2_real") and x["stage2_real"][0]<T-900: r["labour"]+=1; h=[a["t"] for a in al if a["kind"]=="signs" and x["signs_from"]-300<=a["t"]<=e]; r["labour_found"]+=bool(h); r["lead"]+=[e-h[0]] if h and x["born"] else []
    return r
def load(det):
    """detections of the pictures <night>c<k>_<step>.jpg -> {night: [(t,{camera: det})]}"""
    import re
    N={}
    for f,v in json.load(open(det))["R"].items(): b=os.path.basename(f)[:-4]; tag,t=b.rsplit("_",1); N.setdefault(re.sub(r"c\d+$","",tag),{}).setdefault(int(t)*2,{})[tag]=v["det"]
    return {k:sorted(v.items()) for k,v in N.items()}
