"""Where do the numbers get lost? Replays a pen from the kept camera results and writes down every moment at which a number goes over to another ewe.
python src/who_lost.py <pen.npz> <net> <seconds between pictures> [module=herd] [minutes=300]   -> <pen>_<net>.lost.json + summary"""
import sys,json,math,pickle,collections,importlib,time,numpy as np; sys.path.insert(0,"src"); import pen_sim as P
f,net,dt=sys.argv[1],sys.argv[2],float(sys.argv[3]); o=dict(a.split("=") for a in sys.argv[4:]); Herd=importlib.import_module(o.get("module","herd")).Herd
z=np.load(f,allow_pickle=True); S=z["S"]; m=json.loads(str(z["meta"])); il=np.array(m["is_lamb"],bool); E=np.where(~il)[0]; n=len(E); KN=["white","black","goat"]
H=pickle.load(open(f[:-4]+f"_{net}_{dt:g}.eyes","rb")); N=min(len(H),int(float(o.get("minutes",300))*60/dt)); W=Herd(n); t0=time.time()
W.step(0,[(S[0,i,0],S[0,i,1],2 if S[0,i,3] in P.FLAT else int(S[0,i,3] in P.DOWN),None,float(S[0,i,2]),int(i)) for i in E],[],[])
name={e.no:int(E[e.no-1]) for e in W.E}; own=dict(name); ev=[]; seen=np.zeros(len(il))-0.; good=[]; pend={}
for k in range(1,N):
    t=k*dt; a=H[k-1][0]; D=[(float(q[0]),float(q[1]),int(q[2]),None,float(q[3]),int(q[4]),KN[int(q[5])],0) for q in a]; last={e.no:(e.last,e.x,e.y) for e in W.E}; W.step(t,D,[],[]); s=S[int(t)]; idx=[d[5] for d in D]; cnt=collections.Counter(idx)
    for e in W.E:
        if e.last!=t or not hasattr(e,"now"): continue
        b=e.now[5]; c=own[e.no]
        if b==c: pend.pop(e.no,None); continue
        p=pend.get(e.no)
        if not p or p["to"]!=b: p=pend[e.no]=dict(to=b,t=t,gap=t-last[e.no][0],jump=math.hypot(e.now[0]-last[e.no][1],e.now[1]-last[e.no][2]),d=float(np.hypot(*(s[c,:2]-s[b,:2]))),old_seen=c in idx,old_vis=t-seen[c],new_vis=t-seen[b],dup=cnt[b]>1,pose=(P.POSES[int(s[c,3])],P.POSES[int(s[b,3])]),kind=(m["kinds"][c],m["kinds"][b]),near=int((np.hypot(*(s[E,:2]-s[c,:2]).T)<.9).sum()-1),n=0)
        p["n"]+=1
        if p["n"]>=6: ev.append(dict(no=e.no,frm=c,ok_before=c==name[e.no],**p)); own[e.no]=b; pend.pop(e.no)          # really changed over (3 s on the other one)
    for i in set(idx): seen[i]=t
    if t%600<dt: good.append(round(float(np.mean([own[q]==name[q] for q in own])),2))
json.dump(ev,open(f[:-4]+f"_{net}.lost.json","w")); print(f[-8:-4],n,"ewes | right number every 10 min",good,"| changes",len(ev),"| %.0f s"%(time.time()-t0))
first=[e for e in ev if e["ok_before"]]
def cls(e): return ("not seen for >2 s" if e["gap"]>2 else "seen all the time"),("other ewe was hidden >2 s" if e["new_vis"]>2 else "other ewe visible"),("own ewe seen elsewhere" if e["old_seen"] else "own ewe hidden now")
for nm,L in(("all",ev),("first time a number goes wrong",first)):
    print("==",nm,len(L)); [print("  %4d"%c,k) for k,c in collections.Counter(cls(e) for e in L).most_common()]
    if L: print("   distance own-other median %.2f 90%% %.2f | gap median %.1f 90%% %.1f"%(np.median([e["d"] for e in L]),np.percentile([e["d"] for e in L],90),np.median([e["gap"] for e in L]),np.percentile([e["gap"] for e in L],90))); print("  ",collections.Counter(tuple(sorted("down" if P.PI[q] in P.DOWN else "walk" if q=="WALK" else "up" for q in e["pose"])) for e in L).most_common(6)); print("   different kind",sum(e["kind"][0]!=e["kind"][1] for e in L))
