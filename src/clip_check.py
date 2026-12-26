"""how deep do bodies stick in each other, measured on the real skin of the rendered animals (no wool). Run in Blender:
blender -b --python src/clip_check.py -- <out.json> <frames per pen> <pen.npz> ..."""
import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))+"/"
import sys,os,json,math,random,collections; R=ROOT; sys.path.insert(0,R+"src"); import numpy as np, bpy, render_pen as RP
from mathutils.bvhtree import BVHTree
a=sys.argv[sys.argv.index("--")+1:]; out,nf,pens=a[0],int(a[1]),a[2:]; F=RP.F; PART=["head","head","neck","trunk","trunk"]+["leg"]*12
def part(b,p):
    """body part of a skin point: nearest joint / nearest point of the back line"""
    J=b.jw; d=np.linalg.norm(J-p,axis=1); s,e=J[2],J[4]; t=np.clip(((p-s)@(e-s))/((e-s)@(e-s)),0,1); dt=np.linalg.norm(s+t*(e-s)-p); n,h=J[1],J[2]; t=np.clip(((p-h)@(n-h))/((n-h)@(n-h)+1e-9),0,1); dn=np.linalg.norm(h+t*(n-h)-p); k=int(d.argmin()); return "trunk" if dt*.62<min(d[k],dn) else "neck" if dn*.8<d[k] else PART[k]
DIRS=[(.31,.22,.92),(-.55,.41,.73),(.12,-.83,.54)]
def inside(T,p):
    """odd number of skin crossings on the way out, in at least two of three directions"""
    v=0
    for d in DIRS:
        n=0; o=np.array(p,float); u=np.array(d)/np.linalg.norm(d)
        for _ in range(12):
            l,_,_,q=T.ray_cast(o.tolist(),u.tolist())
            if l is None: break
            n+=1; o=np.array(l)+u*1e-4
        v+=n%2
    return v>=2
def pose(S,i): return RP.POSES[int(S[i,F["pb"] if S[i,F["bl"]]>.5 else F["pa"]])]
RES=[]; tot=0
for f in pens:
    z=np.load(f,allow_pickle=True); T=len(z["S"]); m=json.loads(str(z["meta"])); g=random.Random(5); part_t=np.flatnonzero((z["S"][:,:m["n"],F["part_s"]]>=0).any(1)); fr=[g.randrange(T//8,T) if k%2 or not len(part_t) else int(g.choice(list(part_t))) for k in range(nf)]
    sc=RP.Scene(dict(npz=f,frames=fr,look=7,light="day",net="mix1",out=R+"demo/none")); W,D=m["W"],m["D"]
    boxes=[tuple(b) for b in sc.obst]
    for t in fr:
        S=sc.S[t]; B=[]
        for i,b in enumerate(sc.B):
            if S[i,F["on"]]>0: b.set(sc,S[i]); B.append((i,b,b.w.copy()))
        tot+=len(B); bb=[(w.min(0),w.max(0)) for _,_,w in B]; tr=[None]*len(B)
        for x in range(len(B)):
            i,b,w=B[x]
            for nm,dp in (("wall",np.maximum.reduce([-w[:,0],w[:,0]-W,-w[:,1],w[:,1]-D])),):
                k=int(dp.argmax()); 
                if dp[k]>.01: RES.append(dict(pen=f[-12:-4],t=t,a=i,b=nm,depth=float(dp[k]),pa=part(b,w[k]),pb="",sa=pose(S,i),sb="",lamb=bool(b.lamb)))
            for nm,x0,x1,y0,y1,z1 in boxes:
                dp=np.minimum.reduce([w[:,0]-x0,x1-w[:,0],w[:,1]-y0,y1-w[:,1],z1-w[:,2]]); k=int(dp.argmax())
                if dp[k]>.01: RES.append(dict(pen=f[-12:-4],t=t,a=i,b=nm,depth=float(dp[k]),pa=part(b,w[k]),pb="",sa=pose(S,i),sb="",lamb=bool(b.lamb)))
            for y in range(len(B)):
                if x==y or (bb[x][0]>bb[y][1]).any() or (bb[y][0]>bb[x][1]).any(): continue
                j,c,v=B[y]; q=w[((w>bb[y][0])&(w<bb[y][1])).all(1)]
                if not len(q): continue
                if tr[y] is None: tr[y]=BVHTree.FromPolygons(v.tolist(),c.rig.tri.tolist())
                best=(0,None,None)
                for p in q[::max(1,len(q)//600)]:
                    l,n,_,d=tr[y].find_nearest(p.tolist())
                    if d>best[0] and d>.01 and (np.array(l)-p)@np.array(n)>0.3*d and inside(tr[y],p): best=(d,p,np.array(l))
                if best[0]>.01: RES.append(dict(pen=f[-12:-4],t=t,a=i,b=j,depth=float(best[0]),pa=part(b,best[1]),pb=part(c,best[2]),sa=pose(S,i),sb=pose(S,j),lamb=bool(b.lamb or c.lamb)))
json.dump(dict(animals=tot,frames=nf*len(pens),res=RES),open(out,"w"))
N=nf*len(pens); P={}                                                   # one entry per pair: the deeper direction
for r in RES:
    k=(r["pen"],r["t"],*(sorted([r["a"],r["b"]]) if isinstance(r["b"],int) else (r["a"],r["b"])));
    if k not in P or P[k]["depth"]<r["depth"]: P[k]=r
print("CLIP pictures",N,"animals per picture %.0f"%(tot/N),"| pairs per picture deeper than", {f"{int(c*100)} cm":round(sum(r["depth"]>c for r in P.values())/N,2) for c in(.01,.02,.05,.10)})
for c in(.02,.05):
    print("CLIP >%d cm by part:"%(c*100),collections.Counter("/".join(sorted([r["pa"],r["pb"] or str(r["b"])])) for r in P.values() if r["depth"]>c).most_common(14))
    print("CLIP >%d cm by pose:"%(c*100),collections.Counter("/".join(sorted([r["sa"],r["sb"] or str(r["b"])])) for r in P.values() if r["depth"]>c).most_common(14))
