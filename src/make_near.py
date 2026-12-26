"""near views from pens that are already simulated: make_near.py <sim name> <out name> [jobs per pen]
Every job: one camera close to a lamb (standing or lying, any age), one looking at the rear of a ewe that is giving birth, one wider view at the height of a person or a post.
Reason (exam of 12-26): seen from near and from the side, real lambs were found but called ewes, because the first pictures only had small lambs seen from the roof."""
import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))+"/"
import sys,json,os,random,math,glob; sys.path.insert(0,"src")
import numpy as np, pen_sim as P
from concurrent.futures import ProcessPoolExecutor
R=ROOT; F=P.FI; src,name=sys.argv[1:3]; nj=int(sys.argv[3]) if len(sys.argv)>3 else 2
def one(f):
    seed=int(os.path.basename(f)[:-4]); r=random.Random(seed*7+5); z=np.load(f,allow_pickle=True); S=z["S"]; m=json.loads(str(z["meta"])); W,D,ne=m["W"],m["D"],m["n"]; il=np.array(m["is_lamb"],bool); J=[]
    def eye(t,x,y,dist,up,fov,ang=None,tz=.18):
        """a free place for the camera around (x,y): nobody within 45 cm of the lens, inside the pen"""
        s=S[t]; on=s[:,F["on"]]>0
        for _ in range(60):
            a=r.uniform(0,2*math.pi) if ang is None else ang+r.uniform(-.7,.7); d=r.uniform(*dist); cx,cy=x+d*math.cos(a),y+d*math.sin(a)
            if not(.12<cx<W-.12 and .12<cy<D-.12): continue
            h=np.hypot(s[on,0]-cx,s[on,1]-cy).min(); u=r.uniform(*up)
            if h>(.75 if u<1.0 else .45): return [round(float(v),3) for v in(cx,cy,u,x+r.gauss(0,.12),y+r.gauss(0,.12),tz,r.uniform(*fov))]
        return None
    lam=[(t,i) for i in np.where(il)[0] for t in np.flatnonzero(S[:,i,F["on"]]>0)[::40]]; par=[(int(t),i) for i in range(ne) for t in np.flatnonzero(S[:,i,F["part_s"]]>=0)[::15]]
    for v in range(nj):
        C=[]; t=None
        if par and r.random()<.8:
            for _ in range(20):
                t,i=r.choice(par); h=S[t,i,F["hd"]]; c=eye(t,S[t,i,0]-.55*math.cos(h),S[t,i,1]-.55*math.sin(h),(1.,2.8),(.7,2.5),(32,62),h+math.pi)
                if c: C.append(c); break
        if t is None: t=r.choice(lam)[0] if lam else r.randrange(len(S))
        L=[i for i in np.where(il)[0] if S[t,i,F["on"]]>0]; r.shuffle(L)
        for i in L:
            c=eye(t,S[t,i,0],S[t,i,1],(.9,3.2),(.35,2.2),(34,72))
            if c: C.append(c); break
        i=r.randrange(ne); c=eye(t,S[t,i,0],S[t,i,1],(2.,5.),(.8,2.4),(50,85),tz=.35)
        if c: C.append(c)
        if C: J.append(dict(npz=f.replace("\\","/"),frames=[int(t)],at=int(t),out=f"{R}runs/{name}/raw",look=seed*10+v+5,tag=f"{name}{seed}v{v}",net=C,samples=16))
    return J
if __name__=="__main__":
    os.makedirs(f"runs/{name}/raw",exist_ok=True)
    with ProcessPoolExecutor(6) as p: J=[j for x in p.map(one,sorted(glob.glob(f"{R}runs/{src}/sim/*.npz"))) for j in x]
    k=30; random.Random(1).shuffle(J)
    for i in range(0,len(J),k): json.dump(J[i:i+k],open(f"runs/{name}/jobs_{i//k:03d}.json","w"))
    print("jobs",len(J),"pictures",sum(len(j["net"]) for j in J))
