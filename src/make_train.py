"""simulate pens and pick moments for training. make_train.py <first seed> <n pens> <name> [looks per pen]
Every job has three cameras: two hang near a birth (pictures before, while and after the lamb comes), one hangs anywhere."""
import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))+"/"
import sys,json,os,random,math; sys.path.insert(0,"src")
import numpy as np, pen_sim as P
from concurrent.futures import ProcessPoolExecutor
R=ROOT; s0,n,name=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]; nv=int(sys.argv[4]) if len(sys.argv)>4 else 2
def one(seed):
    f=f"{R}runs/{name}/sim/{seed}.npz"; r=random.Random(seed*3+1)
    if not os.path.exists(f):
        S,meta,tr=P.make(seed,3.0,r.choice([2,3,4,5,6]),r.choice([0,0,1,2,4,6])); np.savez_compressed(f,S=S[::2].astype(np.float32),meta=json.dumps(meta))     # one state every 2 s
    z=np.load(f,allow_pickle=True); S=z["S"]; m=json.loads(str(z["meta"])); ne=m["n"]; on=S[...,P.FI["on"]]>0
    F=P.FI; J=[]; ev=[]
    for i in range(ne):                                                    # labours: when something hangs out, and the lamb afterwards
        p=np.flatnonzero(S[:,i,F["part_s"]]>=0)
        if len(p): ev.append((i,p))
    r.shuffle(ev)
    for v in range(nv):
        fr=[]; fo=[]
        for k in range(2):
            if not ev: break
            i,p=ev[(2*v+k)%len(ev)]; t=int(r.choice(p)); fo.append([float(S[t,i,F["x"]])-.5*math.cos(S[t,i,F["hd"]]),float(S[t,i,F["y"]])-.5*math.sin(S[t,i,F["hd"]])]); fr.append(t); q=int(p[-1])+int(r.choice([1,4,20,60,200,600])*r.uniform(.6,1.4))      # 2-s steps
            if k==0: fr.append(min(len(S)-1,q))
        while len(fr)<3: fr.append(r.randrange(len(S)))
        J.append(dict(npz=f,frames=sorted(set(fr)),out=f"{R}runs/{name}/raw",look=seed*10+v,tag=f"{name}{seed}v{v}",net="mix3",focus=fo,samples=16))
    return J
if __name__=="__main__":
    os.makedirs(f"runs/{name}/sim",exist_ok=True); os.makedirs(f"runs/{name}/raw",exist_ok=True)
    with ProcessPoolExecutor(8) as p: J=[j for x in p.map(one,range(s0,s0+n)) for j in x]
    k=20; random.Random(1).shuffle(J)
    for i in range(0,len(J),k): json.dump(J[i:i+k],open(f"runs/{name}/jobs_{i//k:03d}.json","w"))
    print("jobs",len(J),"frames",sum(len(j["frames"]) for j in J))
