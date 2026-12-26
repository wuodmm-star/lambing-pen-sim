"""nights watched by all cameras of a pen. make_night.py <name> <n> <hours> <step s> <roof|wall|corner> [blind]
blind: seeds come from the operating system; only the SHA-256 of the truth file is printed, so that it can be proved later that nothing was changed."""
import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))+"/"
import sys,json,os,hashlib,random; sys.path.insert(0,"src")
import numpy as np, pen_sim as P
from concurrent.futures import ProcessPoolExecutor
R=ROOT; name,n,h,step,net=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]),sys.argv[5]; blind="blind" in sys.argv
def one(a):
    i,seed=a; S,meta,tr=P.make(seed,h,None,random.Random(seed+5).choice([0,0,1,2,4])); np.savez_compressed(f"{R}runs/{name}/sim/{i:02d}.npz",S=S[::2].astype(np.float32),meta=json.dumps(meta)); return tr
if __name__=="__main__":
    for d in("sim","raw"): os.makedirs(f"runs/{name}/{d}",exist_ok=True)
    assert not os.path.exists(f"runs/{name}/truth.json"),"exists already"
    seeds=[int.from_bytes(os.urandom(5),"big") for _ in range(n)] if blind else [500+k for k in range(n)]
    with ProcessPoolExecutor(5) as p: T=list(p.map(one,enumerate(seeds)))
    b=json.dumps(dict(seeds=seeds,truth=T)).encode(); open(f"runs/{name}/truth.json","wb").write(b); print("truth sealed, sha256",hashlib.sha256(b).hexdigest())
    for i in range(n):
        lr=random.Random(seeds[i]); json.dump([dict(npz=f"{R}runs/{name}/sim/{i:02d}.npz",frames=list(range(0,int(h*1800),step//2)),out=f"{R}runs/{name}/raw",look=(seeds[i]%99991)*10+1,tag=f"{name}{i:02d}",net=net,samples=12,res=[960,540],light=["ir","ir","lamp","day"][i%4])],open(f"runs/{name}/jobs_{i:03d}.json","w"))
    if not blind: print("births per night",[sum(len(x["born"]) for x in t) for t in T],"labours without a lamb",[sum(1 for x in t if x.get("stage2_real") and not x["born"]) for t in T])
