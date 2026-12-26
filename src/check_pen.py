"""checks of simulated pens: who stands inside whom, and the pose of the ewe while the lamb comes out"""
import sys,json,math,collections; sys.path.insert(0,"src"); import numpy as np, pen_sim as P
LIE={P.PI[x] for x in("KNEEL","STERNAL","STERNAL_LOW","LATERAL","LATERAL_REST")}; FLAT={P.PI["LATERAL"],P.PI["LATERAL_REST"]}
class O: pass
tot=collections.Counter(); pic=0; long=collections.Counter(); tot2=collections.Counter()
for f in sys.argv[1:]:
    z=np.load(f+".npz",allow_pickle=True); S=z["S"]; m=json.loads(str(z["meta"])); n=m["n"]; prev={}
    for t in range(0,len(S),60):
        E=[]; pic+=1
        for a in S[t,:n]: o=O(); o.x,o.y,o.hd=map(float,a[:3]); o.l=int(a[3]) in LIE; o.p=P.POSES[int(a[3])]; E.append(o)
        for i in range(n):
            for j in range(i):
                a,b=E[i],E[j]
                if abs(a.x-b.x)<1.2 and abs(a.y-b.y)<1.2 and P.bodyd(P.pts(a.x,a.y,a.hd),b)[0]<.22: k="+".join(sorted([a.p if not a.l else "lying",b.p if not b.l else "lying"])); tot[k]+=1; long[k]+=prev.get((i,j),-9)==t-60; prev[(i,j)]=t
    tr=json.load(open(f+"_truth.json"))
    for x in tr:
        for b in x["born"]: a=S[b-4,x["ewe"]]; r=(a[0]-1.05*math.cos(a[2]),a[1]-1.05*math.sin(a[2])); tot2["births"]+=1; tot2["lamb into the wall"]+=not(0<r[0]<m["W"] and 0<r[1]<m["D"]); tot2["not flat"]+=int(a[3]) not in FLAT; print(f[-3:],x["kind"],x["case"],"pose at birth",P.POSES[int(a[3])],P.POSES[int(a[4])],"roll %.1f"%a[6],"" if int(a[3]) in FLAT else "<<< NOT FLAT")
print("pictures",pic,"overlaps per picture %.2f"%(sum(tot.values())/pic)); print("kind: count, of these still there a minute later"); [print("  ",k,v,long[k]) for k,v in tot.most_common(12)]
print(dict(tot2))
