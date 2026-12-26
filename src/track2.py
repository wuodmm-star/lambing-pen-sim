"""numbers kept? with what the cameras really see. python src/track2.py <pen> <roof|wall|corner> <pictures per second> <minutes> [start minute]"""
import sys,json,math,time,collections,numpy as np; sys.path.insert(0,"src"); from eyes import *; from herd import Herd
f,net,fps,mins=sys.argv[1],sys.argv[2],float(sys.argv[3]),float(sys.argv[4]); st=float(sys.argv[5])*60 if len(sys.argv)>5 else 0; z=np.load(f,allow_pickle=True); S=z["S"]; m=json.loads(str(z["meta"])); E=np.where(~np.array(m["is_lamb"],bool))[0]; n=len(E); e=Eyes(S,m,net); W=Herd(n); dt=1/fps; own={}; sw=collections.Counter(); t0=time.time(); N=int(mins*60*fps); dur=[]
W.step(st,[(S[int(st),i,0],S[int(st),i,1],int(S[int(st),i,3] in P.DOWN),None,float(S[int(st),i,2]),int(i)) for i in E],[],[]); own={q.no:int(E[q.no-1]) for q in W.E}; name=dict(own)
for k in range(1,N):
    t=st+k*dt; W.step(t,join(e.look(t,dt)),[],[])
    for q in W.E:
        if q.last==t and hasattr(q,"now") and q.now[5]!=own[q.no]:
            a,b=own[q.no],q.now[5]; s=S[int(t)]; D=np.hypot(*(s[a,:2]-s[b,:2])); sw[("apart <.45" if D<.45 else "<.8" if D<.8 else "far","lying" if s[a,3] in P.DOWN and s[b,3] in P.DOWN else "up/mixed")]+=1; own[q.no]=b
print(f"{f[-8:-4]} {net} {fps:g}/s {mins:g} min: right number {np.mean([own[k]==name[k] for k in own]):.0%} of {n} | swaps {sum(sw.values())} {dict(sw)} | {1000*(time.time()-t0)/N:.0f} ms per step")
