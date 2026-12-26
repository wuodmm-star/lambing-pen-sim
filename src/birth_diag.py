"""What holds the lamb back while the ewe pushes hardest: mean backward force (N) per body part and ring."""
import sys; sys.path.insert(0,"src")
import birth_sim as B, mujoco, numpy as np
from collections import Counter
c,s,tm=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]); C=Counter(); n=[0]; J=Counter()
PEN=Counter()
def probe(m,d,real,F,yv):
    for i in range(d.ncon):
        ct=d.contact[i]; a,b=ct.geom
        if m.geom_contype[a]!=2 and m.geom_contype[b]!=2: continue
        g,h=(a,b) if m.geom_contype[a]!=2 else (b,a)
        if (m.geom(h).name or 'x')[:2] in('in','ou'): k=m.body(m.geom_bodyid[g]).name[2:]; PEN[k]=max(PEN[k],-ct.dist*1000)
    if real<tm*B.TS*.6 or F<90: return
    n[0]+=1; f=np.zeros(6)
    for i in range(d.ncon):
        ct=d.contact[i]; a,b=ct.geom
        if m.geom_contype[a]!=2 and m.geom_contype[b]!=2: continue
        mujoco.mj_contactForce(m,d,i,f); w=ct.frame.reshape(3,3).T@f[:3]   # force on geom2
        g,h,sg=(a,b,-1) if m.geom_contype[a]!=2 else (b,a,1)
        C[(m.body(m.geom_bodyid[g]).name,(m.geom(h).name or "tube").rstrip("0123456789"))]+=-sg*w[1]
r,m,d,f=B.run(c,s,None,tmax=tm,probe=probe)
t=r["T"][-1]; print(c,s,f"born {r['born_s']/60:.1f} min" if r["born_s"] else "stuck","nose/chest/hips",t[2],t[5],t[6],"| holds back:",[(k[0][2:],k[1],round(v/max(n[0],1))) for k,v in C.most_common(5)],'| squeezed mm:',[(k,round(v)) for k,v in PEN.most_common(5)])
