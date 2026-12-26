"""measure the space a body takes in every pose, on the real skin: 24 upright discs (x, y, bottom, top, radius) per pose.
0-5 trunk, 6-8 neck, 9-11 head, 12-23 legs. Animal at (0,0) looking along +x. blender -b --python src/export_bodies.py -> assets/rig/bodies.npz"""
import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))+"/"
import sys,math,json,glob; R=ROOT; sys.path.insert(0,R+"src"); import numpy as np, render_pen as RP
F=RP.F; PI={n:i for i,n in enumerate(RP.POSES)}; f=sorted(glob.glob(R+"runs/pen/b3*.npz"))[0]; z=np.load(f,allow_pickle=True); m=json.loads(str(z["meta"]))
sc=RP.Scene(dict(npz=f,frames=[0],look=7,light="day",net="mix1",out=R+"demo/none")); sc.m.pop("size",None)
SEG=[(2,4,.17),(2,1,.09),(1,0,.07)]+[x for a,b,c in((5,7,9),(6,8,10),(11,13,15),(12,14,16)) for x in((a,b,.035),(b,c,.030))]
def discs(w,J):
    d=[]
    for a,b,q in SEG: s,e=J[a],J[b]; t=np.clip(((w-s)@(e-s))/((e-s)@(e-s)+1e-9),0,1); d.append(np.linalg.norm(w-s-t[:,None]*(e-s),axis=1)/q)
    own=np.argmin(d,0); out=[]
    def disc(p,ax):
        if len(p)<4: return None
        h=np.array([ax[0],ax[1]]); l=np.linalg.norm(h); u=h/l if l>.25*np.linalg.norm(ax) else np.array([1.,0.]); v=np.array([-u[1],u[0]]); a=p[:,:2]@u; b=p[:,:2]@v; a0,a1=np.percentile(a,[4,96]); b0,b1=np.percentile(b,[4,96]); r=max((b1-b0)/2,.32*(a1-a0)); c=(a0+a1)/2*u+(b0+b1)/2*v; return [c[0],c[1],*np.percentile(p[:,2],[3,97]),r]
    for k,n in((0,6),(1,3),(2,3)):
        a,b,_=SEG[k]; p=w[own==k]; ax=J[b]-J[a]; t=(p-J[a])@ax/(ax@ax); lo,hi=np.percentile(t,[1,99]); lo=max(lo,.12) if k==1 else lo; E=np.linspace(lo,hi,n+1); D=[disc(p[(t>=E[i])&(t<=E[i+1])],ax) for i in range(n)]; L=np.linalg.norm(ax[:2])
        for i in range(n): D[i]=D[i] or [*(J[a]+ax*(E[i]+E[i+1])/2)[:2],J[a][2]-.05,J[a][2]+.05,.05]
        if k==0 and L>.2:                                                    # the end discs do not stick out of chest and rump
            u=ax[:2]/L; s=p[:,:2]@u; s0,s1=np.percentile(s,[1,99])
            for q in D: c=np.array(q[:2]); al=c@u; q[0],q[1]=(c+(min(max(al,s0+q[4]*.9),s1-q[4]*.9)-al)*u).tolist()
        out+=D
    for l in range(4):
        p1=w[own==3+2*l]; p2=w[own==4+2*l]; a,b,_=SEG[4+2*l]; ax=J[b]-J[a]; t=(p2-J[a])@ax/(ax@ax); c=lambda i:J[i]
        for q,x,i in((p1,J[SEG[3+2*l][1]]-J[SEG[3+2*l][0]],SEG[3+2*l][1]),(p2[t<.55],ax,a),(p2[t>=.55],ax,b)): out.append(disc(q,x) or [*J[i][:2],max(0,J[i][2]-.04),J[i][2]+.04,.03])
    return np.array(out,float)
KEY=[]; TAB={}
def keys():
    for n in RP.POSES:
        md=1 if n in("WALK","LAMB_WALK") else 3 if n=="PAW" else 2 if n in("STAND","STERNAL","LAMB_STAND","LAMB_STERNAL") else 0
        vals=[k*math.pi/4 for k in range(8)] if md==1 else [k*math.pi/4/.2*1. for k in range(8)] if md==3 else [-.8,0.,.8] if md==2 else [0.]
        for v in range(4):
            for sd in(-1,1): KEY.append((PI[n],v,sd,md,vals))
keys(); OFF=-np.ones((len(RP.POSES),4,2),int); CNT=np.ones(len(RP.POSES),int); MODE=np.zeros(len(RP.POSES),int); rigs=[("white",False),("goat",False),("white",True),("goat",True)]
for q,(kind,lamb) in enumerate(rigs):
    T=[]; memo={}; B=[]
    for v in range(4):
        b=RP.Beast(sc,v,kind,lamb,7); b.hair=lambda *a:None; b.stick=lambda *a:None; b.birth=lambda *a:None; b.k=1.; b.fat=1.1; b.seed=.3+.1*v; B.append(b)
    for p,v,sd,md,vals in KEY:
        n=RP.POSES[p]
        if n.startswith("LAMB")!=lamb: 
            if q in(0,2): pass
            OFF[p,v,(sd+1)//2]=OFF[p,v,(sd+1)//2] if OFF[p,v,(sd+1)//2]>=0 else 0; continue
        rs=n in("LATERAL","LATERAL_REST","LAMB_FLAT"); hv=n in("LOOKBACK","STERNAL","STERNAL_LOW","LAMB_STERNAL"); kk=(p,v if hv else 0,sd if rs else 1)
        if kk not in memo:
            memo[kk]=len(T)
            for x in vals:
                st=np.zeros(len(F)); st[F["pa"]]=st[F["pb"]]=p; st[F["on"]]=1; st[F["lib"]]=-1; st[F["part_s"]]=-1; st[F["roll"]]=sd if rs else 0
                if md in(1,3): st[F["ph"]]=x
                elif md==2: st[F["look"]]=x
                else: st[F["ph"]]=400. if n=="LAMB_FLAT" else 0.
                b=B[v if hv else 0]; b.key=None; b.set(sc,st); T.append(discs(b.w,b.jw))
        CNT[p]=len(vals); MODE[p]=md
        if q in(0,2): OFF[p,v,(sd+1)//2]=memo[kk]
    TAB[q]=np.array(T); print("RIG",kind,lamb,TAB[q].shape,"longest reach %.2f"%(np.abs(TAB[q][...,0])+TAB[q][...,4]).max())
n=max(len(t) for t in TAB.values()); tab=np.zeros((4,n,24,5)); [tab[q].__setitem__(slice(0,len(t)),t) for q,t in TAB.items()]
np.savez(R+"assets/rig/bodies.npz",tab=tab,off=OFF,cnt=CNT,mode=MODE,poses=RP.POSES)
for n in("STAND","EAT","FEED","LICK","STERNAL","LATERAL","LATERAL_REST"):
    e=tab[0][OFF[PI[n],0,1]+(1 if MODE[PI[n]]==2 else 0)]; print("POSE",n,"trunk x %.2f..%.2f r %.2f z %.2f-%.2f"%(e[:6,0].min(),e[:6,0].max(),e[:6,4].max(),e[:6,2].min(),e[:6,3].max()),"nose x %.2f y %.2f z %.2f-%.2f"%(e[11,0]+e[11,4],e[11,1],e[11,2],e[11,3]),"front foot x %.2f"%max(e[14,0]+e[14,4],e[17,0]+e[17,4]),"legs |y| %.2f"%np.abs(e[12:,1]).max())
for n in("LAMB_STAND","LAMB_FLAT","LAMB_STERNAL","LAMB_NURSE"):
    e=tab[2][OFF[PI[n],0,1]+(1 if MODE[PI[n]]==2 else 0)]; print("POSE",n,"trunk x %.2f..%.2f y %.2f r %.2f z %.2f-%.2f"%(e[:6,0].min(),e[:6,0].max(),e[:6,1].mean(),e[:6,4].max(),e[:6,2].min(),e[:6,3].max()),"nose x %.2f"%e[11,0])
