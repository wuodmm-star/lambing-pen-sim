"""Shape of a limp newborn: what hangs out of the ewe sags with its weight and lies on the ground, and after the last push the lamb
drops and stays lying as gravity leaves it. Real time, real gravity, no muscle tone. World frame: +y = away from the ewe, vulva at y=0,
ground at z=0. One run per rig (sheep lamb, goat kid), position of the ewe, presentation, side and variant.
python src/limp.py            -> assets/rig/limp.npz
python src/limp.py show       -> demo/limp_show.jpg (a few runs drawn as solid bodies)"""
import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))+"/"
import sys, json, math, itertools, numpy as np, mujoco
from concurrent.futures import ProcessPoolExecutor
R=ROOT; SC=.48; MASS=4.8
B=json.load(open(R+"assets/rig/lamb_body.json"))
ORDER=["pelvis","spine","chest","neck0","neck1","neck2","head","tail1","tail2"]+[b+"."+s for s in "LR" for b in ["f_up","f_fore","f_can","f_hoof","h_fem","h_tib","h_met","h_hoof"]]
CASES=["normal","one_leg_back","both_legs_back","head_back","breech","posterior"]
SETUP=dict(side=.200,up=.62,sternal=.31)                    # height of the vulva in metres
WT=dict(pelvis=.13,spine=.22,chest=.28,neck0=.03,neck1=.025,neck2=.025,head=.12,tail1=.003,tail2=.002,f_up=.026,f_fore=.012,f_can=.007,f_hoof=.004,h_fem=.032,h_tib=.014,h_met=.008,h_hoof=.004)
# joints: cone (ball) or hinge about the side axis; range in degrees; anatomical angle limits for the hinges (20 sheep, a little wider in the newborn)
BALL=dict(spine=24,chest=22,neck0=42,neck1=52,neck2=50,head=50,tail1=40,tail2=40,f_up=95,h_fem=98); HING=dict(f_fore=(30,168),f_can=(25,184),f_hoof=(95,215),h_tib=(40,166),h_met=(35,172),h_hoof=(95,215))
STIF=dict(spine=3.,chest=4.,neck0=.35,neck1=.25,neck2=.25,head=.25,tail1=.01,tail2=.01,f_up=.12,f_fore=.03,f_can=.015,f_hoof=.02,h_fem=.15,h_tib=.04,h_met=.02,h_hoof=.02)   # N m/rad: only the pull of the tissue
f3=lambda v:" ".join(f"{x:.6f}" for x in np.atleast_1d(v))
def quat(M): q=np.zeros(4); mujoco.mju_mat2Quat(q,np.asarray(M,float).ravel()); return q
def rx(a): c,s=math.cos(a),math.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def ry(a): c,s=math.cos(a),math.sin(a); return np.array([[c,0,s],[0,1,0],[-s,0,c]])
def rz(a): c,s=math.cos(a),math.sin(a); return np.array([[c,-s,0],[s,c,0],[0,0,1]])
def build(rig,case,h):
    b=B[rig]["bones"]; ref={n:np.array(B[rig]["start"]["relaxed"][n]) for n in ORDER}; st={n:np.array(B[rig]["start"][case][n]) for n in ORDER}; ref["pelvis"]=np.eye(3); ch={n:[m for m in ORDER if b[m]["parent"]==n and m!=n] for n in ORDER}; ch["pelvis"]=["spine"]+ch["pelvis"]; hin={}
    def body(n,par):
        q=b[n]; hd,tl=np.array(q["head"])*SC,np.array(q["tail"])*SC; k=n.split(".")[0]; Rel=(ref[par].T@ref[n]) if par else np.eye(3); pos=(hd-np.array(b[par]["head"])*SC) if par else np.zeros(3); u=tl-hd; cen=np.array(q["cen"])*SC; hf=np.maximum(np.array(q["half"])*SC,.009)
        x=f'<body name="{n}" pos="{f3(pos)}" quat="{f3(quat(Rel))}">'
        if not par: x+='<freejoint name="root"/>'
        elif k in BALL: x+=f'<joint name="{n}" type="ball" range="0 {BALL[k]}" stiffness="{STIF[k]}" damping="{.012+STIF[k]*.10:.4f}" armature=".00012"/>'
        else:
            # hinge range from the angle between the two bones
            pu=np.array(b[par]["head"])-np.array(b[par]["tail"]); pu=ref[par]@pu; lo,hi=HING[k]; g=np.radians(np.arange(-200,201)); full=[]
            sg=1 if k in("f_fore","h_met") else -1                      # elbow and hock close forwards / backwards
            for a in g:
                v=ref[par]@(Rel@rx(a))@u; an=math.degrees(math.atan2(pu[1]*v[2]-pu[2]*v[1],pu[1]*v[1]+pu[2]*v[2]))%360; full.append(an)
            full=np.array(full); r0=full[200]; flip=r0>180 if k not in("f_can","f_hoof","h_hoof") else None
            if flip is None: rg=(-50,50) if "hoof" in k else (-150,30) if False else (-55,55)
            else:
                an=(360-full) if flip else full; ok=(an>=lo)&(an<=hi); i=j=200
                if not ok[200]: rg=(-20,20)
                else:
                    while i>0 and ok[i-1]: i-=1
                    while j<400 and ok[j+1]: j+=1
                    rg=(i-200,j-200)
            hin[n]=rg; x+=f'<joint name="{n}" type="hinge" axis="1 0 0" range="{rg[0]-.5} {rg[1]+.5}" stiffness="{STIF[k]}" damping="{.006+STIF[k]*.10:.4f}" armature=".00003"/>'
        m=WT[k]*MASS
        if k in("pelvis","spine","chest"):
            w,d=(.062,.070) if k=="pelvis" else (hf[0]*.92,hf[2]*.88); w=min(w,.062); d=min(d,.078); mid=u/2+cen*[1,0,1]*(.8 if k!="pelvis" else 0)-(np.array([0,0,.012]) if k=="pelvis" else 0); x+=f'<geom type="ellipsoid" conaffinity="6" pos="{f3(mid)}" size="{w:.4f} {max(np.linalg.norm(u)*.68,.05):.4f} {d:.4f}" mass="{m:.4f}"/>'
        elif k=="head":
            x+=f'<geom type="ellipsoid" pos="{f3(u*.30)}" quat="{f3(quat(np.array(rx(-math.atan2(u[2],-u[1])))))}" size=".040 .062 .043" contype="5" mass="{m*.7:.4f}"/><geom type="capsule" fromto="{f3(u*.45)} {f3(u*.93)}" size=".022" contype="5" mass="{m*.3:.4f}"/>'
        else:
            r=dict(neck0=.032,neck1=.028,neck2=.026,tail1=.008,tail2=.007,f_up=.022,f_fore=.015,f_can=.011,f_hoof=.013,h_fem=.028,h_tib=.017,h_met=.011,h_hoof=.013)[k]; x+=f'<geom type="capsule" fromto="{f3(u*.06)} {f3(u*.94)}" size="{r}" {'contype="5"' if k in("f_can","f_hoof","h_met","h_hoof","f_fore","h_tib") else ""} mass="{m:.4f}"/>'
        return x+"".join(body(c,n) for c in ch[n] if c!=n)+"</body>"
    xml=f'''<mujoco><compiler angle="degree" autolimits="true"/><option timestep="0.002" integrator="implicitfast" cone="pyramidal"/><size memory="60M"/><visual><global offwidth="1600" offheight="900"/><headlight ambient=".45 .45 .45" diffuse=".5 .5 .5"/></visual>
<default><geom contype="1" conaffinity="2" friction=".55 .01 .002" solref=".025 1" solimp=".7 .95 .012" rgba=".86 .72 .55 1"/></default><worldbody><light pos="0 0 3"/><geom name="ground" type="plane" size="4 4 .1" contype="2" conaffinity="1" solref=".04 1" rgba=".55 .5 .4 1"/>{body("pelvis",None)}</worldbody></mujoco>'''
    return xml,ref,st,hin
def run(a,film=None):
    rig,setup,case,side,var=a; rng=np.random.default_rng(abs(hash((CASES.index(case),var,side>0,rig=="sheep",list(SETUP).index(setup))))%2**31); h=SETUP[setup]*(rng.uniform(.93,1.07)); xml,ref,st,hin=build(rig,case,h); m=mujoco.MjModel.from_xml_string(xml); d=mujoco.MjData(m); rear=case in("breech","posterior")
    # start: nose (or tail) towards +y, back of the lamb towards the back of the ewe
    roll=math.radians(84)*side if setup=="side" else 0.; W=ry(roll)@(np.eye(3) if rear else rz(math.pi)); W=W@ry(rng.normal(0,.12))
    d.qpos[3:7]=quat(W@st["pelvis"]); par={n:B[rig]["bones"][n]["parent"] for n in ORDER}; par["spine"]="pelvis"
    for n in ORDER[1:]:
        j=m.joint(n); q=j.qposadr[0]; Q=ref[par[n]].T@ref[n]; want=st[par[n]].T@st[n]
        if j.type[0]==mujoco.mjtJoint.mjJNT_BALL: d.qpos[q:q+4]=quat(Q.T@want)
        else:
            u=np.array(B[rig]["bones"][n]["tail"])-np.array(B[rig]["bones"][n]["head"]); g=np.radians(np.linspace(*hin[n],80)); d.qpos[q]=g[np.argmax([(Q@rx(x)@u)@(want@u) for x in g])]
    d.qpos[7:]+=0; mujoco.mj_kinematics(m,d); bid={n:m.body(n).id for n in ORDER}
    def tips(): return max((d.xpos[bid[n]]+d.xmat[bid[n]].reshape(3,3)@((np.array(B[rig]["bones"][n]["tail"])-np.array(B[rig]["bones"][n]["head"]))*SC))[1] for n in ORDER if not(rear and n[0]=="f") and not (case=="breech" and n[0]=="h"))
    c=(d.xpos[bid["spine"]]+d.xpos[bid["chest"]])/2; d.qpos[0]-=c[0]; d.qpos[2]+=h-c[2]; mujoco.mj_kinematics(m,d); L=tips()-d.xpos[bid["pelvis"]][1]; d.qpos[1]+=-.02-tips(); mujoco.mj_forward(m,d)
    trunk=[bid[n] for n in("pelvis","spine","chest")]; U=[];GE=[];HE=[]; tg=[];th=[]; out=None; last=-9.; frames=[]; lead=trunk[0] if rear else trunk[0]
    if film is not None: rr=mujoco.Renderer(m,450,800); cam=mujoco.MjvCamera(); cam.lookat[:]=[0,.25,.12]; cam.distance=1.5; cam.azimuth=200 if side>0 else -20; cam.elevation=-22
    def snap(): return np.array([d.xmat[bid[n]].reshape(3,3) for n in ORDER],np.float32),(d.xpos[bid["pelvis"]]/SC).astype(np.float32)
    hind=[bid[n] for n in ORDER if n.startswith("h_met" if not rear else "f_can")]; t0=0
    ids=np.array([bid[n] for n in ORDER]); mg=m.body_mass[ids]*9.81; r0=np.array([.008 if n in("pelvis","spine","chest") else .02 if n[:2] in("ne","he","ta") else .045 for n in ORDER]); r1=np.array([.0 if n in("pelvis","spine","chest") else .015 for n in ORDER])
    J=[(n,m.joint(n)) for n in ORDER[1:]]; KP=dict(spine=22.,chest=22.,neck0=8.,neck1=6.,neck2=5.,head=3.5,tail1=.03,tail2=.03,f_up=5.,f_fore=1.8,f_can=.5,f_hoof=.08,h_fem=6.,h_tib=2.2,h_met=.6,h_hoof=.08); JB=[(q.qposadr[0],q.dofadr[0],KP[n.split(".")[0]],bid[n],d.qpos[q.qposadr[0]:q.qposadr[0]+4].copy()) for n,q in J if q.type[0]==mujoco.mjtJoint.mjJNT_BALL]; JH=[(q.qposadr[0],q.dofadr[0],KP[n.split(".")[0]],bid[n],float(d.qpos[q.qposadr[0]])) for n,q in J if q.type[0]!=mujoco.mjtJoint.mjJNT_BALL]; ev=np.zeros(3); dd=m.dof_damping.copy()
    for i in range(16000):
        # inside the ewe: carried, and pressed towards the axis of the canal by soft tissue (no edges to get caught on)
        d.xfrc_applied[:]=0
        if out is None:
            X=d.xipos[ids]; ins=np.clip(-X[:,1]/.05,0,1); near=np.clip((X[:,1]+.16)/.12,0,1); wide=r0*(1-near)+np.maximum(r1,.004)*near; q=np.stack([X[:,0],X[:,2]-h],1); l=np.hypot(q[:,0],q[:,1])+1e-6; V=d.cvel[ids][:,3:]
            f=-(q/l[:,None])*(np.clip(l-wide,0,.05)*260.)[:,None]*ins[:,None]-1.2*np.stack([V[:,0],V[:,2]],1)*ins[:,None]*(mg/2.)[:,None]; d.xfrc_applied[ids,0]=f[:,0]; d.xfrc_applied[ids,2]=f[:,1]+mg*ins
        d.qfrc_applied[:]=0; m.dof_damping[:]=dd
        if out is None:                                  # the narrow canal keeps every joint that is still inside stretched
            for q,v_,k,b,q0 in JB:
                w=min(1.,max(0.,-d.xipos[b][1]/.03+.3))
                if w>0: mujoco.mju_subQuat(ev,q0,d.qpos[q:q+4]); d.qfrc_applied[v_:v_+3]=k*w*ev; m.dof_damping[v_:v_+3]=dd[v_:v_+3]+.06*k*w
            for q,v_,k,b,q0 in JH:
                w=min(1.,max(0.,-d.xipos[b][1]/.03+.3))
                if w>0: d.qfrc_applied[v_]=k*w*(q0-d.qpos[q]); m.dof_damping[v_]=dd[v_]+.06*k*w
        y=d.xpos[trunk][:,1]; far=(y.min() if not rear else min(y.min(),d.xpos[bid["neck2"]][1])); v=.07 if far<-.12 else .30
        if out is None:
            for b in trunk: d.xfrc_applied[b][1]=np.clip(60.*(v-d.cvel[b][4]),-25,45) if d.xpos[b][1]<.30 else 0
            pu=d.xpos[bid["pelvis"]][1]
            if pu-last>.008: g_,h_=snap(); U.append(pu/SC); GE.append(g_); HE.append(h_); last=pu
            if min(d.xpos[b][1] for b in hind)>-.01 or i>14000: out=pu/SC; t0=d.time
        elif int((d.time-t0)*25)>=len(tg): g_,h_=snap(); tg.append(g_); th.append(h_)
        if out is not None and d.time-t0>3.2: break
        mujoco.mj_step(m,d)
        if film is not None and i%film==0: rr.update_scene(d,cam); frames.append(rr.render().copy())
    if film is not None: rr.close()
    ok=bool(sum(w.number for w in d.warning)==0 and np.isfinite(d.qpos).all() and out is not None and len(tg)>60 and i<15900); sp=float(np.abs(d.qvel).max())
    return a,dict(U=np.array(U,np.float32),G=np.array(GE),H=np.array(HE),L=np.float32(L/SC),h=np.float32(h/SC),tG=np.array(tg),tH=np.array(th),chest=(d.xpos[bid["chest"]]/SC).astype(np.float32)),ok,sp,frames
if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="show":
        import cv2; I=[]
        for a in(("sheep","side","normal",1,0),("sheep","up","normal",1,0),("goatkid","side","normal",-1,0),("goatkid","side","normal",1,1),("sheep","side","head_back",1,0),("sheep","side","breech",1,0)):
            _,r,ok,sp,F=run(a,film=100); print(a,"ok",ok,"steps",len(r["U"]),"last speed %.2f"%sp,"chest",np.round(r["chest"]*SC,2)); I.append(np.hstack([cv2.resize(F[k],(480,270)) for k in np.linspace(0,len(F)-1,8).astype(int)]))
        cv2.imwrite("demo/limp_show.jpg",np.vstack(I)[:,:,::-1]); sys.exit()
    J=[(r,"side",c,s,v) for r in("sheep","goatkid") for c in CASES for s in(1,-1) for v in range(3)]+[(r,u,c,1,v) for r in("sheep","goatkid") for u in("up","sternal") for c in CASES for v in range(2)]; D={}; bad=[]
    with ProcessPoolExecutor(8) as p:
        for a,r,ok,sp,_ in p.map(run,J):
            if not ok: bad.append((a,sp))
            else: [D.__setitem__("|".join(map(str,a))+"|"+k,v) for k,v in r.items()]
    D["order"]=np.array(ORDER); np.savez_compressed(R+"assets/rig/limp.npz",**D); print("runs",len(J),"bad",len(bad),bad[:6])
