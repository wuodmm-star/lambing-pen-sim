"""Fetal lamb pushed through cervix - pelvic ring - vulva. Usage: birth_sim.py case seed [render]
1 simulated second = TS real seconds (tissue stretching is slow in reality)."""
import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))+"/"
import sys, json, math, time; sys.path.insert(0,ROOT+"src")
import mujoco, numpy as np, anatomy as A
import os
TS=20.; MMHG=133.3; ABD=float(os.environ.get('ABD',110)); OUT=os.environ.get('OUT','runs'); TC=float(os.environ.get('TC',.045)); VR=float(os.environ.get('VR',.00020))
CASES=["normal","one_leg_back","both_legs_back","head_back","breech","posterior","oversize","cervix"]
def ring(name,y,a,b,n,soft,z=0,thick=.012,hl=.018,flare=0.):
    """ellipse of half axes a (x), b (z) in the plane y; soft: every segment slides outward against a spring"""
    s=""
    for i in range(n):
        t=2*math.pi*(i+.5)/n; c,sn=math.cos(t),math.sin(t); r=np.array([a*c,y,z+b*sn]); nn=np.array([c/a,0,sn/b]); nn/=np.linalg.norm(nn); tg=np.array([-nn[2],0,nn[0]]); L=math.pi*(a+b)/n*.62
        p=r+nn*thick; g=f'<geom name="{name}{i}" type="box" xyaxes="{A.fmt(tg)} {A.fmt(np.array([0,1,0])-nn*flare)}" size="{L:.4f} {hl:.4f} {thick:.4f}" contype="2" conaffinity="1" priority="2" friction=".06 .005 .0001" solref="{.015 if soft else TC} 1" rgba="{".85 .35 .35 .55" if soft else ".93 .9 .8 1"}" mass=".02"/>'
        j=f'<joint name="{name}{i}_j" type="slide" axis="{A.fmt(nn)}" range="-.002 .075" damping="{35 if soft else 0}" stiffness="0" armature=".02"/>' if soft else ""
        s+=f'<body pos="{A.fmt(p)}">{j}{g}</body>'
    return s
def pose_dirs(m,d,mod,want,basis,frm=True):
    """bend the chain joint by joint until every segment points along its wanted direction (F,U,S in the body frame), inside the joint limits"""
    for n,v in want.items():
        b=f"{mod.p}_{n}"; bid=m.body(b).id
        side=(1 if n.endswith(".L") else -1) if n[-2:] in(".L",".R") else 1
        t=basis@np.array([v[2]*side,-v[0],v[1]]); t/=np.linalg.norm(t); u=mod.vec[n]/np.linalg.norm(mod.vec[n])
        js=[j for j in range(m.body_jntadr[bid],m.body_jntadr[bid]+m.body_jntnum[bid])]
        for _ in range(2):
            for j in js:
                q=m.jnt_qposadr[j]; best=(-9,0)
                for x in np.linspace(m.jnt_range[j][0],m.jnt_range[j][1],25):
                    d.qpos[q]=x; mujoco.mj_kinematics(m,d); s=d.xmat[bid].reshape(3,3)@u@t-.004*abs(x)
                    if s>best[0]: best=(s,x)
                d.qpos[q]=best[1]; mujoco.mj_kinematics(m,d)
def run(case,seed=0,render=None,tmax=90.,log=True,probe=None):
    rng=np.random.default_rng(seed); size=(1.17 if case=="oversize" else rng.normal(1.,.025)); pel=rng.normal(1.,.04)
    k=.52*size; mass=4.85*size**3; f=A.Model("f",scale=k,mass=mass,lamb=True,tone=.35,stiff=.6,girth=.86)   # lungs not yet inflated
    PEL=float(os.environ.get('PEL',1.06)); ax,bz=.0455*pel*PEL,.0570*pel*PEL     # pelvic inlet at term, ligaments relaxed: 9.1 x 11.4 cm (assumption)
    yc,yv=-.075,.125              # cervix, vulva (inlet at y=0)
    rc0=(.026 if case=='cervix' else .056*pel); rv0=.020   # second stage starts with an open cervix, except in the 'cervix' case
    walls=ring("cx",yc,rc0,rc0,14,True,thick=.008,hl=.026,flare=.12)+ring("in",.0,ax*1.02,bz*1.02,16,False,thick=.008,hl=.028,flare=.22)+ring("out",.055,ax*1.03,bz*1.05,16,False,thick=.008,hl=.028)+ring("vu",yv,rv0*.9,rv0*1.3,14,True,z=-.004,thick=.007,hl=.030,flare=.55)
    # uterus / abdomen: smooth guide behind the cervix
    for i in range(26):
        t=2*math.pi*(i+.5)/26; r=.128*size
        walls+=f'<geom type="capsule" fromto="{A.fmt([r*math.cos(t)*.95,-.80,r*math.sin(t)*1.05])} {A.fmt([r*math.cos(t)*.95,-.20,r*math.sin(t)*1.05])}" size=".02" contype="2" conaffinity="1" friction=".05 .005 .0001" priority="2" solref=".03 1" rgba=".8 .4 .4 .10"/>'
        walls+=f'<geom type="capsule" fromto="{A.fmt([r*math.cos(t)*.95,-.20,r*math.sin(t)*1.05])} {A.fmt([(ax+.026)*math.cos(t),-.088,(bz+.026)*math.sin(t)])}" size=".018" contype="2" conaffinity="1" friction=".05 .005 .0001" priority="2" solref=".03 1" rgba=".8 .4 .4 .10"/>'
    back=case in("breech","posterior"); quat=(1,0,0,0) if back else (0,0,0,1)
    xml=A.wrap(f.xml(pos=(0,0,0),quat=quat)+walls,f.act,SK=' priority="3" solref=".01 1" solimp=".9 .97 .002"',opt='timestep="0.002" integrator="implicitfast" cone="pyramidal" gravity="0 0 -1.5"',ground=False)
    xml=xml.replace('solref=".02 1"/></default>','solref=".03 1" solimp=".55 .93 .02"/></default>',1)
    m=mujoco.MjModel.from_xml_string(xml); d=mujoco.MjData(m)
    R=np.eye(3) if back else np.diag([-1,-1,1.])
    import poses_np as P
    w=dict(P.DIVE)
    if case=="one_leg_back": w.update(P.LEG_BACK("L"))
    if case=="both_legs_back": w.update(P.LEG_BACK("L")); w.update(P.LEG_BACK("R"))
    if case=="head_back": w.update(P.HEAD_BACK)
    if case=="breech": w.update(P.HIPS_FLEXED)
    d.qpos[:3]=0; pose_dirs(m,d,f,w,R); mujoco.mj_kinematics(m,d)
    ids=[g for g in range(m.ngeom) if (m.body(m.geom_bodyid[g]).name.startswith("f_")) and m.geom_contype[g]]
    front=max(d.geom_xpos[g][1] for g in ids); trunk=[m.body(f"f_{n}").id for n in ["pelvis"]+[f"L{i}" for i in range(1,7)]+[f"T{i}" for i in range(1,14)]]
    d.qpos[1]+= -.045-front; mujoco.mj_kinematics(m,d)
    c=np.mean([d.geom_xpos[g] for g in ids if m.geom_bodyid[g] in trunk],0); d.qpos[2]-=c[2]-(.022 if not back else .035 if case=='posterior' else 0); d.qpos[0]-=c[0]; mujoco.mj_forward(m,d)
    for a in range(m.nu): d.ctrl[a]=d.qpos[m.jnt_qposadr[m.actuator_trnid[a][0]]]
    qa=np.array([m.jnt_qposadr[m.actuator_trnid[a][0]] for a in range(m.nu)])
    limb=np.array([a for a in range(m.nu) if '.' in m.actuator(a).name]); hug=trunk+[m.body(f'f_C{i}').id for i in (7,6,5)]
    soft={n:[(m.joint(f"{n}{i}_j").id,m.jnt_qposadr[m.joint(f"{n}{i}_j").id],m.jnt_dofadr[m.joint(f"{n}{i}_j").id]) for i in range(14)] for n in("cx","vu")}
    rest={n:np.zeros(14) for n in soft}; kspr=dict(cx=1500.,vu=1100.); cap=dict(cx=(.016 if case=="cervix" else .030),vu=.060); rate=dict(cx=.0011*rng.uniform(.7,1.3),vu=VR*rng.uniform(.7,1.3))
    parts=dict(nose=("f_head",),hoofF=("f_ph_f.L","f_ph_f.R"),hoofH=("f_ph_h.L","f_ph_h.R"),chest=("f_T7",),hips=("f_pelvis",),tail=("f_Cd6",))
    area=.0105*size**2; T=[];n=int(tmax/m.opt.timestep); out=None; frames=[]
    if render: rr=mujoco.Renderer(m,540,960); cam=mujoco.MjvCamera(); cam.lookat[:]=[0,-.03,0]; cam.distance=1.05; cam.azimuth=200; cam.elevation=-14; op=mujoco.MjvOption(); op.geomgroup[:]=0; op.geomgroup[0]=op.geomgroup[1]=op.geomgroup[3]=1
    tw=time.time(); fpush=0.
    for i in range(n):
        t=d.time; real=t*TS
        ph=(real%90.)/90.; env=math.sin(math.pi*ph/.67)**2 if ph<.67 else 0.      # 40 contractions / hour, ~60 s each
        strain=max(0,math.sin(2*math.pi*real/6.5))**.7*env                        # 8-10 abdominal presses riding on each
        fat=math.exp(-real/5400.)                                                 # the ewe tires
        fpush=area*MMHG*(35*env+ABD*strain*fat)
        for b in trunk: d.xfrc_applied[b]=0; 
        mujoco.mj_subtreeVel(m,d); vy=d.subtree_linvel[trunk[0]][1]
        for b in trunk: d.xfrc_applied[b][1]=(fpush-(420. if vy<0 else 260.)*vy)/len(trunk)
        for b in hug:                                     # the contracting uterus wraps the trunk and keeps it on the canal axis
            x=d.xipos[b]; v=d.cvel[b][3:]; inside=x[1]<-.02; kc=(55.+140.*env) if inside else 0.
            d.xfrc_applied[b][0]=-kc*x[0]-(3. if inside else 0)*v[0]; d.xfrc_applied[b][2]=-kc*x[2]-(3. if inside else 0)*v[2]
        for nme,js in soft.items():
            q=np.array([d.qpos[a] for _,a,_ in js]); e=q-rest[nme]; F=kspr[nme]*e
            for (_,_,v),x in zip(js,F): d.qfrc_applied[v]=-x
            if i%5==0: rest[nme]=np.clip(rest[nme]+rate[nme]*np.clip(np.mean(F)-1.0,0,14)*m.opt.timestep*5*.55,0,cap[nme])
        if i%10==0: d.ctrl[limb]+= (d.qpos[qa[limb]]-d.ctrl[limb])*.02
        mujoco.mj_step(m,d)
        if probe and i%25==0: probe(m,d,real,fpush,yv)
        if i%50==0:
            y={p:max(d.xpos[m.body(b).id][1] for b in bs) for p,bs in parts.items()}
            for g in ids: 
                nm=m.body(m.geom_bodyid[g]).name
                if nm=="f_head": y["nose"]=max(y["nose"],d.geom_xpos[g][1])
            T.append([round(real,1),round(fpush,1)]+[round(y[p]-yv,3) for p in parts]+[round(float(rest["cx"].mean()+rc0)*200,1),round(float(rest["vu"].mean()+rv0)*200,1)])
            if min(d.xpos[b][1] for b in trunk)>yv+.02: out=real; break
            if not np.isfinite(d.qpos).all() or abs(d.qvel).max()>400: out=-1; break
        if render and i%int(1/m.opt.timestep/12.5)==0: rr.update_scene(d,cam,op); frames.append(rr.render().copy())
    if render:
        import imageio; imageio.mimwrite(render,frames,fps=25,quality=7)
    r=dict(case=case,seed=seed,size=round(float(size),3),lamb_kg=round(float(mass),2),pelvis=round(float(pel),3),born_s=out,sim_wall=round(time.time()-tw,1),cols=["t","F"]+list(parts)+["cervix_cm","vulva_cm"],T=T,qpos=None)
    return r,m,d,f
if __name__=="__main__":
    c,s=sys.argv[1],int(sys.argv[2]); r,m,d,f=run(c,s,sys.argv[3] if len(sys.argv)>3 else None,tmax=float(sys.argv[4]) if len(sys.argv)>4 else 90.)
    json.dump(r,open(ROOT+f"{OUT}/birth_{c}_{s}.json","w"))
    L=r["T"]; vis={p:next((x[0] for x in L if x[2+i]>0),None) for i,p in enumerate(r["cols"][2:8])}
    print(c,s,"kg",r["lamb_kg"],"pelvis",r["pelvis"],"BORN" if r["born_s"] and r["born_s"]>0 else ("UNSTABLE" if r["born_s"]==-1 else "STUCK"),"min",None if not r["born_s"] else round(r["born_s"]/60,1),"first visible (min):",{k:round(v/60,1) for k,v in vis.items() if v is not None},"cervix/vulva cm",L[-1][-2:],"peakF",max(x[1] for x in L),"wall",r["sim_wall"])
