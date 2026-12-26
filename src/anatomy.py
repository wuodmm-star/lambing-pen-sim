"""Sheep / goat skeleton with real vertebral formula and measured joint limits -> MuJoCo model.
Frame: x = left(+), y = tail(+) / nose(-), z = up. Metres, kg."""
import math, json, numpy as np
K=.68/.129
def px(x,y,side=0.): return np.array([side,(-.025+(x-250)*.000634)*K,(.082-(y-1250)*.000634)*K])
ROM=dict(shoulder=(88,144),elbow=(34,145),carpus=(20,170),hip=(54,143),stifle=(46,146),hock=(35,163))  # measured, 20 sheep
def bez(P,n):
    P=np.array(P); t=np.linspace(0,1,400); m=len(P)-1
    from math import comb
    c=sum(comb(m,i)*((1-t)**(m-i)*t**i)[:,None]*P[i] for i in range(m+1)); s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(c,axis=0),axis=1))]
    return np.array([[np.interp(v,s,c[:,k]) for k in range(3)] for v in np.linspace(0,s[-1],n)])
def landmarks():
    L={}
    neck=bez([px(127,1160),px(142,1172),px(158,1212),px(192,1212)],8)      # C1..C7 -> T1
    thor=bez([px(192,1212),px(230,1200),px(270,1192),px(300,1190)],14)      # T1..T13 -> L1
    lum=bez([px(300,1190),px(326,1186),px(352,1184)],7)                     # L1..L6 -> S1
    tail=bez([px(385,1178),px(405,1168),px(425,1186),px(450,1222)],11)
    L["spine"]=dict(C=neck,T=thor,L=lum,S=np.array([px(352,1184),px(385,1178)]),Cd=tail)
    s=lambda x,y,w:px(x,y,w)
    L["limb"]=dict(scap_top=s(207,1182,.055),shoulder=s(188,1240,.085),elbow=s(212,1283,.092),carpus=s(200,1322,.093),mcp=s(194,1358,.094),toe_f=s(184,1378,.095),
        hip=s(368,1212,.075),stifle=s(349,1272,.100),hock=s(379,1318,.094),mtp=s(373,1358,.094),toe_h=s(362,1378,.095),coxae=s(342,1180,.085),ischium=s(402,1204,.045),pubis_c=s(362,1217,.0),pubis_k=s(388,1228,.0))
    L["head"]=dict(occiput=px(120,1156),nose=px(54,1190),jaw=px(110,1184))
    return L
MASS_EWE=62.
FR=dict(head=.045,neck=.065,thorax=.30,abdomen=.24,pelvis=.13,scap=.016,hum=.017,rad=.009,mc=.0035,ph=.0015,fem=.045,tib=.016,mt=.0045,phh=.0015)
def ang(a,b,c):
    u=a-b;v=c-b; return math.degrees(math.acos(np.dot(u,v)/np.linalg.norm(u)/np.linalg.norm(v)))
def fmt(v): return " ".join(f"{x:.5f}" for x in np.atleast_1d(v))
class Model:
    """prefix: name prefix; S: 4x? similarity (scale) ; prop: limb / head proportions for the lamb"""
    def __init__(s,prefix="e",scale=1.,mass=MASS_EWE,lamb=False,stiff=1.,tone=1.,skull=1.,girth=1.):
        s.p=prefix;s.k=scale;s.m=mass;s.lamb=lamb;s.L=landmarks();s.stiff=stiff;s.tone=tone;s.skull=skull;s.girth=girth
        s.act=[];s.joints={};s.rest={};s.vec={};s.extra_rom=22 if lamb else 0
        s.bone_rgba="0.93 0.90 0.80 1" if not lamb else "0.98 0.80 0.62 1"
        if lamb: s._lamb()
    def _lamb(s):
        """newborn proportions: slim trunk, long legs, big head"""
        q=s.L["limb"]
        def seg(a,b,f): d=(q[b]-q[a])*(f-1); return d
        order=[("shoulder","elbow",1.05,["elbow","carpus","mcp","toe_f"]),("elbow","carpus",1.45,["carpus","mcp","toe_f"]),("carpus","mcp",1.55,["mcp","toe_f"]),("mcp","toe_f",1.15,["toe_f"]),
               ("hip","stifle",1.05,["stifle","hock","mtp","toe_h"]),("stifle","hock",1.35,["hock","mtp","toe_h"]),("hock","mtp",1.55,["mtp","toe_h"]),("mtp","toe_h",1.15,["toe_h"])]
        for a,b,f,mv in order:
            d=seg(a,b,f)
            for n in mv: q[n]=q[n]+d
        for n in q: q[n]=q[n]*np.array([.62,1,1])
        q['scap_top']=q['scap_top']+np.array([0,0,-.050])     # cartilage, flat withers at birth
    def P(s,v): return np.asarray(v)*s.k
    def geom(s,a,b,r,o,mass=0,cls="bone",extra=""):
        a=s.P(a)-o;b=s.P(b)-o
        if np.linalg.norm(a-b)<1e-4: b=a+np.array([0,0,1e-3])
        return f'<geom class="{cls}" type="capsule" fromto="{fmt(a)} {fmt(b)}" size="{r*s.k:.5f}" mass="{mass:.4f}" rgba="{s.bone_rgba}" {extra}/>'
    def joint(s,name,axis,lo,hi,kp,damp=None,stiff=None):
        kp=kp*s.tone*(s.m/MASS_EWE); n=f"{s.p}_{name}"; damp=damp if damp is not None else kp*.04
        s.joints[n]=(lo,hi); s.act.append((n,kp,lo,hi))
        return f'<joint name="{n}" axis="{fmt(axis)}" range="{lo:.2f} {hi:.2f}" damping="{damp:.4f}" stiffness="{(kp*.05*s.stiff if stiff is None else stiff):.4f}" armature="{.0008*s.m/MASS_EWE+1e-5:.6f}"/>'
    def hinge3(s,name,axes,kp): return "".join(s.joint(f"{name}_{n}",ax,-r,r,kp) for n,ax,r in axes)
    def xml(s,pos=(0,0,0),quat=(1,0,0,0),free=True):
        L=s.L;sp=L["spine"];q=L["limb"];M=s.m;k=s.k;w=[]
        SC='conaffinity="6"' if s.lamb else ''     # the lamb's own legs cannot pass through its trunk
        X=[1,0,0];Y=[0,1,0];Z=[0,0,1]; g=s.girth; rx=.62 if s.lamb else 1.
        A=s.P(sp["S"][0])   # model root = sacral promontory
        s.root0=A.copy()
        o=A
        w.append(f'<body name="{s.p}_pelvis" pos="{fmt(np.array(pos)+A)}" quat="{fmt(quat)}">'+(f'<freejoint name="{s.p}_root"/>' if free else ""))
        # sacrum S1-S4 (fused) + crest
        S=np.linspace(sp["S"][0],sp["S"][1],5)
        for i in range(4): w.append(s.geom(S[i],S[i+1],.011-.0012*i,o)); w.append(s.geom((S[i]+S[i+1])/2,(S[i]+S[i+1])/2+[0,.004,.026-.004*i],.0035,o,cls="vis"))
        for sd in (1,-1):
            f=np.array([sd,1,1.]); Q={n:v*f for n,v in q.items()}
            w.append(s.geom(S[0]+[sd*.012*rx,0,0],Q["coxae"],.0085,o)); w.append(s.geom(Q["coxae"],Q["hip"]*[.85,1,1],.0085,o)); w.append(s.geom(S[1]+[sd*.03*rx,0,0],Q["hip"]*[.85,1,1],.007,o))
            w.append(s.geom(Q["hip"]*[.85,1,1],Q["ischium"],.0085,o)); w.append(s.geom(Q["hip"]*[.80,1,1],q["pubis_c"],.0065,o)); w.append(s.geom(Q["ischium"],q["pubis_k"],.006,o))
        w.append(s.geom(q["pubis_c"],q["pubis_k"],.006,o))
        w.append(f'<geom class="flesh" name="{s.p}_rump" type="ellipsoid" pos="{fmt(s.P(px(372,1200))-o)}" size="{fmt(np.array([.105*rx,.115,.095])*k*g)}" mass="{FR["pelvis"]*M:.4f}"/>')
        if s.p=="e": w.append(CANAL_MARK)
        # tail
        Cd=sp["Cd"];oo=o;cl=0
        for i in range(10):
            j=s.P(Cd[i]);w.append(f'<body name="{s.p}_Cd{i+1}" pos="{fmt(j-oo)}">'+s.hinge3(f"Cd{i+1}",[("x",X,14),("z",Z,12)],.35)+s.geom(Cd[i],Cd[i+1],.0055*(1-.06*i),j,mass=.012*M/MASS_EWE*(1-.05*i)));oo=j;cl+=1
        w.append("</body>"*cl)
        # hind limbs
        for sd,sn in ((1,"L"),(-1,"R")):
            f=np.array([sd,1,1.]);Q={n:v*f for n,v in q.items()}
            w.append(s.limb(sn,o,[("fem",Q["hip"],Q["stifle"],"hip",.0115,FR["fem"],.058),("tib",Q["stifle"],Q["hock"],"stifle",.0095,FR["tib"],.034),("mt",Q["hock"],Q["mtp"],"hock",.0080,FR["mt"],.015),("ph_h",Q["mtp"],Q["toe_h"],"mtp",.0075,FR["phh"],.014)],Q["coxae"],sd,hind=True))
        # spine forwards: L6..L1, T13..T1, C7..C1, head
        chain=[(f"L{i}",sp["L"][i-1],sp["L"][i]) for i in range(6,0,-1)]+[(f"T{i}",sp["T"][i-1],sp["T"][i]) for i in range(13,0,-1)]+[(f"C{i}",sp["C"][i-1],sp["C"][i]) for i in range(7,0,-1)]
        oo=o;cl=0
        for n,a,b in chain:
            j=s.P(b);t=n[0];i=int(n[1:]);s.vec[n]=np.asarray(a)-b
            R={"L":[("x",X,5.5),("y",Y,1.5),("z",Z,4.5)],"T":[("x",X,2.2),("y",Y,2.0),("z",Z,3.0)],"C":[("x",X,(17 if i>1 else 10)+(4 if s.lamb else 0)),("y",Y,5 if i!=2 else 30),("z",Z,16)]}[t]
            kp={"L":420,"T":600,"C":95}[t]
            w.append(f'<body name="{s.p}_{n}" pos="{fmt(j-oo)}">'+s.hinge3(n,R,kp)); cl+=1
            r={"L":.0125,"T":.0115,"C":.0135}[t]; w.append(s.geom(a,b,r,j,cls="bone"))
            m=(np.asarray(a)+b)/2
            if t=="T":
                h=(.075-.0035*abs(i-4)*(1 if i>4 else 1.5))*(.55 if s.lamb else 1); w.append(s.geom(m,m+[0,.016,h],.0035,j,cls="vis"))
                # ribs: three-piece arch from the vertebra to the sternum / costal arch
                wd=(.060+.0088*min(i,9)-.004*max(0,i-10))*rx*g; dp=(.145+.0095*min(i,8)-.012*max(0,i-8))*(.92 if s.lamb else 1)
                for sd in (1,-1):
                    p0=m+[sd*.012,0,0];p1=m+[sd*wd*.8,.012,-dp*.22];p2=m+[sd*wd,.022,-dp*.58]
                    p3=(m+[sd*.012,.012,-dp]) if i<=8 else m+[sd*wd*.75,.026-.018*(i-8),-dp*.92]
                    for u,v in ((p0,p1),(p1,p2),(p2,p3)): w.append(s.geom(u,v,.0036,j,cls="vis"))
                if i<=8: w.append(s.geom(m+[0,.012,-dp],(np.asarray(sp["T"][min(i,13)])+sp["T"][min(i+1,13)])/2*[0,1,1]+[0,.012,-(.145+.0095*min(i+1,8))] if i<8 else m+[0,.03,-dp],.0055,j,cls="vis"))
                w.append(f'<geom class="flesh" {SC} type="ellipsoid" pos="{fmt(s.P(m+np.array([0,.012,-dp*.46]))-j)}" size="{fmt(np.array([wd*1.08,.030,dp*.60*g])*k)}" mass="{FR["thorax"]*M/13:.4f}"/>')
                if i==4:
                    for sd,sn in ((1,"L"),(-1,"R")):
                        f=np.array([sd,1,1.]);Q={n_:v*f for n_,v in q.items()}
                        w.append(s.limb(sn,j,[("scap",Q["scap_top"],Q["shoulder"],"scap",.0085,FR["scap"],.028),("hum",Q["shoulder"],Q["elbow"],"shoulder",.0110,FR["hum"],.036),("rad",Q["elbow"],Q["carpus"],"elbow",.0090,FR["rad"],.022),("mc",Q["carpus"],Q["mcp"],"carpus",.0080,FR["mc"],.014),("ph_f",Q["mcp"],Q["toe_f"],"mcp",.0075,FR["ph"],.014)],None,sd,hind=False))
            elif t=="L":
                w.append(s.geom(m,m+[0,-.004,.040],.0045,j,cls="vis"))
                for sd in (1,-1): w.append(s.geom(m,m+[sd*.065*rx,-.012,-.004],.0032,j,cls="vis"))
                pr=.74 if s.lamb else s.belly if hasattr(s,"belly") else 1.0
                w.append(f'<geom class="flesh" {SC if i<5 else ""} type="ellipsoid" pos="{fmt(s.P(m+np.array([0,0,-.070 if s.lamb else -.105]))-j)}" size="{fmt(np.array([.135*rx*pr*g,.032,.130*pr*g])*k)}" mass="{FR["abdomen"]*M/6:.4f}"/>')
            else:
                w.append(s.geom(m,m+[0,-.004,.026 if i!=2 else .038],.0045,j,cls="vis"))
                for sd in (1,-1): w.append(s.geom(m,m+[sd*(.030 if i>1 else .038)*rx,.004,-.010],.0045,j,cls="vis"))
                rr=(.050+.006*(i-1))*(.72 if s.lamb else 1); w.append(f'<geom class="flesh" type="sphere" pos="{fmt(s.P(m+np.array([0,.004,-.012]))-j)}" size="{rr*k:.5f}" mass="{FR["neck"]*M/7:.4f}"/>')
            oo=j
        H=L["head"];j=s.P(sp["C"][0]);h=s.skull*(1.55 if s.lamb else 1.); oc=np.asarray(H["occiput"]);d=(np.asarray(H["nose"])-oc)*(.92 if s.lamb else 1)*h; u=d/np.linalg.norm(d); up=np.array([0,-u[2],u[1]]); up=up if up[2]>0 else -up
        w.append(f'<body name="{s.p}_head" pos="{fmt(j-oo)}">'+s.joint("head_x",X,-95 if s.lamb else -75,40,70)+s.hinge3("head",[("y",Y,12),("z",Z,18)],70))
        c0=oc+u*.055*h+up*.004; hw=.041*h
        s.vec['head']=u;s.head_pts=dict(oc=oc,u=u,up=up,h=h)
        w.append(f'<geom class="skull" name="{s.p}_cranium" type="ellipsoid" pos="{fmt(s.P(c0)-j)}" size="{fmt(np.array([hw,.058*h,.043*h])*k)}" mass="{FR["head"]*M*.6*(1.9 if s.lamb else 1):.4f}" rgba="{s.bone_rgba}"/>')
        w.append(f'<geom class="skull" type="capsule" fromto="{fmt(s.P(oc+u*.08*h-up*.012*h)-j)} {fmt(s.P(oc+d*.97-up*.01*h)-j)}" size="{.024*h*k:.5f}" mass="{FR["head"]*M*.3:.4f}" rgba="{s.bone_rgba}"/>')
        for sd in (1,-1): w.append(s.geom(oc+u*.045*h-up*.052*h+[sd*.028*h,0,0],oc+d*.93-up*.030*h+[sd*.009,0,0],.0065*h,j,cls="bone",mass=FR["head"]*M*.05))
        w.append("</body>"+"</body>"*cl+"</body>")
        return "\n".join(w)
    def limb(s,sn,o,segs,ref,sd,hind):
        out=[];oo=o;prev=ref;q=s.L["limb"];n0=len(segs)
        for idx,(n,a,b,jn,r,mf,fl) in enumerate(segs):
            j=s.P(a);s.vec[f'{n}.{sn}']=np.asarray(b)-a;out.append(f'<body name="{s.p}_{n}.{sn}" pos="{fmt(j-oo)}">')
            tag=f"{n}.{sn}"
            if jn in ROM:
                t=ang(prev,a,b); lo,hi=ROM[jn]; hi=min(hi+s.extra_rom*(1.6 if jn=='hip' else 1),178); lo=max(lo-s.extra_rom*.5,12); s.rest[f"{s.p}_{tag}"]=(jn,round(t,1))
                u=(np.asarray(prev)-a)[1:];v=(np.asarray(b)-a)[1:]; cr=u[0]*v[1]-u[1]*v[0]   # rotation about +x that closes the angle
                sg=-1 if cr>0 else 1  # +q => flexion
                kp={"hip":620,"stifle":520,"hock":380,"shoulder":520,"elbow":420,"carpus":240}[jn]
                out.append(s.joint(f"{tag}_flex",[sg,0,0],min(t-hi,-1),max(t-lo,1),kp))
                if jn=="hip": out.append(s.joint(f"{tag}_abd",[0,-sd,0],-14,38,360)+s.joint(f"{tag}_rot",[0,0,sd],-18,18,220))
                if jn=="shoulder": out.append(s.joint(f"{tag}_abd",[0,-sd,0],-12,24,320)+s.joint(f"{tag}_rot",[0,0,sd],-12,12,200))
            elif jn=="scap": out.append(s.joint(f"{tag}_glide",[1,0,0],-14 if not s.lamb else -55,14 if not s.lamb else 55,900 if not s.lamb else 300)+s.joint(f"{tag}_abd",[0,-sd,0],-6,8,900))
            else: out.append(s.joint(f"{tag}_flex",[1,0,0],-45,75,60))
            m=mf*s.m; out.append(s.geom(a,b,r,j,cls="bone",mass=m*.35))
            if n in("scap",): out.append(s.geom(np.asarray(a)+[0,.030,.004],b,.005,j,cls="vis")+s.geom(np.asarray(a)+[0,-.024,.004],b,.005,j,cls="vis"))
            aa=np.asarray(a);bb=np.asarray(b); f0,f1=(.12,.80) if idx<2 else (0,1)
            thin=.72 if s.lamb else 1
            if n in("ph_f","ph_h"):
                for c in (1,-1): out.append(f'<geom class="hoof" name="{s.p}_{n}{c}.{sn}" type="capsule" fromto="{fmt(s.P(aa*.35+bb*.65+[c*.008,0,0])-j)} {fmt(s.P(bb+[c*.009,0,.004])-j)}" size="{.0100*s.k:.5f}" mass="{m*.3:.5f}"/>')
            else: out.append(f'<geom class="flesh" {"contype=\"5\"" if s.lamb and n not in("scap","hum") else ""} type="capsule" fromto="{fmt(s.P(aa+(bb-aa)*f0)-j)} {fmt(s.P(aa+(bb-aa)*f1)-j)}" size="{fl*thin*s.k*((.92 if n=='fem' else .8) if s.lamb and idx<2 else 1):.5f}" mass="{m*.65:.5f}"/>')
            oo=j;prev=a
        out.append("</body>"*n0); return "".join(out)
CANAL_MARK=""
def wrap(bodies,acts,extra="",SK='',opt='timestep="0.002" integrator="implicitfast" cone="elliptic"',ground=True):
    a="".join(f'<position name="a_{n}" joint="{n}" kp="{kp:.3f}" ctrlrange="{math.radians(lo):.4f} {math.radians(hi):.4f}" forcerange="{-kp*.45:.2f} {kp*.45:.2f}"/>' for n,kp,lo,hi in acts)
    return f'''<mujoco><compiler angle="degree" autolimits="true" boundmass="1e-5" boundinertia="1e-8"/><option {opt}/><size memory="200M"/>
<visual><global offwidth="1600" offheight="1000"/><quality shadowsize="4096"/><headlight ambient=".35 .35 .35" diffuse=".5 .5 .5"/></visual>
<default><default class="bone"><geom contype="0" conaffinity="0" group="1"/></default><default class="vis"><geom contype="0" conaffinity="0" mass="0" group="1"/></default>
<default class="skull"><geom contype="1" conaffinity="2" group="1" friction="0.6"{SK}/></default><default class="flesh"><geom contype="1" conaffinity="2" group="3" rgba=".9 .55 .5 .18" friction="0.8 .02 .001" solref=".02 1"/></default><default class="hoof"><geom contype="1" conaffinity="2" group="1" rgba=".25 .2 .15 1" friction="1.1 .02 .001"/></default></default>
<asset><texture name="g" type="2d" builtin="checker" rgb1=".80 .80 .78" rgb2=".74 .74 .72" width="256" height="256"/><material name="g" texture="g" texrepeat="8 8"/></asset>
<worldbody><light pos="1 -1 3" dir="-.3 .3 -1" diffuse=".6 .6 .6"/>{'<geom name="ground" type="plane" size="5 5 .1" material="g" contype="2" conaffinity="1" friction="1 .02 .001"/>' if ground else ''}{bodies}</worldbody>
<actuator>{a}</actuator>{extra}</mujoco>'''
