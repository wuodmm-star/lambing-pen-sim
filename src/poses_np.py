import math,random
import numpy as np
class Vector(np.ndarray):
    def __new__(c,v): return np.asarray(v,float).view(c)
    def normalized(s): return s/np.linalg.norm(s)
LIMB=["f_up","f_fore","f_can","f_hoof","h_fem","h_tib","h_met","h_hoof"]
ORDER=["pelvis","spine","chest","neck0","neck1","neck2","head","tail1","tail2"]+[b+"."+s for s in "LR" for b in LIMB]
def d(f,u,s=0): return (f,u,s)
def legs(front, hind, side=None):
    p={}
    for n,v in zip(LIMB,front+hind):
        for s in "LR":
            if side is None or side==s: p[n+"."+s]=v
    return p
F_ST=[d(-.35,-1),d(.12,-1),d(-.03,-1),d(.5,-.8)]; H_ST=[d(.3,-1),d(-.6,-1),d(.1,-1),d(.5,-.8)]
STAND={**legs(F_ST,H_ST)}
def neck(a,b,c,h,side=0): return dict(neck0=d(*a,side*.3),neck1=d(*b,side*.7),neck2=d(*c,side),head=d(*h,side*1.0))
N_UP=neck((1,.35),(.8,.8),(.6,1),(1,-.55)); N_LOW=neck((1,-.1),(1,-.35),(1,-.55),(.75,-1)); N_EAT=neck((1,-.55),(.8,-1),(.7,-1),(.45,-1))
N_MID=neck((1,.15),(1,.35),(1,.35),(1,-.7))
def back(side): return dict(neck0=d(.8,.3,side*.8),neck1=d(.1,.5,side*1),neck2=d(-.6,.2,side*1),head=d(-1,-.5,side*.45))
# front legs folded under the chest, hind legs folded forward
F_FOLD=[d(-.45,-.7,.25),d(1,-.12,.15),d(-1,-.05,.05),d(-.9,-.1,.05)]; H_FOLD=[d(.75,-.45,.5),d(-.9,-.35,.35),d(1,-.08,.15),d(.9,-.2,.1)]
SUIT=dict(tail1=d(-.6,-.8),tail2=d(-.2,-1)); RAISE=dict(tail1=d(-.9,.5),tail2=d(-1,.1))
STERNAL={**legs(F_FOLD,H_FOLD),**N_UP,**SUIT}
# flat on the side, legs pushed out stiffly, neck stretched = hard contraction
F_OUT=[d(-.1,-1),d(.45,-1),d(.35,-1),d(.6,-.8)]; H_OUT=[d(.15,-1),d(-.5,-1),d(-.15,-1),d(.3,-1)]
LATERAL={**legs(F_OUT,H_OUT),**neck((1,.2),(1,.35),(1,.45),(1,.35)),**RAISE}
LATERAL_REST={**legs([d(-.3,-1),d(.6,-.8),d(-.5,-1),d(-.3,-1)],[d(.5,-.9),d(-.6,-.9),d(.5,-1),d(.6,-.8)]),**neck((1,0),(1,.05),(1,.1),(1,-.35)),**SUIT}
SQUAT={**legs([d(-.4,-1),d(.25,-1),d(.05,-1),d(.5,-.8)],[d(.75,-.8),d(-.95,-.75),d(.35,-1),d(.5,-.8)]),**N_LOW,**RAISE,"spine":d(1,.25),"chest":d(1,-.2)}
KNEEL={**legs([d(-.5,-1),d(.35,-1),d(-1,-.12),d(-.9,-.1)],[d(.45,-1),d(-.7,-1),d(.25,-1),d(.5,-.8)]),**N_LOW}
# lamb coming out: front feet and head stretched forward together ("diving")
DIVE={**legs([d(.8,-.5),d(1,-.15),d(1,-.05),d(1,-.05)],[d(-.8,-.5),d(-1,-.2),d(-1,-.1),d(-1,-.1)]),**neck((1,.05),(1,.05),(1,.05),(1,-.15)),"tail1":d(-1,-.2),"tail2":d(-1,-.2)}
LAMB_FLAT={**legs([d(.1,-1),d(.7,-.8),d(.1,-1),d(.4,-.8)],[d(.4,-1),d(-.5,-1),d(.3,-1),d(.4,-.8)]),**neck((1,-.05),(1,-.05),(1,0),(1,-.4)),**SUIT}
def walk(ph):
    p={}
    for s,o in (("L",0),("R",math.pi)):
        a=math.sin(ph+o); up=max(0,math.cos(ph+o))
        p.update(legs([d(-.35+.35*a,-1),d(.12+.35*a+.5*up,-1),d(-.03+.3*a-.9*up,-1),d(.4-.8*up,-.8)],[],s))
        a=-a; up=max(0,-math.cos(ph+o)); q=[d(.3+.35*a+.2*up,-1),d(-.6+.2*a-.3*up,-1),d(.1+.35*a+.1*up,-1),d(.5-.4*up,-.8)]
        for n,v in zip(LIMB[4:],q): p[n+"."+s]=v
    return {**p,**N_MID}
PAW=lambda s,a: {**STAND,**legs([d(.35,-1),d(.9,-.35-.4*a),d(.1-.9*a,-1),d(-.3,-1)],[],s),**N_LOW}
def mix(a,b,t):
    r={}
    for k in set(a)|set(b):
        if k in a and k in b: r[k]=tuple(x*(1-t)+y*t for x,y in zip(Vector(a[k]).normalized(),Vector(b[k]).normalized()))
        else: r[k]=a.get(k,b.get(k))
    return r
def jitter(p,rng,s=.07): return {k:tuple(x+rng.gauss(0,s) for x in Vector(v).normalized()) for k,v in p.items()}

REN={"scap":"scap","f_up":"hum","f_fore":"rad","f_can":"mc","f_hoof":"ph_f","h_fem":"fem","h_tib":"tib","h_met":"mt","h_hoof":"ph_h"}
def conv(p):
    """skin-pose names -> anatomical names; the neck directions are spread over C1-C7"""
    r={}
    for k,v in p.items():
        b=k.split(".")
        if b[0] in REN: r[REN[b[0]]+"."+b[1]]=v
    if "neck0" in p:
        for i,n in zip(range(7,0,-1),["neck0","neck0","neck1","neck1","neck1","neck2","neck2"]): r[f"C{i}"]=p[n]
    if "head" in p: r["head"]=p["head"]
    return r
DIVE=conv({**legs([d(1,-.35),d(1,.12),d(1,.06),d(1,0)],[d(-.85,-.5,.12),d(-1,.10,.02),d(-1,.10,.0),d(-1,0,0)]),**neck((1,-.25),(1,-.55),(1,-.45),(1,.02))})
DIVE={**{f'scap.{q}':d(.85,-.55) for q in 'LR'},**DIVE}
def LEG_BACK(s): return {'scap.'+s:d(-.05,-1),**conv(legs([d(-1,-.3),d(-1,-.08),d(-1,.12),d(-1,.1)],[],s))}
HEAD_BACK=conv(dict(neck0=d(.6,0,.8),neck1=d(-.1,0,1),neck2=d(-.8,0,.6),head=d(-1,0,.05)))
HIPS_FLEXED={k:v for k,v in conv(legs(F_ST,[d(.9,-.45),d(1,-.1),d(1,.0),d(1,0)])).items() if k.split('.')[0] in('fem','tib','mt','ph_h')}
