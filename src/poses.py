"""Pose library. Every bone gets a direction in the animal's own frame:
F = towards the nose, U = up, S = out to the side (mirrored for left / right limbs).
A pose is a dict bone -> (F, U, S); missing bones keep their rest direction."""
import math, random
from mathutils import Vector, Matrix, Quaternion, Euler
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
def world(v,bone):
    side=(1 if bone.endswith(".L") else -1) if bone[-2:] in (".L",".R") else 1
    return Vector((v[2]*side,-v[0],v[1])).normalized()
def solve(arm,pose):
    """rotation of every bone away from its rest orientation (3x3 matrices, animal frame)"""
    B=arm.data.bones; G={"root":Matrix.Identity(3)}
    for n in ORDER:
        b=B[n]; gp=G[b.parent.name]; dp=gp@(b.tail_local-b.head_local).normalized()
        G[n]=dp.rotation_difference(world(pose[n],n)).to_matrix()@gp if n in pose else gp
    return G
def place(arm,G,scale=None,pelvis=None):
    """scale: bone -> (length factor, width factor); children keep their own size. pelvis: wanted position of the pelvis joint"""
    B=arm.data.bones; H={}; root=B["root"]; H["root"]=root.head_local.copy(); G={**G,"root":G.get("root",Matrix.Identity(3))}; arm.pose.bones["root"].matrix_basis=Matrix.Identity(4)
    for n in ORDER:
        b=B[n]; par=b.parent.name; ps=(scale or {}).get(par,(1,1)); off=b.head_local-b.parent.head_local
        # offset inside the parent, stretched with the parent's scale
        Rp=b.parent.matrix_local.to_3x3(); lo=Rp.transposed()@off; lo=Vector((lo.x*ps[1],lo.y*ps[0],lo.z*ps[1])); H[n]=H[par]+G[par]@(Rp@lo)
        if pelvis is not None and par=="root": H[n]=Vector(pelvis)
    T={}
    for n in ORDER:
        s=(scale or {}).get(n,(1,1)); T[n]=Matrix.Translation(H[n])@((G[n]@B[n].matrix_local.to_3x3())@Matrix.Diagonal((s[1],s[0],s[1]))).to_4x4()
    for n in ORDER:
        b=B[n]; par=b.parent.name; TP=T[par] if par!="root" else root.matrix_local
        arm.pose.bones[n].matrix_basis=(b.parent.matrix_local.inverted()@b.matrix_local).inverted()@TP.inverted()@T[n]
    return H
def apply(arm,pose,scale=None): return place(arm,solve(arm,pose),scale)
LAMB_SCALE={"pelvis":(.80,.72),"spine":(.85,.70),"chest":(.85,.72),"neck0":(.95,.75),"neck1":(1,.80),"neck2":(1,.85),"head":(1.12,1.18),"tail1":(1.0,.7),"tail2":(1.0,.7),
 **{b+"."+s:v for s in "LR" for b,v in {"f_up":(1.1,.85),"f_fore":(1.45,1.0),"f_can":(1.5,1.05),"f_hoof":(1.15,1.1),"h_fem":(1.1,.8),"h_tib":(1.35,.95),"h_met":(1.5,1.05),"h_hoof":(1.15,1.1)}.items()}}
