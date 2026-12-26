"""A pen of ewes that live on their own. Every animal is an independent agent with its own drives and character.
Which ewe lambs, when, and whether it goes wrong is hidden in the truth file.
python src/pen_sim.py <seed> <hours> <out prefix> [births] -> <out>.npz (state of every animal each second), <out>_truth.json
Rates: Gebhard 2026 (last 3 h: 16.5 lying bouts, 7.5 circling, 10 pawing, 12 head-up, 41 contraction bouts), licking starts after a median of
14.5 s, licking bout 51 min; 92 % lamb lying down; twin gap 55 min; birth course from the skeleton simulation (runs/lib)."""
import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))+"/"
import sys, json, math, glob, os, random
import numpy as np
sys.path.insert(0,ROOT+"src"); import limp_use as LU, bodies as BO
POSES=["STAND","WALK","EAT","LOOKBACK","PAW","SQUAT","KNEEL","STERNAL","STERNAL_LOW","LATERAL","LATERAL_REST","HEADUP","LICK","LAMB_FLAT","LAMB_STERNAL","LAMB_STAND","LAMB_WALK","LAMB_TRY","LAMB_NURSE","FEED"]
PI={n:i for i,n in enumerate(POSES)}
FLAT={PI["LATERAL"],PI["LATERAL_REST"]}; DOWN={PI[x] for x in("KNEEL","STERNAL","STERNAL_LOW","LATERAL","LATERAL_REST","LAMB_FLAT","LAMB_STERNAL","LAMB_TRY")}; STEP={PI[x] for x in("STAND","WALK","LAMB_STAND","LAMB_WALK")}
F=["x","y","hd","pa","pb","bl","roll","ph","look","strain","part_s","lib","wet","blood","on"]
FI={n:i for i,n in enumerate(F)}
def load_lib():
    L=[]
    for f in sorted(glob.glob(ROOT+"runs/lib/birth_*.json")):
        r=json.load(open(f)); L.append(dict(file=os.path.basename(f),case=r["case"],born=r["born_s"] if r["born_s"] and r["born_s"]>0 else None,last=r["T"][-1][0]))
    return L
def wrap(a): return (a+math.pi)%(2*math.pi)-math.pi
def pts(x,y,h,l=.33): c,q=math.cos(h)*l,math.sin(h)*l; return ((x+c,y+q),(x,y),(x-c,y-q))
def bodyd(P,o):
    """distance to the body (three points along the back) of another ewe and the direction away from it"""
    b=(9.,0.,0.)
    for u,v in pts(o.x,o.y,o.hd):
        for x,y in P:
            d=math.hypot(x-u,y-v)
            if d<b[0]: b=(d,(x-u)/(d+1e-6),(y-v)/(d+1e-6))
    return b
def lognorm(r,med,s): return med*math.exp(r.gauss(0,s))
def contraction(real,phase=0):
    p=((real+phase)%90.)/90.; env=math.sin(math.pi*p/.67)**2 if p<.67 else 0.
    return env,max(0,math.sin(2*math.pi*real/6.5))**.7*env
class Pen:
    def __init__(s,seed,hours,births=None,old_lambs=0,n=None,kinds=None,updown=0.):
        r=s.r=random.Random(seed); s.t=0; s.updown=updown; s.T=int(hours*3600); s.lib=load_lib()
        s.W=r.uniform(8.,15.); s.D=r.uniform(6.,10.); s.n=n or max(25,min(85,int(s.W*s.D/r.uniform(1.1,1.8))))
        s.rack=r.choice(["back","left","right"]) if s.n<40 else r.choice(["back,left","back,right","left,right"]); s.water=(r.choice([.5,s.W-.5]),.5)
        s.kinds=kinds or r.choice([["white"]]*4+[["white","black"]]*4+[["white","white","white","black"]]*3+[["black"]]*2+[["white","black","goat"],["goat"]])
        s.A=[]; s.truth=[]; s.log=[]; s.w=None; s.E=None; s.box=s.furniture()
        for i in range(s.n): s.A.append(Ewe(s,i,r.choice(s.kinds)))
        k=births if births is not None else min(s.n,np.random.default_rng(seed+7).poisson(max(1.3,.035*s.n*hours/5)))
        for e in r.sample(s.A,k): e.plan(r)
        for i in range(old_lambs):
            m=r.choice(s.A[:s.n]); l=Lamb(s,m,m.x+r.uniform(-.4,.4),m.y+r.uniform(-.4,.4),r.uniform(-3,3),age=r.uniform(3600,40000)); m.lambs.append(l); s.A.append(l)
        for _ in range(60): s.contact(np.array([[a.x,a.y,a.hd] for a in s.A]),True)             # sort out the random start
    def furniture(s):
        """same places as in the renderer: troughs along the walls, bucket"""
        B=[]
        for k in s.rack.split(","): B.append((.4,s.W-.4,s.D-.42,s.D-.08,.20,3) if k=="back" else (.08,.42,.6,s.D-.4,.20,0) if k=="left" else (s.W-.42,s.W-.08,.6,s.D-.4,.20,1))
        b=min(max(s.water[0],.25),s.W-.25); B.append((b-.17,b+.17,.11,.45,.30,-1)); return np.array(B,float)
    def trough(s,c): return min(math.hypot(max(b[0]-c[0],0,c[0]-b[1]),max(b[2]-c[1],0,c[1]-b[3])) for b in s.box[:-1])
    def rack_spot(s,r,me=None):
        """a place at a trough where the body fits; the front feet stay outside, the head hangs over it"""
        C=[]
        for _ in range(14):
            k=r.choice(s.rack.split(",")); d=.42+.43*(me.size if me else 1)
            C.append((r.uniform(.8,s.W-.8),s.D-d,math.pi/2) if k=="back" else (d,r.uniform(1.,s.D-.8),math.pi) if k=="left" else (s.W-d,r.uniform(1.,s.D-.8),0.))
        if me is None: return C[0]
        f=s.fit(me,"FEED",C); return min(zip(f,C),key=lambda q:max(q[0],.03)+.012*math.hypot(q[1][0]-me.x,q[1][1]-me.y))[1]
    def run(s):
        out=np.zeros((s.T,s.n*3+8,len(F)),np.float32); s.E=None
        while s.t<s.T:
            q0=np.array([[a.x,a.y,a.hd] for a in s.A]); m=len(s.A)
            for a in list(s.A): a.step()
            s.contact(np.vstack([q0,np.array([[a.x,a.y,a.hd] for a in s.A[m:]]).reshape(-1,3)]))
            k=min(len(s.A),out.shape[1]); out[s.t,:k]=s.rows[:k]                 # exactly the pose that was checked for contact
            s.t+=1
        return out[:,:len(s.A)]
    def discs(s,L,over=None):
        """local discs of the animals in L in their present pose (or in the pose `over`: name, side, birth ground)"""
        n=len(L); E=np.zeros((n,BO.NE,5)); st=[a.state() for a in L]; s.last=st; pa=np.array([int(q[3]) for q in st]); pb=np.array([int(q[4]) for q in st]); bl=np.array([q[5] for q in st]); sd=np.array([1 if q[6]>=0 else 0 for q in st]); zone=np.array([1. if a.part>=0 and a.pa in FLAT else 0. for a in L])
        if over: pa[:]=pb[:]=PI[over[0]]; bl[:]=0; sd[:]=1 if over[1]>=0 else 0; zone[:]=over[2]
        BO.shapes(BO.TAB,BO.OFF,BO.CNT,BO.MODE,np.array([a.rig for a in L]),pa,pb,bl,np.array([a.var for a in L]),sd,np.array([float(q[7]) for q in st]),np.array([float(q[8]) for q in st]),np.array([a.size for a in L]),np.array([a.fat for a in L]),zone,E); return E
    def contact(s,q0,calm=False):
        A=s.A; n=len(A); E1=s.discs(A); rows=np.array(s.last,float); E0=E1.copy() if s.E is None else np.concatenate([s.E,E1[len(s.E):]]); q1=np.array([[a.x,a.y,a.hd] for a in A])
        down=np.array([a.pa in DOWN for a in A]); mid=np.array([a.pa==PI['KNEEL'] or a.pb==PI['KNEEL'] for a in A]); birth=np.array([a.part>=0 for a in A]); lamb=np.array([a.rig>1 for a in A]); new=np.array([l and a.pa==PI["LAMB_FLAT"] and a.wet>.95 for a,l in zip(A,lamb)])
        im=np.where(new,.06,np.where(birth&down,.05,np.where(mid,.5,np.where(down,np.where(lamb,.15,.03),1.)))); cap=np.where(new,.006,np.where(birth&down,.004,np.where(mid,.08,np.where(down,np.where(lamb,.02,.006),.70))))
        if calm: im[:]=1.; cap[:]=9.
        q=BO.solve(q0,q1,E0,E1,im,cap,s.W,s.D,s.box,1 if calm else 4,40 if calm else 10)
        for k,a in enumerate(A): h=math.hypot(q[k,0]-q1[k,0],q[k,1]-q1[k,1]); a.x,a.y,a.hd=float(q[k,0]),float(q[k,1]),wrap(float(q[k,2])); a.shift=0. if down[k] else h+.3*abs(wrap(q[k,2]-q1[k,2])); a.ph+=0. if down[k] or a.pa not in STEP else a.shift*6; a.moved=.6*a.moved+.4*math.hypot(q[k,0]-q0[k,0],q[k,1]-q0[k,1]); a.pushed=.9*a.pushed+(h if down[k] else 0.)
        rows[:,:2]=q[:,:2]; rows[:,2]=[a.hd for a in A]; s.rows=rows; s.E=E1; s.w=np.zeros((n,BO.NE,5)); [BO.world(E1[k],a.x,a.y,a.hd,s.w[k]) for k,a in enumerate(A)]; s.soft=~down
    def fit(s,me,pose,C,side=1,birth=0.,mate=None):
        """how deep would `me` stick in something in this pose at the places C"""
        if s.w is None: return [0.]*len(C)
        i=s.A.index(me); j=s.A.index(mate) if mate in s.A else -1; n=len(s.w); return BO.fits(s.discs([me],(pose,side,birth))[0],i,np.array(C,float),s.w,np.ones(n,np.bool_),s.W,s.D,s.box,j).tolist()
class Animal:
    def __init__(s,p,x,y,hd): s.p=p;s.x=x;s.y=y;s.hd=hd;s.pa=s.pb=PI["STAND"];s.bl=0.;s.roll=0.;s.ph=0.;s.look=0.;s.strain=0.;s.part=-1.;s.lib=-1;s.wet=0.;s.blood=0.;s.side=1;s.r=random.Random(p.r.random());s.moved=1.;s.pushed=0.;s.size=1.;s.fat=1.1;s.rig=0;s.var=len(p.A)%4; s.g=s.main()
    shift=0.
    def state(s):
        W=PI["WALK"] if isinstance(s,Ewe) else PI["LAMB_WALK"]; st=s.shift>.05 and POSES[s.pa] in("STAND","EAT","FEED","LOOKBACK","LAMB_STAND")       # giving way = stepping aside
        return [s.x,s.y,s.hd,W if st else s.pa,W if st else s.pb,s.bl,s.roll,s.ph,s.look,s.strain,s.part,s.lib,s.wet,s.blood,1]
    def step(s): next(s.g)
    def pose(s,a,b=None,bl=0.): s.pa=PI[a]; s.pb=PI[b or a]; s.bl=bl
    def hold(s,sec,stop=None):
        for _ in range(int(sec)):
            if stop and stop(): return
            yield
    def trans(s,a,b,sec,r0=None,r1=None):
        for i in range(int(sec)):
            q=(i+1)/sec; s.pose(a,b,q)
            if r0 is not None: s.roll=r0+(r1-r0)*q
            yield
        s.pose(b)
    def goto(s,x,y,tol=.18,walk="WALK",v=.45,stand="STAND",tmax=45,rad=.40,ignore=None):
        """walk there around the others: finds a way between the lying ones, gives up when nothing moves any more"""
        P=s.p; big=walk=="WALK"; stuck=0; wy=None
        for k in range(tmax):
            dx,dy=x-s.x,y-s.y; d=math.hypot(dx,dy)
            if d<tol: break
            w=math.atan2(dy,dx)
            if P.w is not None and s in P.A and d>.35:
                if k%2==0 or wy is None: wx,wy,_=BO.route(s.x,s.y,x,y,P.A.index(s),P.w,P.soft,P.W,P.D,P.box,.20 if big else .09,.75 if big else .35)
                w=math.atan2(wy-s.y,wx-s.x)
            e=wrap(w-s.hd); s.hd=wrap(s.hd+max(-.7,min(.7,e))); sp=v*max(0,math.cos(e))*min(1,d/.4+.3); s.x+=math.cos(s.hd)*sp; s.y+=math.sin(s.hd)*sp; s.ph+=sp/.695*2*math.pi*(1 if big else 1.9)
            s.pose(walk); yield
            stuck=stuck+1 if s.moved<.07 else 0
            if stuck>11: break
        s.pose(stand)
    def turn(s,hd,sec=6,walk="WALK",stand="STAND"):
        for _ in range(sec):
            e=wrap(hd-s.hd)
            if abs(e)<.12: break
            s.hd=wrap(s.hd+max(-.6,min(.6,e))); s.ph+=1.2; s.pose(walk); yield
        s.pose(stand)
class Ewe(Animal):
    def __init__(s,p,i,kind):
        r=p.r
        best=(-1,)
        for _ in range(150):
            x,y,h=r.uniform(.6,p.W-.6),r.uniform(.6,p.D-.7),r.uniform(-3.1,3.1); d=min([bodyd(pts(x,y,h),o)[0] for o in p.A]+[9.])
            if d>best[0]: best=(d,x,y,h)
            if d>.5: break
        super().__init__(p,*best[1:]); s.i=i;s.kind=kind;s.hunger=s.r.uniform(0,1);s.thirst=s.r.uniform(0,1);s.tired=s.r.uniform(0,1.3)
        s.size=s.r.uniform(.92,1.08); s.fat=s.r.uniform(1.,1.22); s.rig=1 if kind=='goat' else 0; s.calm=s.r.uniform(.6,1.5); s.greedy=s.r.uniform(.6,1.4); s.lab=None; s.lambs=[]; s.lying=False; s.mother=False; s.last=None
    def plan(s,r):
        P=s.p; stage2=r.uniform(.12,.88)*P.T; bad=r.random()<.22
        c=(r.choice(["head_back","one_leg_back","both_legs_back","breech","posterior","oversize","cervix"]) if bad else "normal"); C=[i for i,l in enumerate(P.lib) if l["case"]==c and (c!="normal" or l["born"])]
        s.lab=dict(t0=stage2-lognorm(r,85,.35)*60,t2=stage2,lib=r.choice(C),twin=r.random()<.33,stand=False,stuck_part=None)
        if P.updown: q=random.Random(P.T*31+s.i*7+int(stage2)); s.lab["down"]=lognorm(q,45,.7) if q.random()<P.updown else None      # seconds on her side at a time; the real ewe 308 (Tjotta): median 25 s before her first lamb, 65 s before the second, 14 and 6 times
    def due(s): return s.lab is not None and s.p.t>=s.lab["t0"]
    def main(s):
        if s.r.random()<.55: s.lying=True; s.pose(s.r.choice(["STERNAL","STERNAL","STERNAL_LOW"])); yield from s.lie_bout(s.r.uniform(60,2400)); yield from s.get_up()
        while True:
            if s.due() and not s.lab.get("done"): yield from s.labour(); continue
            if s.mother: yield from s.mothering(); continue
            yield from s.live()
    def bothered(s): return s.due() or s.pushed>.05
    def tick(s): s.hunger+=1/10800*s.greedy; s.thirst+=1/16000; s.tired+=(1/7000 if not s.lying else -1/3000)
    def step(s):
        s.tick(); super().step()
    def roomy(s,birth=False):
        """before she lies down: a place where the whole lying body fits; in labour lying flat, with free ground behind her for the lamb"""
        r=s.r; P=s.p; pose="LATERAL" if birth else "STERNAL"; z=1. if birth else 0.
        for k in range(3):
            C=[(s.x,s.y,s.hd+a) for a in(0,-1.2,-.6,.6,1.2)]+[(min(P.W-.5,max(.5,s.x+r.uniform(-2.5,2.5)*(1+k*.6))),min(P.D-.5,max(.5,s.y+r.uniform(-2.5,2.5)*(1+k*.6))),r.uniform(-3.1,3.1)) for _ in range(60)]
            f=[q+(.12 if P.trough(c)<.95 else 0) for q,c in zip(P.fit(s,pose,C,1,z),C)]; g=[q+(.12 if P.trough(c)<.95 else 0) for q,c in zip(P.fit(s,pose,C,-1,z),C)] if birth else f; b=min(range(len(C)),key=lambda i:max(.02,min(f[i],g[i]))+.012*math.hypot(C[i][0]-s.x,C[i][1]-s.y)+.004*abs(wrap(C[i][2]-s.hd))); s.side=1 if f[b]<=g[b] else -1
            if b: yield from s.goto(C[b][0],C[b][1],tol=.12,tmax=22); yield from s.turn(wrap(C[b][2]))
            if min(P.fit(s,pose,[(s.x,s.y,s.hd)],1,z)[0],P.fit(s,pose,[(s.x,s.y,s.hd)],-1,z)[0])<(.10 if birth else .06): return True
        return False
    # ordinary life ---------------------------------------------------------------
    def live(s):
        r=s.r; night=1.25; c=[(s.hunger*1.0+r.gauss(0,.15),"eat"),(s.thirst*.8+r.gauss(0,.15),"drink"),(s.tired*night*s.calm+r.gauss(0,.15),"lie"),(.55+r.gauss(0,.2),"stand"),(.35+r.gauss(0,.2),"walk"),(.12+r.gauss(0,.18),"squat")]; a=max(c)[1]
        if a=="eat":
            x,y,h=s.p.rack_spot(r,s); yield from s.goto(x,y,tol=.10,tmax=60); yield from s.turn(h); near=math.hypot(s.x-x,s.y-y)<.40; T=lognorm(r,700,.5) if near else r.uniform(5,40)
            for _ in range(int(T)):
                s.pose(("FEED" if (s.p.t//17+s.i)%5 else "STAND") if near else "STAND"); s.hunger=max(0,s.hunger-(1/900 if near else 0)); s.ph=s.p.t*.8
                if near: s.x+=max(-.03,min(.03,x-s.x)); s.y+=max(-.03,min(.03,y-s.y)); s.hd=wrap(s.hd+max(-.1,min(.1,wrap(h-s.hd))))       # keeps her place at the trough
                if s.due(): return
                yield
        elif a=="drink":
            bx=min(max(s.p.water[0],.25),s.p.W-.25); C=[(bx+.80*math.cos(q),.28+.80*math.sin(q),wrap(q+math.pi)) for q in [r.uniform(.15,2.99) for _ in range(12)]]; f=s.p.fit(s,"FEED",C); x,y,h=C[int(np.argmin(f))]; yield from s.goto(x,y,tol=.10); yield from s.turn(h); near=math.hypot(s.x-x,s.y-y)<.30
            if not near: s.thirst*=.7
            for _ in range(int(r.uniform(20,60)) if near else 5): s.pose("FEED" if near else "STAND"); s.thirst=max(0,s.thirst-(1/30 if near else 0)); yield
        elif a=="lie":
            if (yield from s.lie_down(paw=r.random()<.45)): yield from s.lie_bout(lognorm(r,2100,.55)); yield from s.get_up()
        elif a=="stand": s.pose("STAND"); s.look=r.uniform(-.8,.8); yield from s.hold(lognorm(r,150,.8),s.due); s.look=0
        elif a=="walk": yield from s.goto(r.uniform(.6,s.p.W-.6),r.uniform(.6,s.p.D-.7))
        else: yield from s.urinate()
    def urinate(s): yield from s.trans("STAND","SQUAT",2); yield from s.hold(s.r.uniform(6,14)); yield from s.trans("SQUAT","STAND",2)
    def paw(s,n):
        for k in range(int(n)): s.pose("PAW"); s.side=1 if (k//5)%2 else -1; s.ph=k*2.6; yield
        s.pose("STAND")
    def lie_down(s,paw=False):
        lab=s.lab is not None and s.p.t>=s.lab['t0'] and not s.lab.get('done'); ok=yield from s.roomy(lab)
        if not ok and not lab: s.pose('STAND'); yield from s.hold(s.r.uniform(20,90)); return False
        if paw: yield from s.paw(s.r.uniform(4,10))
        yield from s.trans("STAND","KNEEL",3); yield from s.trans("KNEEL","STERNAL",3); s.lying=True; return True
    def get_up(s):
        if s.pa in(PI["LATERAL"],PI["LATERAL_REST"]): yield from s.roll_back()
        yield from s.trans("STERNAL","KNEEL",2); yield from s.trans("KNEEL","STAND",2); s.lying=False; s.roll=0; s.pose("STAND")
    def flat_room(s,birth=0.):
        f={q:s.p.fit(s,"LATERAL",[(s.x,s.y,s.hd)],q,birth)[0] for q in(-1,1)}; s.side=min(f,key=lambda q:max(f[q],.02)+s.r.uniform(0,.01)); return f[s.side]
    def roll_over(s,to="LATERAL_REST",birth=0.): s.flat_room(birth); yield from s.trans("STERNAL",to,3,0,s.side)
    def roll_back(s): yield from s.trans(POSES[s.pa],"STERNAL",3,s.roll,0); s.roll=0
    def lie_bout(s,T):
        t1=s.p.t+T
        while s.p.t<t1 and not s.due():
            u=s.r.random()
            if s.pushed>.05: break                                              # crowded: she gets up and looks for another place
            if u<.05 and s.flat_room()<.05: yield from s.roll_over(); yield from s.hold(lognorm(s.r,80,.6),s.bothered); yield from s.roll_back()
            else: s.pose("STERNAL" if u<.33 else "STERNAL_LOW"); s.look=s.r.uniform(-.7,.7); yield from s.hold(s.r.uniform(60,500),s.bothered)
        s.look=0; s.pose("STERNAL"); yield
    # labour ----------------------------------------------------------------------
    def strain_lying(s,T,off,p_flat=.75,parts=None):
        """lying with contractions; stops when T is over or the lamb is out"""
        flat=s.r.random()<p_flat
        if flat: yield from s.roll_over("LATERAL_REST",1. if parts else 0.)
        for _ in range(int(T)):
            env,st=contraction(s.p.t,off); s.strain=max(env*.55,st if parts else 0)          # early labour: the womb contracts; pushing with the belly begins when the lamb is driven out
            if flat: s.pose("LATERAL_REST","LATERAL",min(1,1.1*s.strain))
            else: s.pose("STERNAL","HEADUP",min(1,s.strain)) if False else s.pose("STERNAL"); s.look=s.strain*.2
            if parts and parts(): s.strain=0; return True
            yield
        s.strain=0
        if flat: yield from s.roll_back()
        return False
    def circle(s):
        h0=s.hd; d=s.r.choice([-1,1])
        for k in range(int(s.r.uniform(8,20))): s.hd=wrap(s.hd+d*.42); s.x+=math.cos(s.hd)*.12; s.y+=math.sin(s.hd)*.12; s.ph+=1.4; s.pose("WALK"); yield
        s.pose("STAND")
    def restless(s,q):
        r=s.r; u=r.random()
        if u<.20: yield from s.paw(r.uniform(4,14))
        elif u<.34: yield from s.circle()
        elif u<.50: s.pose("LOOKBACK"); s.side=r.choice([-1,1]); yield from s.hold(r.uniform(4,15))
        elif u<.66: s.pose("HEADUP"); yield from s.hold(r.uniform(4,12))
        elif u<.74: yield from s.urinate()
        elif u<.86: s.pose("EAT"); yield from s.hold(r.uniform(5,25))      # sniffing the ground
        else: yield from s.goto(r.uniform(.6,s.p.W-.6),r.uniform(.6,s.p.D-.7))
        s.pose("STAND"); yield from s.hold(r.uniform(5,60*(1.4-q)))
    def labour(s):
        r=s.r; L=s.lab; P=s.p; off=r.uniform(0,90); T0=L["t0"]; rec=dict(ewe=s.i,kind=s.kind,signs_from=int(T0),stage2=int(L["t2"]),case=P.lib[L["lib"]]["case"],born=[],lib=P.lib[L["lib"]]["file"]); P.truth.append(rec)
        if s.lying: yield from s.get_up()
        # quiet corner
        cx=r.choice([.7,P.W-.7]); cy=r.choice([.8,P.D-1.1]);
        if r.random()<.6: yield from s.goto(cx,cy)
        while P.t<L["t2"]:
            q=(P.t-T0)/max(1,L["t2"]-T0)
            for _ in range(r.randint(1,3)): yield from s.restless(q)
            yield from s.lie_down(paw=r.random()<.6); yield from s.strain_lying(min(lognorm(r,150+260*q,.6),max(20,L["t2"]-P.t+30)),off,.25+.5*q)
            if P.t<L["t2"]: yield from s.get_up()
        k=0
        while True:
            yield from s.deliver(L["lib"],off,rec,L["stand"]); k+=1
            if not rec["born"]: return
            if L["twin"] and k==1:
                t3=P.t+max(600,lognorm(r,3300,.45)); s.mother=True
                while P.t<t3: yield from s.mothering()
                C=[i for i,l in enumerate(P.lib) if l["case"]=="normal" and l["born"]]; L["lib"]=r.choice(C); L["stand"]=False
            else: break
        L["done"]=True; s.mother=True
    def deliver(s,lib,off,rec,standing):
        r=s.r; P=s.p; l=P.lib[lib]; s.lib=lib; t0=P.t; born=l["born"]; rec.setdefault("stage2_real",[]).append(t0)
        def out():
            s.part=P.t-t0; return born is not None and s.part>=born
        while True:
            if standing and s.lying: yield from s.get_up()
            if not standing:
                if not s.lying: yield from s.lie_down(paw=r.random()<.3)
                tired=max(.3,1-(P.t-t0)/9000); m=s.lab.get("down"); T=lognorm(r,m,.6) if m else lognorm(r,330/tired,.5)
                if born: T=min(T,max(10,born-(P.t-t0)+5)) if born-(P.t-t0)<240 else T
                done=yield from s.strain_lying(T,off,1.,out)
                if done: break
            else:
                s.pose("SQUAT"); done=False
                for _ in range(120):
                    s.strain=contraction(P.t,off)[1]
                    if out(): done=True; break
                    yield
                if done: break
            if not standing and (born is None or born-(P.t-t0)>90):
                yield from s.get_up();
                for _ in range(int(lognorm(r,75,.6) if s.lab.get("down") else r.uniform(15,70))):
                    out(); s.pose("STAND" if r.random()<.6 else "LOOKBACK"); yield
                if r.random()<.4: yield from s.circle(); out()
            if P.t>=P.T-1: yield
        # the lamb is out
        s.part=-1; ml=s.lib; s.lib=-1; s.blood=1.; s.strain=0
        a=s.hd+math.pi; lx,ly=LU.drop(s.x,s.y,s.hd,s.side,s.kind,ml,l["file"]); b=Lamb(P,s,min(P.W-.12,max(.12,lx)),min(P.D-.12,max(.12,ly)),a); b.lib=ml; b.size=LU.lamb_scale(ml); b.side=b.roll=s.side; s.lambs.append(b); P.A.append(b); rec["born"].append(int(P.t));
        yield from s.hold(min(240,lognorm(r,14.5,1.0)))
        if s.lying: yield from s.get_up()
    def mothering(s):
        r=s.r; b=s.lambs[-1]; age=s.p.t-b.born
        if age<3100*s.calm or r.random()<.35:
            C=[(b.x+.80*math.cos(a),b.y+.80*math.sin(a),wrap(a+math.pi)) for a in [r.uniform(-3.1,3.1) for _ in range(14)]]; f=s.p.fit(s,'LICK',C,mate=b); x,y,_=C[min(range(14),key=lambda i:max(f[i],.02)+.03*math.hypot(C[i][0]-s.x,C[i][1]-s.y))]
            if math.hypot(s.x-b.x,s.y-b.y)>1. or r.random()<.1: yield from s.goto(x,y,tol=.1,tmax=14)
            yield from s.turn(math.atan2(b.y-s.y,b.x-s.x));
            for _ in range(int(lognorm(r,70,.6))): s.pose("LICK"); s.ph=s.p.t*2.1; yield
            s.pose("STAND" if r.random()<.7 else "LOOKBACK"); yield from s.hold(r.uniform(3,20))
        else: yield from s.live()
class Lamb(Animal):
    def __init__(s,p,m,x,y,hd,age=0):
        super().__init__(p,x,y,hd); s.m=m; s.kind=m.kind; s.rig=3 if m.kind=='goat' else 2; s.size=s.r.uniform(.46,.56); s.born=p.t-age; s.lying=True; s.side=s.r.choice([-1,1]); s.roll=s.side; s.pose("LAMB_FLAT"); s.old=age; s.wet=math.exp(-age/2400.)      # wet from the very first second
    def step(s): s.wet=math.exp(-(s.p.t-s.born)/2400.); super().step()
    def main(s):
        r=s.r
        if not s.old:
            t_st=lognorm(r,900,.45); s.pose("LAMB_FLAT")
            for k in range(int(lognorm(r,170,.5))): s.bl=0; s.ph=k+1; s.look=max(0,math.sin(k*.21))*min(1,max(0,k-25)/60); yield        # limp at first, then it begins to lift its head
            yield from s.trans("LAMB_FLAT","LAMB_STERNAL",4,s.roll,0); s.roll=0
            while s.p.t-s.born<t_st:
                yield from s.hold(r.uniform(15,120)); yield from s.trans("LAMB_STERNAL","LAMB_TRY",2); yield from s.hold(r.uniform(2,8)); s.hd+=r.uniform(-.6,.6); yield from s.trans("LAMB_TRY","LAMB_STERNAL",1)
            yield from s.trans("LAMB_STERNAL","LAMB_STAND",3)
        else: s.roll=0; s.pose("LAMB_STAND")
        while True:
            u=r.random(); m=s.m
            if u<.45 and not m.lying:
                a=m.hd+math.pi/2*r.choice([-1,1]); x=m.x-.18*math.cos(m.hd)+.30*math.cos(a); y=m.y-.18*math.sin(m.hd)+.30*math.sin(a)
                yield from s.goto(x,y,tol=.1,walk="LAMB_WALK",v=.25,stand="LAMB_STAND",tmax=25,rad=.02); yield from s.turn(m.hd+math.pi,walk="LAMB_WALK",stand="LAMB_STAND")
                s.pose("LAMB_NURSE"); yield from s.hold(r.uniform(15,120),lambda:m.lying or math.hypot(m.x-s.x,m.y-s.y)>.6)
            elif u<.7: yield from s.goto(m.x+r.uniform(-.8,.8),m.y+r.uniform(-.8,.8),walk="LAMB_WALK",v=.3,stand="LAMB_STAND",tmax=15,rad=.12)
            elif u<.8: s.pose("LAMB_STAND"); yield from s.hold(r.uniform(5,60))
            else:
                yield from s.trans("LAMB_STAND","LAMB_STERNAL",2);
                if r.random()<.35: s.side=r.choice([-1,1]); yield from s.trans("LAMB_STERNAL","LAMB_FLAT",2,0,s.side)
                yield from s.hold(lognorm(r,900,.6))
                if s.pa==PI["LAMB_FLAT"]: yield from s.trans("LAMB_FLAT","LAMB_STERNAL",2,s.roll,0); s.roll=0
                yield from s.trans("LAMB_STERNAL","LAMB_STAND",2)
            yield
def make(seed,hours,births=None,old=0,**k):
    p=Pen(seed,hours,births,old,**k); S=p.run()
    meta=dict(W=p.W,D=p.D,rack=p.rack,water=p.water,n=p.n,kinds=[a.kind for a in p.A],is_lamb=[isinstance(a,Lamb) for a in p.A],side=[a.side for a in p.A],lib=[l["file"] for l in p.lib],hours=hours,size=[(a.size,a.fat) for a in p.A])
    return S,meta,p.truth
if __name__=="__main__":
    seed=int(sys.argv[1]); h=float(sys.argv[2]); out=sys.argv[3]; b=int(sys.argv[4]) if len(sys.argv)>4 and sys.argv[4]!="-" else None
    S,meta,tr=make(seed,h,b,updown=float(sys.argv[5]) if len(sys.argv)>5 else 0.); np.savez_compressed(out+".npz",S=S.astype(np.float32),meta=json.dumps(meta)); json.dump(tr,open(out+"_truth.json","w"),indent=1)
    L=S[:,:meta["n"]]; lie=np.isin(L[...,3],[PI[x] for x in("STERNAL","STERNAL_LOW","LATERAL","LATERAL_REST")]).mean(); eat=(L[...,3]==PI["FEED"]).mean()
    from itertools import combinations
    class O: pass
    dd=[]
    for t in range(0,len(S),120):
        E=[]
        for a in S[t,:meta["n"]]: o=O(); o.x,o.y,o.hd=map(float,a[:3]); E.append(o)
        dd+=[bodyd(pts(a.x,a.y,a.hd),b)[0] for a,b in combinations(E,2) if abs(a.x-b.x)<1.2 and abs(a.y-b.y)<1.2]
    print("m2 per ewe %.2f, bodies inside each other (<.22 m) per picture %.2f"%(meta["W"]*meta["D"]/meta["n"],sum(d<.22 for d in dd)/(len(S)/120)),meta["kinds"].count("white"),"white",meta["kinds"].count("black"),"black",meta["kinds"].count("goat"),"goat")
    print("ewes",meta["n"],"animals",S.shape[1],"lying %.0f%% eating %.0f%%"%(100*lie,100*eat)); [print(x) for x in tr]
