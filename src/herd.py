"""The register of the pen: every ewe has ONE number (drawn into the camera picture) and ONE state that is followed all the time.
Who is where comes from follow.py (every camera looks for the known ewes); this file only judges the state from the history of each number.
posture : up / lying / flat
birth   : ""  ->  "soon" 快生了  ->  "labour" 生产中  ->  "hard" 难产  or  "lamb" 羊羔已出来  ->  "done" 生产结束
Messages: labour (something shows; or she pushes on her side; or she went down on her side `n_bout` times within `t_bout` seconds, `m_bout` minutes in all: the real
ewe of the Tjotta recording gets up between the pushes and lies only 10-80 s at a time), hard (nothing has moved on although she has pushed for `t_hard` seconds in all, each push
counted as 6 s, rests not counted: in the simulation 25-50 minutes after the first push; if nobody recognises pushing: `t_lie` seconds on her side), lamb, done.
soon: she lay down `n_down` times or more within the last hour (restless; early labour in the pen simulation: 99 %, other ewes about 1 % of the time) and was seen flat. It is shown, not urgent.
Input of one moment: rows, one per number: (x, y, class 0 up 1 lying 2 flat, push, rear, seen); parts [(x,y,length)], lambs [(x,y)] on the floor of the pen (metres).
push: 1 pushing seen, 0 not seen, None not measured (it needs a short video, one picture cannot show it). rear: 1 if a camera can look at her rear end now."""
import math, numpy as np
from collections import deque
from scipy.optimize import linear_sum_assignment as pair
from watch import walked
DEF=dict(t_lab=240,t_hard=300,n_down=5,m_flat=1.,t_blind=600,t_lie=1800,t_done=600,r_part=1.1,r_lamb=1.7,step=.03,share_flat=.6,share_part=.15,n_bout=4,m_bout=3.,n_many=5,t_bout=1200)
class Ewe:
    def __init__(s,no,t): s.no=no; s.x=s.y=0.; s.c=0; s.last=t; s.birth=""; s.since=t; s.ev=deque(); s.sum=[0,0,0]; s.yes=deque(); s.t0=None; s.ref=0.; s.prog=t; s.lambs=0; s.tl=None; s.len=deque(); s.pu=deque(); s.run=0; s.soon=-9e9; s.wk=t; s.known=-9e9; s.lie=None; s.cand=t; s.downs=deque(); s.fl=deque(); s.bout=deque(); s.fa=None; s.toil=0.
    def add(s,t,flat,shows,rear,win=300):
        """history of the last five minutes with running sums"""
        s.ev.append((t,flat,shows,rear)); s.sum[0]+=flat; s.sum[1]+=shows; s.sum[2]+=rear
        if flat or shows: s.yes.append(t)
        while s.ev[0][0]<t-win: v=s.ev.popleft(); s.sum[0]-=v[1]; s.sum[1]-=v[2]; s.sum[2]-=v[3]
        while s.yes and s.yes[0]<t-win: s.yes.popleft()
    def posture(s,t,hold=10.):
        """when did she lie down? a new posture counts when it has lasted `hold` seconds"""
        d=s.c>0
        if s.lie is None: s.lie=d
        if d==s.lie: s.cand=t
        elif t-s.cand>=hold:
            s.lie=d; s.cand=t
            if d: s.downs.append(t)
        if s.c==2 and (not s.fl or t-s.fl[-1]>=1): s.fl.append(t)
        if s.c==2:                                                                  # one after another: times lying on her side (at least 6 s, with 5 s or more of something else in between)
            if s.fa is None: s.fa=[t,t]
            s.fa[1]=t
            if t-s.fa[0]>=6 and (not s.bout or s.bout[-1][0]!=s.fa[0]): s.bout.append([s.fa[0],t])
            if s.bout and s.bout[-1][0]==s.fa[0]: s.bout[-1][1]=t
        elif s.fa and t-s.fa[1]>=5: s.fa=None
        while s.bout and s.bout[0][1]<t-1200: s.bout.popleft()
        while s.downs and s.downs[0]<t-3600: s.downs.popleft()
        while s.fl and s.fl[0]<t-3600: s.fl.popleft()
    def clear(s): s.ev.clear(); s.yes.clear(); s.sum=[0,0,0]; s.len.clear()
class Herd:
    def __init__(s,n,t=0.,**k): s.p={**DEF,**k}; s.E=[Ewe(i+1,t) for i in range(n)]; s.L=[]; s.out=[]; s.t=s.t00=t
    # ---- what state is she in -----------------------------------------------------
    def say(s,t,e,kind,why=""): s.out.append(dict(t=t,kind=kind,no=e.no,pos=(e.x,e.y),why=why))
    def step(s,t,rows,parts,lambs):
        dt=max(1e-3,t-s.t); s.t=t; p=s.p; got={}
        for e,(x,y,c,push,rear,seen) in zip(s.E,rows):
            e.x,e.y,e.c=x,y,c; e.now=(push,rear,seen)
            if seen: e.last=t; e.posture(t)
        for x,y,l in parts:                                                         # what shows belongs to the nearest ewe that lies there (or stands, if none lies)
            c=[(math.hypot(e.x-x,e.y-y)+(.5 if e.c==0 else 0)-(.3 if e.birth in("labour","hard") else 0),e.no,e) for e in s.E if abs(e.x-x)<2 and abs(e.y-y)<2]
            if c and min(c)[0]<p["r_part"]: got[min(c)[2].no]=max(l,got.get(min(c)[2].no,0))
        for e in s.E:
            u,rear,seen=e.now
            if seen or e.no in got: e.add(t,int(e.c==2),int(e.no in got),int(rear))
            if u is not None and seen:                                                # single pushes: at least two pictures in a row (or 1 s); real pushing comes in rows of them, about every 6 s
                e.known=t; e.run=e.run+1 if u else 0
                if e.run==max(2,round(.8/dt)) and (not e.pu or t-e.pu[-1]>2.5): e.pu.append(t)
            while e.pu and e.pu[0]<t-200: e.pu.popleft()
            if e.no in got: e.len.append((t,got[e.no]))
            while e.len and e.len[0][0]<t-90: e.len.popleft()
            if e.birth=="" and len(e.downs)>=p["n_down"] and len(e.fl)>=60*p["m_flat"]: e.birth="soon"; e.since=t; s.say(t,e,"soon")
            if e.birth=="soon" and len(e.downs)<3: e.birth=""; e.since=t
            if e.birth or e.yes: s.birth(t,e,dt)
        s.lambs(t,lambs,dt)
    def birth(s,t,e,dt):
        p=s.p; k=len(e.ev)
        if k<3: return
        nf,np_,nr=e.sum; known=t-e.known<300; pushing=len(e.pu)>=4; first=e.yes[0] if e.yes else t; shows=np_>=max(3,p["share_part"]*k); flat=nf>=p["share_flat"]*k
        q=[b-max(a,t-p["t_bout"]) for a,b in e.bout if b>t-p["t_bout"]]; again_flat=len(q)>=p["n_many"] or (len(q)>=p["n_bout"] and sum(q)>=60*p["m_bout"])      # real ewes get up between the pushes: down on the side again and again
        long=flat and t-first>=p["t_lab"]-dt; work=shows or (pushing and nf>0) or (not known and (long or (again_flat and nf>0)))          # work: the lamb is being driven out
        if e.birth in("","soon","done","lamb") and work and (e.birth in("","soon") or t-e.tl>300):
            again=e.birth in("done","lamb"); e.birth="labour"; e.since=t; e.t0=first; e.prog=t; e.ref=0.; e.len.clear(); e.wk=t; e.toil=0.; s.say(t,e,"again" if again else "labour","shows" if shows else "pushing" if pushing and nf>0 else "long on her side" if long and not known else "again and again on her side")
        if e.birth in("labour","hard"):
            if work: e.wk=t
            e.toil+=(6. if e.pu and e.pu[-1]==t else 0.) if known else dt*(e.c==2)                                                                      # only the time she works counts for the standstill
            if t-e.wk>300: e.prog=t; e.toil=0.                                                                              # she rests: the clock of standstill starts anew
            if len(e.len)>=3:
                m=float(np.median([l for _,l in e.len]))
                if m>e.ref+p["step"]: e.ref=m; e.prog=t; e.toil=0.
            rear=nr>.3*k                                                                                          # can anybody judge the progress? if no camera sees her rear, wait longer
            if e.birth=="labour" and work and e.toil>=(p["t_lie"] if not known else p["t_hard"] if rear else p["t_blind"]): e.birth="hard"; e.since=t; s.say(t,e,"hard")
            if e.birth=="labour" and t-e.wk>2400: e.birth=""; e.since=t                                           # nothing for a long time: it was not labour
        if e.birth=="lamb" and t-e.tl>=p["t_done"] and not shows and nf<.4*k: e.birth="done"; e.since=t; s.say(t,e,"done")
    def beside(s,t,x,y):
        """possible mothers of a lamb that appears here now: ewes in labour, and (less likely, twins) those that had a lamb within the last 90 minutes"""
        return [(math.hypot(e.x-x,e.y-y)+(0. if e.birth in("labour","hard") else .6),e.no,e) for e in s.E if e.birth in("labour","hard") or (e.tl is not None and t-e.tl<5400)]
    # ---- lambs --------------------------------------------------------------------
    def lambs(s,t,D,dt):
        L=s.L; ok=[]
        if L and D:                                                                 # a lamb not yet confirmed is a newborn: it lies still
            M=np.array([[math.hypot(a["x"]-x,a["y"]-y)/((.45+.3*min(t-a["last"],8)) if a["sure"] else .5) for x,y in D] for a in L]); I,J=pair(np.where(M<1,M-(.5*np.array([a["sure"] for a in L]))[:,None],50.)); ok=[(i,j) for i,j in zip(I,J) if M[i,j]<1]
        for i,j in ok: a=L[i]; a["x"]+=.5*(D[j][0]-a["x"]); a["y"]+=.5*(D[j][1]-a["y"]); a["last"]=t; a["n"]+=1
        got={j for _,j in ok}; L+=[dict(x=D[j][0],y=D[j][1],x0=D[j][0],y0=D[j][1],t0=t,last=t,n=1,sure=False,who=s.beside(t,D[j][0],D[j][1])) for j in range(len(D)) if j not in got]
        for a in list(L):
            if a["sure"]: continue
            if t-a["last"]>max(25,3*dt): L.remove(a); continue
            if t-a["t0"]<30 or a["n"]<max(4,.4*(t-a["t0"])/dt): continue
            a["sure"]=True
            if t-s.t00<120: continue
            mum=min(a["who"],default=(9,0,None)); near=mum[0]<s.p["r_lamb"]                         # who lay there when it appeared, not who stands there now
            prior=dt/3000.*.16 if near else dt*1.5e-7
            w,b=max(((walked(math.hypot(b["x"]-a["x0"],b["y"]-a["y0"]),a["t0"]-b["last"],dt),id(b)) for b in L if b["sure"] and b is not a and b["last"]<a["t0"]),default=(0,None))
            if w>prior: L[:]=[b_ for b_ in L if id(b_)!=b]; continue                     # a known lamb that walked here
            e=mum[2] if near else min(((math.hypot(e.x-a["x0"],e.y-a["y0"]),e.no,e) for e in s.E))[2]
            e.lambs+=1; e.birth="lamb"; e.since=e.tl=t; e.clear(); e.bout.clear(); e.fa=None; s.say(t,e,"lamb")
