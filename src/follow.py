"""Following every ewe with all cameras at once. The program knows its n ewes; every picture of every camera is compared with where these ewes should appear IN THAT PICTURE.
(The old way joined all cameras to one floor map first and gave out the numbers by distance: two ewes side by side, 30-50 cm apart, were mixed up although both were in full view.)
State of a ewe: x, y, heading h, speed vx, vy, trunk length L, height of the trunk z. Every picture gives two trunk points (shoulder, rump) in pixels.
A box in a camera belongs to at most one ewe and a ewe has at most one box per camera; the best division is found per camera (Hungarian), then all cameras correct the state (Kalman)."""
import math, numpy as np
from numba import njit
W_,H_=480,270; HZ=np.array([.60,.27,.20]); JUMP=np.array([.13,.035,.20,0.,0.,.12,.12])**2                  # sudden change of pose: along the body, sideways, direction, -, -, trunk length, height
@njit(cache=True,fastmath=True)
def hungarian(A):
    """smallest total cost, n<=m; returns column per row"""
    n,m=A.shape; u=np.zeros(n+1); v=np.zeros(m+1); p=np.zeros(m+1,np.int64); way=np.zeros(m+1,np.int64)
    for i in range(1,n+1):
        p[0]=i; j0=0; mn=np.full(m+1,1e18); us=np.zeros(m+1,np.bool_)
        while True:
            us[j0]=True; i0=p[j0]; de=1e18; j1=0
            for j in range(1,m+1):
                if not us[j]:
                    c=A[i0-1,j-1]-u[i0]-v[j]
                    if c<mn[j]: mn[j]=c; way[j]=j0
                    if mn[j]<de: de=mn[j]; j1=j
            for j in range(m+1):
                if us[j]: u[p[j]]+=de; v[j]-=de
                else: mn[j]-=de
            j0=j1
            if p[j0]==0: break
        while True:
            j1=way[j0]; p[j0]=p[j1]; j0=j1
            if j0==0: break
    r=np.full(n,-1)
    for j in range(1,m+1):
        if p[j]>0: r[p[j]-1]=j-1
    return r
@njit(cache=True,fastmath=True)
def expect(s,C,f,k,out,J):
    """pixel of the shoulder (k=1) or rump (k=-1) and its derivative by the 7 state numbers"""
    ch,sh=math.cos(s[2]),math.sin(s[2]); X=s[0]+k*s[5]/2*ch-C[0,3]; Y=s[1]+k*s[5]/2*sh-C[1,3]; Z=s[6]-C[2,3]
    a=C[0,0]*X+C[1,0]*Y+C[2,0]*Z; b=C[0,1]*X+C[1,1]*Y+C[2,1]*Z; d=-(C[0,2]*X+C[1,2]*Y+C[2,2]*Z)
    if d<.25: return False
    out[0]=W_/2+f*a/d; out[1]=H_/2-f*b/d
    for q in range(2):
        for i in range(3):
            g=f*(C[i,0]/d+a*C[i,2]/d**2) if q==0 else -f*(C[i,1]/d+b*C[i,2]/d**2)
            if i==0: gx=g
            elif i==1: gy=g
            else: gz=g
        J[q,0]=gx; J[q,1]=gy; J[q,2]=k*s[5]/2*(-sh*gx+ch*gy); J[q,3]=0; J[q,4]=0; J[q,5]=k/2*(ch*gx+sh*gy); J[q,6]=gz
    return True
@njit(cache=True,fastmath=True)
def jump(P,h):
    """uncertainty after a sudden change of pose: the trunk points move along the body, up or down, hardly sideways"""
    Q=P.copy(); c,s=math.cos(h),math.sin(h); a,b=JUMP[0],JUMP[1]; Q[0,0]+=a*c*c+b*s*s; Q[1,1]+=a*s*s+b*c*c; Q[0,1]+=(a-b)*c*s; Q[1,0]+=(a-b)*c*s
    for q in range(2,7): Q[q,q]+=JUMP[q]
    return Q
@njit(cache=True,fastmath=True)
def inverse(A,V):
    """inverse of a small covariance, returns the logarithm of its determinant (written out: much faster than the library for such small ones)"""
    n=len(A); L=np.zeros((n,n)); K=np.zeros((n,n)); ld=0.
    for i in range(n):
        for j in range(i+1):
            x=A[i,j]
            for k in range(j): x-=L[i,k]*L[j,k]
            if i==j: L[i,i]=math.sqrt(max(x,1e-12)); ld+=2*math.log(L[i,i])
            else: L[i,j]=x/L[j,j]
    for j in range(n):
        K[j,j]=1/L[j,j]
        for i in range(j+1,n):
            x=0.
            for k in range(j,i): x-=L[i,k]*K[k,j]
            K[i,j]=x/L[i,i]
    for i in range(n):
        for j in range(n):
            x=0.
            for k in range(max(i,j),n): x+=K[k,i]*K[k,j]
            V[i,j]=x
    return ld
@njit(cache=True,fastmath=True)
def scalar(s,P,J,e,r):
    """one Kalman correction with one number"""
    PJ=np.zeros(7); q=r
    for i in range(7):
        for j in range(7): PJ[i]+=P[i,j]*J[j]
        q+=J[i]*PJ[i]
    K=PJ/q
    for i in range(7): s[i]+=K[i]*e
    for i in range(7):
        for j in range(7): P[i,j]-=K[i]*PJ[j]
@njit(cache=True,fastmath=True)
def predict(S,P,down,dt):
    n=len(S)
    for i in range(n):
        damp=math.exp(-dt/(1.5 if not down[i] else .3)); F=np.eye(7); F[0,3]=F[1,4]=dt; F[3,3]=F[4,4]=damp; S[i,0]+=dt*S[i,3]; S[i,1]+=dt*S[i,4]; S[i,3]*=damp; S[i,4]*=damp; P[i]=F@P[i]@F.T
        a=(.45 if not down[i] else .08)**2*dt; P[i,3,3]+=a; P[i,4,4]+=a; x=(.05 if not down[i] else .01)**2*dt; P[i,0,0]+=x; P[i,1,1]+=x; P[i,2,2]+=(.45 if not down[i] else .10)**2*dt; P[i,5,5]+=.03**2*dt; P[i,6,6]+=.10**2*dt
@njit(cache=True,fastmath=True)
def costs(S,P,C,f,D,kd,down,px,gate,out,wide,off,known,turned):
    """-2 log(probability) that box j of this camera is ewe i. Two ways it can be her: she went on as before, or (1 picture in 50) she suddenly changed her pose and all points moved by about 12 cm (wide=1)"""
    wide[:]=0; turned[:]=0; E2=np.zeros((2,4))
    n,m=len(S),len(D); u=np.zeros(2); J=np.zeros((4,7)); J2=np.zeros((2,7)); e=np.zeros(4)
    for i in range(n):
        ok=True; z=np.zeros(4)
        for k in range(2):
            if not expect(S[i],C,f,1-2*k,u,J2): ok=False; break
            z[2*k]=u[0]; z[2*k+1]=u[1]; J[2*k]=J2[0]; J[2*k+1]=J2[1]
        if not ok: out[i,:m]=1e6; continue
        B0=np.zeros((4,4)); B1=np.zeros((4,4)); JP=np.zeros((4,7)); V=np.zeros((4,4,4)); ld=np.zeros(4); Vk=np.zeros((2,4,4)); lk=np.zeros(2); tot=kd[i,0]+kd[i,1]+kd[i,2]; ch,sh=math.cos(S[i,2]),math.sin(S[i,2]); near=False
        for q in range(4):
            for a in range(7):
                for b in range(7): JP[q,a]+=J[q,b]*P[i,b,a]
        for q in range(4):
            for q2 in range(4):
                x=0.
                for a in range(7): x+=JP[q,a]*J[q2,a]
                B0[q,q2]=x; x+=JUMP[0]*(ch*J[q,0]+sh*J[q,1])*(ch*J[q2,0]+sh*J[q2,1])+JUMP[1]*(ch*J[q,1]-sh*J[q,0])*(ch*J[q2,1]-sh*J[q2,0])
                for a in range(2,7): x+=JUMP[a]*J[q,a]*J[q2,a]
                B1[q,q2]=x
        far=math.sqrt(gate*(max(B1[0,0],B1[1,1],B1[2,2],B1[3,3])+(px*3.3)**2+1.))
        for j in range(m):
            out[i,j]=1e6
            if max(abs(D[j,0]-z[0]),abs(D[j,1]-z[1]),abs(D[j,2]-z[2]),abs(D[j,3]-z[3]))<=far or max(abs(D[j,2]-z[0]),abs(D[j,3]-z[1]),abs(D[j,0]-z[2]),abs(D[j,1]-z[3]))<=far: near=True
        if not near: continue
        for v in range(4):                                                  # v%2=1: both trunk points visible, 0: guessed; v//2: sudden change of pose
            A=(B0 if v<2 else B1).copy(); r=(px*(1.1 if v%2 else 3.3))**2+1.
            for q in range(4): A[q,q]+=r
            ld[v]=inverse(A,V[v])+(0. if v<2 else 7.8)
        if known[i]:                                                         # her box in this camera a moment ago was off by `off`: the next one will be off by about the same (but a large offset stays unlikely)
            for v in range(2):
                A=B0.copy(); r=(px*(.6 if v else 1.7))**2+.5
                for q in range(4): A[q,q]+=r
                lk[v]=inverse(A,Vk[v])
        for j in range(m):
            g=1 if D[j,6]>.5 else 0
            for back in range(2):                                            # back=1: the model took the head for the tail (about 3 boxes in 100)
                for q in range(4): e[q]=D[j,(q+2)%4 if back else q]-z[q]
                if max(abs(e[0]),abs(e[1]),abs(e[2]),abs(e[3]))>far: continue
                more=7. if back else 0.
                for h in range(2):
                    v=g+2*h; y=0.
                    for q in range(4):
                        for q2 in range(4): y+=e[q]*V[v,q,q2]*e[q2]
                    if y<gate and y+ld[v]+more<out[i,j]: out[i,j]=y+ld[v]+more; wide[i,j]=h; turned[i,j]=back
                if known[i]:
                    y=0.; w=0.; r=(px*(1.1 if g else 3.3))**2+1.
                    for q in range(4):
                        w+=off[i,q]**2/r
                        for q2 in range(4): y+=(e[q]-off[i,q])*Vk[g,q,q2]*(e[q2]-off[i,q2])
                    if y<gate and y+w+lk[g]+more<out[i,j]: out[i,j]=y+w+lk[g]+more; wide[i,j]=0; turned[i,j]=back
            if out[i,j]<1e5: out[i,j]+=(0. if tot<5 else -2*math.log((kd[i,int(D[j,5])]+.3)/(tot+.9)))+(4. if (D[j,4]>0)!=down[i] else 0.)
@njit(cache=True,fastmath=True)
def share(M,lim):
    """best division; a pair costing more than lim is left open"""
    n,m=M.shape; r=np.full(n,-1)
    I=[i for i in range(n) if M[i].min()<lim]
    if not I: return r
    A=np.zeros((len(I),m+len(I)))+lim
    for a,i in enumerate(I):
        for j in range(m): A[a,j]=min(M[i,j],lim+1e3)
    q=hungarian(A)
    for a,i in enumerate(I):
        if q[a]<m and M[i,q[a]]<lim: r[i]=q[a]
    return r
@njit(cache=True,fastmath=True)
def correct(S,P,C,f,g,D,px,dt,cl,kd,last,down,t):
    """all cameras correct the ewes they were given; g: rows (camera, ewe, -), D: the boxes"""
    u=np.zeros(2); J=np.zeros((2,7)); infl=1+min(8.,1./max(dt,.02)); hit=np.zeros(len(S),np.bool_)           # picture errors last for many pictures: a single one counts less
    for a in range(len(g)):
        c,i=g[a,0],g[a,1]; d=D[a]; r=((px*(1.1 if d[6]>.5 else 3.3))**2+.5)*infl; hit[i]=True
        for k in range(2):
            for q in range(2):
                if expect(S[i],C[c],f[c],1-2*k,u,J): scalar(S[i],P[i],J[q].copy(),d[2*k+q]-u[q],r)
        cl[i,int(d[4])]+=dt; kd[i,int(d[5])]+=dt; last[i]=t
    for i in range(len(S)):
        if not hit[i]: continue
        w=cl[i]/max(1e-9,cl[i].sum()); down[i]=w[0]<.5; z=w[0]*HZ[0]+w[1]*HZ[1]+w[2]*HZ[2]
        e=np.zeros(7); e[6]=1.; scalar(S[i],P[i],e,z-S[i,6],.12**2*infl); e[6]=0.; e[5]=1.; scalar(S[i],P[i],e,.55-S[i,5],.25**2*infl)
@njit(cache=True,fastmath=True)
def collect(S,P,C,f,D,cam,own,px,wide,Lam,eta,Lb,eb):
    """what all boxes together say about every ewe (Lam, eta: information form), and the part of each single box (Lb, eb), so that one camera can be left out"""
    n=len(S); u=np.zeros(2); J=np.zeros((2,7)); has=np.zeros(n,np.bool_); Lam[:]=0; eta[:]=0; Lb[:]=0; eb[:]=0
    for j in range(len(D)):
        i=own[j]
        if i<0: continue
        has[i]=True; c=cam[j]; r=(px*(1.1 if D[j,6]>.5 else 3.3))**2+1.
        for k in range(2):
            if not expect(S[i],C[c],f[c],1-2*k,u,J): continue
            for q in range(2):
                e=D[j,2*k+q]-u[q]
                for a in range(7):
                    eb[j,a]+=J[q,a]*e/r
                    for b in range(7): Lb[j,a,b]+=J[q,a]*J[q,b]/r
        Lam[i]+=Lb[j]; eta[i]+=eb[j]
    for i in range(n):
        if has[i]: V=np.zeros((7,7)); inverse(jump(P[i],S[i,2]) if wide[i] else P[i],V); Lam[i]+=V
    return has
@njit(cache=True,fastmath=True)
def divide(S,P,C,f,D,cam,off,I,kd,down,px,lim,shift,known,own,wide,again):
    """each camera: which box is which ewe. again: every camera decides knowing where the OTHER cameras (division `own`) see each ewe at this moment"""
    n=len(S); back=np.zeros(len(D),np.bool_); new=np.full(len(D),-1); vote=np.zeros(n); S2=S.copy(); P2=P.copy(); has=np.zeros(n,np.bool_); Lam=np.zeros((n,7,7)); eta=np.zeros((n,7)); Lb=np.zeros((len(D),7,7)); eb=np.zeros((len(D),7)); allS=S.copy(); allP=P.copy(); mine=np.full(n,-1)
    if again:
        has=collect(S,P,C,f,D,cam,own,px,wide,Lam,eta,Lb,eb)
        for i in range(n):
            if has[i]:
                inverse(Lam[i],allP[i])
                for a in range(7):
                    for b in range(7): allS[i,a]+=allP[i,a,b]*eta[i,b]
    for c in range(len(f)):
        m=off[c+1]-off[c]
        if m==0 or len(I)==0: continue
        if again:
            S2[:]=allS; P2[:]=allP
            for j in range(off[c],off[c+1]):
                i=own[j]
                if i<0: continue
                inverse(Lam[i]-Lb[j],P2[i]); S2[i]=S[i]
                for a in range(7):
                    for b in range(7): S2[i,a]+=P2[i,a,b]*(eta[i,b]-eb[j,b])
        M=np.full((len(I),m),1e6); w=np.zeros((len(I),m)); tu=np.zeros((len(I),m)); costs(S2[I],P2[I],C[c],f[c],D[off[c]:off[c+1]],kd[I],down[I],px,30.,M,w,shift[c][I],known[c][I],tu); q=share(M,lim)
        for a in range(len(I)):
            if q[a]>=0: new[off[c]+q[a]]=I[a]; vote[I[a]]+=2*w[a,q[a]]-1; back[off[c]+q[a]]=tu[a,q[a]]>0
    return new,vote,back
@njit(cache=True,fastmath=True)
def learn(S,C,f,cam,own,D,off,offt,t,k):
    u=np.zeros(2); J=np.zeros((2,7))
    for j in range(len(D)):
        c,i=cam[j],own[j]
        for h in range(2):
            if not expect(S[i],C[c],f[c],1-2*h,u,J): continue
            for q in range(2): e=D[j,2*h+q]-u[q]; off[c,i,2*h+q]=e if t-offt[c,i]>1.6 else off[c,i,2*h+q]+k*(e-off[c,i,2*h+q])
        offt[c,i]=t
TURN=[2,3,0,1,4,5,6]
class Follow:
    def __init__(s,C,f,start,kinds=None,px=3*480/1280,t=0.):
        """start: [(x,y,class,heading)] of the n ewes; number = place in this list + 1"""
        n=len(start); s.n=n; s.C,s.f=np.asarray(C,float),np.asarray(f,float); s.px=px; s.t=t; s.S=np.zeros((n,7)); s.P=np.zeros((n,7,7))
        for i,(x,y,c,h) in enumerate(start): s.S[i]=[x,y,h,0,0,.55,HZ[c]]; s.P[i]=np.diag([.15,.15,.3,.2,.2,.08,.12])**2
        s.down=np.array([c>0 for _,_,c,_ in start]); s.cl=np.zeros((n,3)); s.kd=np.zeros((n,3)); s.last=np.full(n,t); s.tmp=[]; s.sure=np.ones(n); s.lim=60.; s.rounds=3; s.off=np.zeros((len(s.f),n,4)); s.offt=np.full((len(s.f),n),-9e9)
    def floor(s,c,d,z):
        """place on the floor plan of a box whose ewe is not known"""
        p=[]
        for k in(0,2): r=s.C[c][:,:3]@np.array([(d[k]-W_/2)/s.f[c],-(d[k+1]-H_/2)/s.f[c],-1.]); q=(z-s.C[c][2,3])/min(r[2],-.05); p.append(s.C[c][:2,3]+q*r[:2])
        return (p[0]+p[1])/2,math.atan2(*(p[0]-p[1])[::-1])
    def step(s,t,cams):
        """cams: per camera an array of boxes [u shoulder, v, u rump, v, class, kind, both points visible]; returns per camera the ewe index of every box (-1 unknown)"""
        dt=t-s.t; s.t=t; predict(s.S,s.P,s.down,dt); I=np.where(t-s.last<1.6)[0]; off=np.cumsum([0]+[len(D) for D in cams]); D=np.concatenate(cams); cam=np.repeat(np.arange(len(cams)),np.diff(off)); a=(s.S,s.P,s.C,s.f,D,cam,off,I,s.kd,s.down,s.px,s.lim,s.off,t-s.offt<1.6); w=np.zeros(s.n,bool)
        own,vote,b=divide(*a,np.zeros(len(D),int),w,False); D[b]=D[b][:,TURN]
        for _ in range(s.rounds):
            new,v,b=divide(*a,own,vote>0,True); D[b]=D[b][:,TURN]; same=(new==own).all() and not b.any(); own=new; vote=np.maximum(v,vote)
            if same: break
        for i in np.where(vote>0)[0]: s.P[i]=jump(s.P[i],s.S[i,2])
        s.cl*=math.exp(-dt/1.5); k=own>=0; correct(s.S,s.P,s.C,s.f,np.c_[cam[k],own[k]],D[k],s.px,dt,s.cl,s.kd,s.last,s.down,t); R=[own[off[c]:off[c+1]] for c in range(len(cams))]; s.remember(t,dt,cam[k],own[k],D[k]); s.lost(t,dt,cams,R); return R
    def remember(s,t,dt,cam,own,D):
        """how far the box of a ewe in one camera usually is from where she should appear there (picture errors last for many seconds): this ties a box to the same ewe from picture to picture"""
        learn(s.S,s.C,s.f,cam,own,D,s.off,s.offt,t,1-math.exp(-dt/1.5))
    def lost(s,t,dt,cams,R):
        """boxes nobody claims, seen again and again at a place where no known ewe is: one of the ewes that were lost from sight"""
        gone=np.where(t-s.last>=1.6)[0]
        if not len(gone): s.tmp=[]; return
        for c,D in enumerate(cams):
            for j in np.where(R[c]<0)[0]:
                p,h=s.floor(c,D[j],HZ[int(D[j,4])]); live=s.S[t-s.last<1.6,:2]; a=s.floor(c,D[j],.65)[0]; b=s.floor(c,D[j],.17)[0]-a; k=np.clip((live-a)@b/max(1e-9,b@b),0,1)
                if len(live) and np.hypot(*(live-a-k[:,None]*b).T).min()<.35: continue
                q=min(s.tmp,key=lambda a:math.hypot(a["x"]-p[0],a["y"]-p[1]),default=None)
                if q and math.hypot(q["x"]-p[0],q["y"]-p[1])<.25+.6*(t-q["t"]): q["x"]+=.5*(p[0]-q["x"]); q["y"]+=.5*(p[1]-q["y"]); q["h"]=h; q["t"]=t; q["T"].add(round(t,3)); q["c"].append(int(D[j,4])); q["k"].append(int(D[j,5]))
                else: s.tmp.append(dict(x=p[0],y=p[1],h=h,t=t,t0=t,T={round(t,3)},c=[int(D[j,4])],k=[int(D[j,5])]))
        s.tmp=[q for q in s.tmp if t-q["t"]<1.5]
        ripe=[q for q in s.tmp if t-q["t0"]>=1. and len(q["T"])>=.5*(t-q["t0"])/dt]
        if not ripe: return
        A=np.full((len(ripe),len(gone)+len(ripe)),60.)
        for a,q in enumerate(ripe):
            for b,i in enumerate(gone):
                g=max(.5,q["t0"]-s.last[i]); d=math.hypot(q["x"]-s.S[i,0],q["y"]-s.S[i,1]); sd=(.12+.02*math.sqrt(g)) if s.down[i] else min(2.5,.25+.25*g); k=max(set(q["k"]),key=q["k"].count); v=(d/sd)**2+4*math.log(sd/.12)+(8. if s.kd[i].sum()>5 and s.kd[i].argmax()!=k else 0.)
                if s.down[i] and d>.4: v=min(v,30+(d/min(2.5,.25+.25*g))**2)                      # she got up unseen
                A[a,b]=v if d<.6+.8*g else 1e3
        r=hungarian(A)
        for a,q in enumerate(ripe):
            if r[a]<len(gone) and A[a,r[a]]<60:
                i=gone[r[a]]; c=max(set(q["c"]),key=q["c"].count); s.S[i]=[q["x"],q["y"],q["h"],0,0,s.S[i,5],HZ[c]]; s.P[i]=np.diag([.12,.12,.3,.2,.2,.05,.1])**2; s.last[i]=t; s.down[i]=c>0; s.cl[i]=0; s.cl[i,c]=.5; s.tmp.remove(q)
