"""Bodies are solid. Every animal is 24 upright discs (measured on the skin in its present pose, src/export_bodies.py) plus 3 discs for the
ground behind a ewe that is giving birth. Nothing may stand inside anything else: animals, walls, troughs, bucket. One rule for all; only the
readiness to move differs (on its feet: gives way; lying: shuffles slowly; giving birth: hardly)."""
import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))+"/"
import math, heapq, numpy as np
from numba import njit
Z=np.load(ROOT+"assets/rig/bodies.npz"); TAB=Z["tab"].copy(); OFF=Z["off"].astype(np.int64); CNT=Z["cnt"].astype(np.int64); MODE=Z["mode"].astype(np.int64); POSES=[str(x) for x in Z["poses"]]; PI={n:i for i,n in enumerate(POSES)}; NE=27
TAB[...,:9,4]+=.015; TAB[...,9:,4]+=.008                      # pressed wool on the body, a little air at the legs
TOL=.02                                                       # discs that share less height than this pass over each other
@njit(cache=True,fastmath=True)
def _one(tab,off,cnt,mode,p,v,sd,ph,lk,out):
    o=off[p,v,sd]; m=mode[p]; n=cnt[p]
    if m==0: a=b=o; t=0.
    elif m==2: u=min(2.,max(0.,(lk+.8)/.8)); i=min(1,int(u)); a=o+i; b=a+1; t=u-i
    else: u=(ph*(1. if m==1 else .2)/(2*math.pi)*n)%n; i=int(u)%n; a=o+i; b=o+(i+1)%n; t=u-int(u)
    for k in range(24):
        for c in range(5): out[k,c]=tab[a,k,c]*(1-t)+tab[b,k,c]*t
@njit(cache=True,fastmath=True)
def shapes(tab,off,cnt,mode,rig,pa,pb,bl,var,sd,ph,lk,size,fat,zone,E):
    """local discs of all animals"""
    A=np.zeros((24,5)); B=np.zeros((24,5))
    for i in range(len(pa)):
        T=tab[rig[i]]; _one(T,off,cnt,mode,pa[i],var[i],sd[i],ph[i],lk[i],A)
        if pb[i]!=pa[i]: _one(T,off,cnt,mode,pb[i],var[i],sd[i],ph[i],lk[i],B)
        q=bl[i] if pb[i]!=pa[i] else 0.
        for k in range(24):
            for c in range(5): E[i,k,c]=(A[k,c]*(1-q)+B[k,c]*q)*size[i]
            if k<6: E[i,k,4]*=.5+.5*fat[i]/1.1
        for k in range(3):
            E[i,24+k,0]=-.50-.22*k; E[i,24+k,1]=0.; E[i,24+k,2]=0.; E[i,24+k,3]=.22; E[i,24+k,4]=.10 if zone[i]>0 else 0.
@njit(cache=True,fastmath=True)
def world(e,x,y,h,o):
    c=math.cos(h); s=math.sin(h)
    for k in range(NE): o[k,0]=x+c*e[k,0]-s*e[k,1]; o[k,1]=y+s*e[k,0]+c*e[k,1]; o[k,2]=e[k,2]; o[k,3]=e[k,3]; o[k,4]=e[k,4]
@njit(cache=True,fastmath=True)
def deepest(a,b,ax,ay,ra,bx,by,rb):
    """ax,ay,ra: centre and reach of the whole animal, to skip what cannot touch"""
    best=0.; r=(0.,0.,0.,0.,0.); J=np.empty(NE,np.int64); m=0
    for j in range(NE):
        if b[j,4]>0 and (b[j,0]-ax)**2+(b[j,1]-ay)**2<(ra+b[j,4])**2: J[m]=j; m+=1
    if m==0: return r
    for i in range(NE):
        if a[i,4]<=0 or (a[i,0]-bx)**2+(a[i,1]-by)**2>(rb+a[i,4])**2: continue
        for jj in range(m):
            j=J[jj]
            if min(a[i,3],b[j,3])-max(a[i,2],b[j,2])<TOL: continue
            dx=a[i,0]-b[j,0]; dy=a[i,1]-b[j,1]; R=a[i,4]+b[j,4]; d2=dx*dx+dy*dy
            if d2>=R*R: continue
            d=math.sqrt(d2)
            if R-d>best:
                best=R-d
                if d<1e-6: dx,dy,d=1.,0.,1.
                r=(dx/d,dy/d,(a[i,0]+b[j,0])/2,(a[i,1]+b[j,1])/2,best)
    return r
@njit(cache=True,fastmath=True)
def static(a,W,D,box):
    """deepest contact with walls and furniture: direction, place, depth. box: x0,x1,y0,y1,top, open side (0 +x, 1 -x, 2 +y, 3 -y)"""
    best=0.; r=(0.,0.,0.,0.,0.)
    for i in range(NE):
        if a[i,4]<=0: continue
        x,y,z0,R=a[i,0],a[i,1],a[i,2],a[i,4]
        for q in range(4):
            p=(R-x) if q==0 else (x+R-W) if q==1 else (R-y) if q==2 else (y+R-D)
            if p>best: best=p; r=(1. if q==0 else -1. if q==1 else 0.,1. if q==2 else -1. if q==3 else 0.,x,y,p)
        for k in range(len(box)):
            if z0>box[k,4]-TOL: continue
            x0,x1,y0,y1=box[k,0],box[k,1],box[k,2],box[k,3]
            cx=min(x1,max(x0,x)); cy=min(y1,max(y0,y)); dx=x-cx; dy=y-cy; d=math.sqrt(dx*dx+dy*dy)
            if d>=R: continue
            if d>1e-6 and box[k,5]<0: p=R-d; ux=dx/d; uy=dy/d                      # free-standing: shortest way out
            else:
                s=int(box[k,5])
                if s<0:
                    e=(x1-x,x-x0,y1-y,y-y0); s=0
                    for t in range(1,4):
                        if e[t]<e[s]: s=t
                p=(x1-x+R) if s==0 else (x-x0+R) if s==1 else (y1-y+R) if s==2 else (y-y0+R); ux=1. if s==0 else -1. if s==1 else 0.; uy=1. if s==2 else -1. if s==3 else 0.
            if p>best: best=p; r=(ux,uy,x,y,p)
    return r
@njit(cache=True,fastmath=True)
def solve(q0,q1,E0,E1,im,cap,W,D,box,nsub,nit):
    """animals go from q0 to where they want to be (q1) in small steps; whatever touches is pushed apart. Returns the positions that are possible"""
    n=len(q0); q=q0.copy(); w=np.zeros((n,NE,5)); e=np.zeros((n,NE,5)); rad=np.zeros(n); fol=np.zeros((n,3)); dh=np.zeros(n)
    for i in range(n):
        dh[i]=(q1[i,2]-q0[i,2]+math.pi)%(2*math.pi)-math.pi
        for k in range(NE): rad[i]=max(rad[i],math.sqrt(max(E0[i,k,0]**2+E0[i,k,1]**2,E1[i,k,0]**2+E1[i,k,1]**2))+max(E0[i,k,4],E1[i,k,4]))
    P=[(0,0)]
    for i in range(n):
        for j in range(i+1,n):
            if math.hypot(q0[i,0]-q0[j,0],q0[i,1]-q0[j,1])<rad[i]+rad[j]+1.: P.append((i,j))
    left=0.
    for sub in range(1,nsub+1):
        t=sub/nsub
        for i in range(n):
            q[i,0]+=(q1[i,0]-q0[i,0])/nsub; q[i,1]+=(q1[i,1]-q0[i,1])/nsub; q[i,2]+=dh[i]/nsub
            for k in range(NE):
                for c in range(5): e[i,k,c]=E0[i,k,c]*(1-t)+E1[i,k,c]*t
            world(e[i],q[i,0],q[i,1],q[i,2],w[i])
        for it in range(nit):
            left=0.
            for z in range(1,len(P)):
                i,j=P[z]
                if math.hypot(q[i,0]-q[j,0],q[i,1]-q[j,1])>=rad[i]+rad[j]: continue
                ux,uy,px,py,d=deepest(w[i],w[j],q[i,0],q[i,1],rad[i],q[j,0],q[j,1],rad[j])
                if d<.002: continue
                left=max(left,d)
                ai=(px-q[i,0])*uy-(py-q[i,1])*ux; aj=(px-q[j,0])*uy-(py-q[j,1])*ux; wi=im[i]*(1+ai*ai/.14); wj=im[j]*(1+aj*aj/.14); f=min(d,.12)/(wi+wj)
                q[i,0]+=ux*f*im[i]; q[i,1]+=uy*f*im[i]; q[i,2]+=ai*f*im[i]/.14; q[j,0]-=ux*f*im[j]; q[j,1]-=uy*f*im[j]; q[j,2]-=aj*f*im[j]/.14
                world(e[i],q[i,0],q[i,1],q[i,2],w[i]); world(e[j],q[j,0],q[j,1],q[j,2],w[j])
            for i in range(n):
                for _ in range(3):
                    ux,uy,px,py,d=static(w[i],W,D,box)
                    if d<.002: break
                    ai=(px-q[i,0])*uy-(py-q[i,1])*ux; f=min(d,.15)/(1+ai*ai/.14); q[i,0]+=ux*f; q[i,1]+=uy*f; q[i,2]+=ai*f/.14; world(e[i],q[i,0],q[i,1],q[i,2],w[i])
            if left<.004: break
    for i in range(n):                                       # lying animals do not slide faster than they can shuffle
        dx=q[i,0]-q1[i,0]; dy=q[i,1]-q1[i,1]; l=math.hypot(dx,dy)
        if l>cap[i]: q[i,0]=q1[i,0]+dx/l*cap[i]; q[i,1]=q1[i,1]+dy/l*cap[i]
        a=q[i,2]-(q0[i,2]+dh[i]); m=cap[i]*3
        if abs(a)>m: q[i,2]=q0[i,2]+dh[i]+(m if a>0 else -m)
    return q
@njit(cache=True,fastmath=True)
def fits(E,me,cand,w,on,W,D,box,mate):
    """for every wanted place (x,y,heading): how deep the body E would stick in others or in walls; ground of a birth counts too"""
    n=len(w); o=np.zeros((NE,5)); R=np.zeros(len(cand))
    for c in range(len(cand)):
        world(E,cand[c,0],cand[c,1],cand[c,2],o); d=static(o,W,D,box)[4]
        for j in range(n):
            if j==me or j==mate or not on[j] or math.hypot(w[j,2,0]-cand[c,0],w[j,2,1]-cand[c,1])>2.4: continue
            d=max(d,deepest(o,w[j],cand[c,0],cand[c,1],1.3,w[j,2,0],w[j,2,1],1.3)[4])
        R[c]=d
    return R
@njit(cache=True,fastmath=True)
def route(x,y,gx,gy,me,w,soft,W,D,box,r,look):
    """way through the pen on a 15 cm grid: around lying animals, past standing ones (they give way), through a lying one only if there is no other
    way (she will have to get up). Returns the point `look` metres ahead on this way and the cost of the way."""
    h=.15; nx=int(W/h)+1; ny=int(D/h)+1; C=np.ones((nx,ny))
    for j in range(len(w)):
        if j==me: continue
        c=2.5 if soft[j] else 14.
        for k in range(NE):
            R=w[j,k,4]
            if R<=0 or w[j,k,2]>.55: continue
            R+=r; X,Y=w[j,k,0],w[j,k,1]
            for a in range(max(0,int((X-R)/h)),min(nx,int((X+R)/h)+2)):
                for b in range(max(0,int((Y-R)/h)),min(ny,int((Y+R)/h)+2)):
                    if (a*h-X)**2+(b*h-Y)**2<R*R: C[a,b]=max(C[a,b],c)
    for a in range(nx):
        for b in range(ny):
            X,Y=a*h,b*h
            if X<r or X>W-r or Y<r or Y>D-r: C[a,b]=max(C[a,b],60.)
            for k in range(len(box)):
                if box[k,0]-r<X<box[k,1]+r and box[k,2]-r<Y<box[k,3]+r: C[a,b]=max(C[a,b],60.)
    S=(min(nx-1,max(0,int(round(x/h)))),min(ny-1,max(0,int(round(y/h))))); G=(min(nx-1,max(0,int(round(gx/h)))),min(ny-1,max(0,int(round(gy/h)))))
    V=np.full((nx,ny),1e9); V[G]=0.; Q=[(0.,G[0],G[1])]
    while len(Q):
        d,a,b=heapq.heappop(Q)
        if d>V[a,b]: continue
        if a==S[0] and b==S[1]: break
        for i in range(-1,2):
            for j in range(-1,2):
                A,B=a+i,b+j
                if (i==0 and j==0) or not(0<=A<nx and 0<=B<ny): continue
                n=d+h*math.sqrt(i*i+j*j)*(C[A,B]+C[a,b])/2
                if n<V[A,B]-1e-9: V[A,B]=n; heapq.heappush(Q,(n,A,B))
    a,b=S; l=0.
    while l<look and (a!=G[0] or b!=G[1]):
        m=(V[a,b],a,b)
        for i in range(-1,2):
            for j in range(-1,2):
                A,B=a+i,b+j
                if 0<=A<nx and 0<=B<ny and V[A,B]<m[0]: m=(V[A,B],A,B)
        if m[1]==a and m[2]==b: break
        l+=h*math.hypot(m[1]-a,m[2]-b); a,b=m[1],m[2]
    return (gx,gy,V[S]) if (a==G[0] and b==G[1]) else (a*h,b*h,V[S])
