"""What every single camera reports (not joined): boxes with class, kind, shoulder and rump point. A stream, moment by moment.
python src/views.py <pen.npz> <net> <start minute> <minutes> <pictures per second> [px=3] [miss=.03] [wrong=.04] [flip=0]   -> <pen>_<net>_<start>_<fps>.views.npz  (a stretch for follow_test.py)
More honest than eyes.look: misses, wrong classes and head/tail mix-ups last about 2 s (a real detector that misses a sheep misses it again in the next picture).
Hiding is computed twice a second, places of the points at every picture."""
import sys,json,math,time,numpy as np; sys.path.insert(0,"src"); import bodies as BO, pen_sim as P, eyes; from eyes import layout,cam,w_,h_; from numba import njit; from concurrent.futures import ThreadPoolExecutor
F=P.FI; draw=njit(cache=True,fastmath=True,nogil=True)(eyes.draw.py_func)
@njit(cache=True)
def worlds(E,R,w):
    for i in range(len(E)): BO.world(E[i],R[i,0],R[i,1],R[i,2],w[i])
def lasting(g,x,p,dt,tau=2.):
    """two-state noise with share p on, switching about every tau seconds"""
    k=1-math.exp(-dt/tau); u=g.random(x.shape); return np.where(u<k,g.random(x.shape)<p,x)
class Views:
    def __init__(s,f,net,st=0,mins=None,fps=4,seed=0,px=3.,miss=.03,wrong=.04,flip=0.,threads=3):
        z=np.load(f,allow_pickle=True); S=z["S"]; m=s.m=json.loads(str(z["meta"])); a=int(st*60); s.S=S[a:(len(S) if mins is None else int((st+mins)*60)+2)].astype(float); s.st=st; s.N=int((len(s.S)-2)*fps) if mins is None else int(mins*60*fps); s.fps=fps; s.g=np.random.default_rng(seed); s.px=px*w_/1280; s.p=(miss,wrong,flip); s.threads=threads
        cams=[cam(c) for c in layout(net,m["W"],m["D"])]; s.C=np.array([c[0] for c in cams]); s.f=np.array([c[1] for c in cams]); s.lamb=np.array(m["is_lamb"],bool); s.E=np.where(~s.lamb)[0]; s.kind=np.array([["white","black","goat"].index(k) for k in m["kinds"]]); s.size=np.array(m["size"],float); s.n=len(s.E)
    def start(s):
        r=s.S[0]; return [(r[i,0],r[i,1],2 if r[i,3] in P.FLAT else int(r[i,3] in P.DOWN),float(r[i,2])) for i in s.E]
    def shape(s,R,E,w):
        """discs of all animals in the pen and the two trunk points (shoulder, rump)"""
        n=len(R); BO.shapes(BO.TAB,BO.OFF,BO.CNT,BO.MODE,np.where(s.lamb,2,0)+(s.kind==2),R[:,3].astype(np.int64),R[:,4].astype(np.int64),R[:,5],np.arange(n)%4,(R[:,6]>=0).astype(np.int64),R[:,7],R[:,8],s.size[:,0],s.size[:,1],np.zeros(n),E); worlds(E,R,w); lx=E[:,:6,0]; a=np.arange(n); J=np.stack([w[a,lx.argmax(1)],w[a,lx.argmin(1)]],1); return np.stack([J[...,0],J[...,1],(J[...,2]+J[...,3])/2],2)
    def __iter__(s):
        """-> t, boxes (camera, true number, shoulder u v, rump u v, class, kind, visible share, both points visible), set of ewes whose rear a camera can judge, lambs [(x,y)]"""
        S,g,C,f=s.S,s.g,s.C,s.f; nc,n=len(f),S.shape[1]; dt=1/s.fps; E=np.zeros((n,BO.NE,5)); w=np.zeros((n,BO.NE,5)); G=E.copy(); v_=w.copy(); goat=s.kind==2; FL,DO=list(P.FLAT),list(P.DOWN); miss,wrong,flip=s.p
        err=g.normal(0,1,(nc,n,2,2)); ms=g.random((nc,n))<miss; wc=g.random((nc,n))<wrong; wk=g.random((nc,n))<wrong; fl=g.random((nc,n))<flip; ml=g.random((nc,n))<.08; rho=math.exp(-dt/20); buf=[(np.zeros((h_,w_)),np.zeros((h_,w_),np.int64),np.zeros((n,2),np.int64),np.zeros((h_,w_),np.int64)) for _ in f]; ex=ThreadPoolExecutor(s.threads); last=-1; every=max(1,round(s.fps/2))
        for k in range(s.N):
            t=k*dt; a=int(t); q=t-a; A,B=S[a],S[a+1]; R=A.copy(); R[:,:2]=A[:,:2]*(1-q)+B[:,:2]*q; R[:,2]=A[:,2]+q*((B[:,2]-A[:,2]+math.pi)%(2*math.pi)-math.pi); on=R[:,F["on"]]>.5; QA=s.shape(R,E,w)
            if last!=a: QB=s.shape(B,G,v_); last=a
            Q=QA*(1-q)+QB*q; cl=np.where(np.isin(R[:,3],FL),2,np.where(np.isin(R[:,3],DO),1,0))          # a change of pose takes a second, it does not jump
            err=rho*err+math.sqrt(1-rho**2)*g.normal(0,1,err.shape); ms=lasting(g,ms,miss,dt); wc=lasting(g,wc,wrong,dt); wk=lasting(g,wk,wrong,dt); ml=lasting(g,ml,.08,dt)
            if flip: fl=lasting(g,fl,flip,dt)
            if k%every==0: d8=w[:,:24].copy(); list(ex.map(lambda c:draw(d8,on,C[c],f[c],*buf[c]),range(nc)))
            out=[]; rear=set(); baby=[]
            for c in range(nc):
                I,cnt=buf[c][1],buf[c][2]; v=cnt[:,1]/np.maximum(cnt[:,0],1); big=on&(cnt[:,1]>25); d=Q-C[c][:,3]; x,y,zz=d@C[c][:,0],d@C[c][:,1],-(d@C[c][:,2]); z1=np.maximum(zz,.2); U=w_/2+f[c]*x/z1; V=h_/2-f[c]*y/z1; ins=(zz>.2)&(U>=0)&(U<w_)&(V>=0)&(V<h_); own=ins&(I[np.clip(V,0,h_-1).astype(int),np.clip(U,0,w_-1).astype(int)]==np.arange(n)[:,None])
                ii=np.where(big&(v>.12)&~s.lamb&~ms[c]&(zz>.2).all(1))[0]; ii=ii[g.random(len(ii))<np.minimum(1,v[ii]/.35)]
                if len(ii):
                    e=s.px*np.where(own[ii],1.,3.); u=U[ii]+e*(.9*err[c,ii,:,0]+.45*g.normal(size=e.shape)); b=V[ii]+e*(.9*err[c,ii,:,1]+.45*g.normal(size=e.shape)); h=fl[c,ii]; u[h]=u[h][:,::-1]; b[h]=b[h][:,::-1]
                    k_=np.where(wc[c,ii],np.where(cl[ii]==1,np.where(ii%2==0,0,2),1),cl[ii]); kk=np.where(wk[c,ii]&~goat[ii],1-np.minimum(s.kind[ii],1),s.kind[ii]); out.append(np.c_[np.full(len(ii),c),ii,u[:,0],b[:,0],u[:,1],b[:,1],k_,kk,v[ii],own[ii].all(1)])
                for i in np.where(on&(cl==2)&~s.lamb&(cnt[:,1]>25)&own[:,1])[0]:                                      # can this camera look at her rear?
                    if (C[c][0,3]-Q[i,1,0])*math.cos(R[i,2])+(C[c][1,3]-Q[i,1,1])*math.sin(R[i,2])<.45: rear.add(int(i))
                for i in np.where(big&(v>.2)&s.lamb&~ml[c])[0]:                                                        # lambs: the middle of the box
                    if g.random()>min(1,v[i]/.55): continue
                    p=np.array([w[i,:12,0].mean(),w[i,:12,1].mean(),.10 if cl[i] else .24])-C[c][:,3]; a_,b_,z_=C[c][:,0]@p,C[c][:,1]@p,-(C[c][:,2]@p)
                    if z_<.2: continue
                    u,b=w_/2+f[c]*a_/z_+s.px*1.5*g.normal(),h_/2-f[c]*b_/z_+s.px*1.5*g.normal(); r=C[c][:,:3]@np.array([(u-w_/2)/f[c],-(b-h_/2)/f[c],-1.])
                    if r[2]<-.05: h=(.14-C[c][2,3])/r[2]; baby.append((C[c][0,3]+h*r[0],C[c][1,3]+h*r[1],h*math.hypot(r[0],r[1]),c))
            yield t,np.concatenate(out) if out else np.zeros((0,10)),rear,eyes.babies(baby)
if __name__=="__main__":
    f,net,st,mins,fps=sys.argv[1],sys.argv[2],float(sys.argv[3]),float(sys.argv[4]),float(sys.argv[5]); o={a.split("=")[0]:float(a.split("=")[1]) for a in sys.argv[6:]}; t0=time.time(); V=Views(f,net,st,mins,fps,**o); D=[np.c_[np.full(len(b),k),b] for k,(t,b,_,_) in enumerate(V)]
    np.savez(f[:-4]+f"_{net}_{st:g}_{fps:g}.views.npz",D=np.concatenate(D).astype(np.float32),X=V.S[:,V.E][:,:,:5].astype(np.float32),C=V.C,f=V.f,E=V.E,kind=V.kind[V.E],fps=fps,W=V.m["W"],Dp=V.m["D"],n=V.n,st=st); print(f[-8:-4],net,"cameras",len(V.f),"boxes per moment %.0f"%(sum(map(len,D))/V.N),"%.0f s, %.0f ms per moment"%(time.time()-t0,1000*(time.time()-t0)/V.N))
