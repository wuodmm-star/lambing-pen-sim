"""What every camera would see, without rendering a picture: the solid bodies (24 discs per animal) are drawn into a small depth picture per camera, so hiding behind each other is real.
From the visible animals: the two trunk joints (shoulder, rump) with picture errors -> place on the floor and direction -> the views of all cameras are joined."""
import sys,json,math,numpy as np; sys.path.insert(0,"src"); import bodies as BO, pen_sim as P; from numba import njit; from scipy.optimize import linear_sum_assignment as pair
F=P.FI; w_,h_=480,270
def layout(net,W,D,z=2.7):
    r=round
    if net=="mix": return layout("roof",W,D,z)+layout("corner",W,D,z)            # roof cameras for the places, four oblique ones for the rear ends
    if net=="roof": nx,ny=max(1,r(W/4.6)),max(1,r(D/3.6)); return [[W*(i+.5)/nx,D*(j+.5)/ny,z,W*(i+.5)/nx+.02,D*(j+.5)/ny+.15,0,103] for j in range(ny) for i in range(nx)]
    if net=="wall": nx=max(2,r(W/4.6)); return [[W*(i+.5)/nx,.15 if k==0 else D-.15,min(z,2.6),W*(i+.5)/nx,D*(.33 if k==0 else .67),0,100] for k in range(2) for i in range(nx)]
    return [[x,y,min(z,2.6),W/2+(x-W/2)*.35,D/2+(y-D/2)*.35,0,96] for x in(.15,W-.15) for y in(.15,D-.15)]
def cam(c):
    p,t=np.array(c[:3],float),np.array(c[3:6],float); f=(t-p)/np.linalg.norm(t-p); r=np.cross(f,[0,0,1.]); r/=np.linalg.norm(r); return np.c_[r,np.cross(r,f),-f,p],w_/2/math.tan(math.radians(c[6])/2)
@njit(cache=True,fastmath=True)
def draw(w,on,C,f,Z,I,cnt,own):
    """w: (n,24,5) discs in the pen. depth + number buffer; cnt[n,2]: pixels of the animal alone / visible"""
    Z[:]=1e9; I[:]=-1; own[:]=-1; H,W=Z.shape; n=len(w); cnt[:]=0
    for i in range(n):
        if not on[i]: continue
        for k in range(24):
            x,y,z0,z1,r=w[i,k]
            if r<=0: continue
            m=max(1,int(math.ceil((z1-z0)/max(.05,1.3*r))))
            for q in range(m):
                z=z0+(q+.5)*(z1-z0)/m; rr=max(r,(z1-z0)/m*.5) if r>.07 else max(r,.03); dx=x-C[0,3]; dy=y-C[1,3]; dz=z-C[2,3]; a=C[0,0]*dx+C[1,0]*dy+C[2,0]*dz; b=C[0,1]*dx+C[1,1]*dy+C[2,1]*dz; d=-(C[0,2]*dx+C[1,2]*dy+C[2,2]*dz)
                if d<.25: continue
                u=W/2+f*a/d; v=H/2-f*b/d; s=f*rr/d
                for py in range(max(0,int(v-s)),min(H,int(v+s)+1)):
                    e=s*s-(py+.5-v)**2
                    if e<=0: continue
                    e=math.sqrt(e)
                    for px in range(max(0,int(u-e+.5)),min(W,int(u+e+.5))):
                        if own[py,px]!=i: own[py,px]=i; cnt[i,0]+=1
                        if d-rr*.7<Z[py,px]: Z[py,px]=d-rr*.7; I[py,px]=i
    for py in range(H):
        for px in range(W):
            if I[py,px]>=0: cnt[I[py,px],1]+=1
class Eyes:
    def __init__(s,S,m,net,seed=0,px=3.,miss=.03):
        s.S=S; s.m=m; s.n=S.shape[1]; s.cams=[cam(c) for c in layout(net,m["W"],m["D"])]; s.g=np.random.default_rng(seed); s.px=px*w_/1280; s.miss=miss
        s.lamb=np.array(m["is_lamb"],bool); goat=np.array([k=="goat" for k in m["kinds"]]); s.kind=[str(k) for k in m["kinds"]]; s.rig=np.where(s.lamb,2,0)+goat; sz=np.array(m["size"],float); s.size,s.fat=sz[:,0],sz[:,1]; s.var=np.arange(s.n)%4; s.buf=(np.zeros((h_,w_)),np.zeros((h_,w_),np.int64),np.zeros((s.n,2),np.int64),np.zeros((h_,w_),np.int64)); s.E=np.zeros((s.n,BO.NE,5)); s.err=s.g.normal(0,1,(len(s.cams),s.n,2,2))
    def rows(s,t):
        a=min(int(t),len(s.S)-2); q=t-a; A,B=s.S[a],s.S[a+1]; R=A.astype(float).copy(); R[:,:2]=A[:,:2]*(1-q)+B[:,:2]*q; R[:,2]=A[:,2]+q*((B[:,2]-A[:,2]+math.pi)%(2*math.pi)-math.pi); return R
    def look(s,t,dt):
        """-> list per camera of (true index, x, y, heading, class, visible share, distance, error estimate)"""
        R=s.rows(t); n=s.n; on=R[:,F["on"]]>.5; pa=R[:,3].astype(np.int64); pb=R[:,4].astype(np.int64)
        BO.shapes(BO.TAB,BO.OFF,BO.CNT,BO.MODE,s.rig,pa,pb,R[:,5],s.var,(R[:,6]>=0).astype(np.int64),R[:,7],R[:,8],s.size,s.fat,np.zeros(n),s.E); w=np.zeros((n,BO.NE,5)); [BO.world(s.E[i],R[i,0],R[i,1],R[i,2],w[i]) for i in range(n)]
        cl=np.where(np.isin(pa,list(P.FLAT)),2,np.where(np.isin(pa,list(P.DOWN)),1,0)); T=w[:,:6]; lx=s.E[:,:6,0]; fr=lx.argmax(1); bk=lx.argmin(1); J=np.stack([T[np.arange(n),fr],T[np.arange(n),bk]],1); Q=np.stack([J[...,0],J[...,1],(J[...,2]+J[...,3])/2],2); out=[]
        rho=math.exp(-dt/20); s.err=rho*s.err+math.sqrt(1-rho**2)*s.g.normal(0,1,s.err.shape); s.vis=np.zeros(n); s.baby=[]; s.rear=set()
        for c,(C,f) in enumerate(s.cams):
            Z,I,cnt,own=s.buf; draw(w[:,:24],on,C,f,Z,I,cnt,own); v=cnt[:,1]/np.maximum(cnt[:,0],1); O=[]; s.vis=np.maximum(s.vis,np.where(cnt[:,1]>25,v,0))
            for i in np.where(on&(cnt[:,1]>25)&(v>.12)&~s.lamb)[0]:
                if s.g.random()>(1-s.miss)*min(1,v[i]/.35): continue
                p=[]
                for k in(0,1):
                    d=Q[i,k]-C[:,3]; a,b,z=C[:,0]@d,C[:,1]@d,-(C[:,2]@d)
                    if z<.2: break
                    u,y=w_/2+f*a/z,h_/2-f*b/z; seen=0<=u<w_ and 0<=y<h_ and I[int(y),int(u)]==i; e=s.px*(1. if seen else 3.); u+=e*(s.err[c,i,k,0]*.9+.45*s.g.normal()); y+=e*(s.err[c,i,k,1]*.9+.45*s.g.normal())
                    r=C[:,:3]@np.array([(u-w_/2)/f,-(y-h_/2)/f,-1.]); hz=((.60,.27,.20)[cl[i]]) if i<0 else (.60,.27,.20)[cl[i]]
                    if r[2]>-.05: break
                    q=(hz-C[2,3])/r[2]; p.append((C[0,3]+q*r[0],C[1,3]+q*r[1],q*math.hypot(r[0],r[1]),seen))
                if len(p)<2: continue
                k=cl[i] if s.g.random()>.04 else min(2,max(0,cl[i]+s.g.choice([-1,1]))); O.append((int(i),(p[0][0]+p[1][0])/2,(p[0][1]+p[1][1])/2,math.atan2(p[0][1]-p[1][1],p[0][0]-p[1][0]),int(k),float(v[i]),p[0][2],(.05+.03*p[0][2])*(1 if p[0][3] and p[1][3] else 2),s.kind[i] if s.g.random()>.04 else "white"))
            out.append(O)
            for i in np.where(on&(cnt[:,1]>25)&(v>.2)&s.lamb)[0]:                      # lambs: the middle of the box
                if s.g.random()>.92*min(1,v[i]/.55): continue
                p=np.array([w[i,:12,0].mean(),w[i,:12,1].mean(),.10 if cl[i] else .24]); d=p-C[:,3]; a,b,z=C[:,0]@d,C[:,1]@d,-(C[:,2]@d)
                if z<.2: continue
                u,y=w_/2+f*a/z+s.px*1.5*s.g.normal(),h_/2-f*b/z+s.px*1.5*s.g.normal(); r=C[:,:3]@np.array([(u-w_/2)/f,-(y-h_/2)/f,-1.])
                if r[2]>-.05: continue
                q=(.14-C[2,3])/r[2]; s.baby.append((C[0,3]+q*r[0],C[1,3]+q*r[1],q*math.hypot(r[0],r[1]),c))
            for i in np.where(on&(cl==2)&~s.lamb&(cnt[:,1]>25))[0]:                # can this camera see her rear?
                d=Q[i,1]-C[:,3]; a,b,z=C[:,0]@d,C[:,1]@d,-(C[:,2]@d); u,y=w_/2+f*a/max(z,.2),h_/2-f*b/max(z,.2)
                if z>.2 and 0<=u<w_ and 0<=y<h_:
                    k=I[int(y),int(u)]; away=(C[0,3]-Q[i,1,0])*math.cos(R[i,2])+(C[1,3]-Q[i,1,1])*math.sin(R[i,2])
                    if k==i and away<.45: s.rear.add(int(i))
        return out
def join(views):
    """all cameras -> one list [(x,y,class,None,heading,true index)]. Near views first; a far (inaccurate) view may only add a sheep where none is known yet."""
    G=[]
    for lo,hi in((0,2.2),(2.2,4.),(4.,9.)):
        for V in views:
            V=[o for o in V if lo<=o[6]<hi]
            if not V: continue
            hit={}; M=None
            if G:
                M=np.array([[math.hypot(g[0]-o[1],g[1]-o[2])/(2.2*math.sqrt(1/g[3]+o[7]**2)+.05)+(1-math.cos(g[2]-o[3]))*.5 for o in V] for g in G]); free=np.array([id(V[0]) and all(q[3] is not views[c] for q in g[4]) for c,g in ((next(k for k,x in enumerate(views) if V[0] in x),g) for g in G)]); a,b=pair(np.where(free[:,None],np.minimum(M,1.),2.)); hit={j:i for i,j in zip(a,b) if free[i] and M[i,j]<1.}
            src=next(x for x in views if V[0] in x)
            for j,o in enumerate(V):
                k=1/o[7]**2
                if j in hit: g=G[hit[j]]; t=g[3]+k; g[0]+=(o[1]-g[0])*k/t; g[1]+=(o[2]-g[1])*k/t; g[2]=math.atan2(g[3]*math.sin(g[2])+k*math.sin(o[3]),g[3]*math.cos(g[2])+k*math.cos(o[3])); g[3]=t; g[4].append((k,o[4],o[0],src,o[8]))
                elif lo==0 or not G or min(math.hypot(g[0]-o[1],g[1]-o[2]) for g in G)>.35+1.5*o[7]*(lo>2.5): G.append([o[1],o[2],o[3],k,[(k,o[4],o[0],src,o[8])]])
    return [(g[0],g[1],max(g[4],key=lambda q:q[0])[1],None,g[2],max(g[4],key=lambda q:q[0])[2],max(g[4],key=lambda q:q[0])[4]) for g in G]
def babies(B):
    """lambs seen by several cameras count once"""
    G=[]
    for x,y,d,c in sorted(B,key=lambda b:b[2]):
        q=min((g for g in G if c not in g[2]),key=lambda g:math.hypot(g[0]-x,g[1]-y),default=None)
        if q and math.hypot(q[0]-x,q[1]-y)<.22+.05*d: q[2].add(c)
        else: G.append([x,y,{c}])
    return [(g[0],g[1]) for g in G]
if __name__=="__main__":
    f=sys.argv[1]; z=np.load(f,allow_pickle=True); S=z["S"]; m=json.loads(str(z["meta"])); E=np.where(~np.array(m["is_lamb"],bool))[0]; import time
    for net in("roof","wall","corner"):
        e=Eyes(S,m,net); e.look(0,1); er=[];df=[];un=[];dup=[];t0=time.time(); T=range(60,len(S),len(S)//40)
        for t in T:
            G=join(e.look(t,60)); R=S[t]; un.append((e.vis[E]<.12).mean()); I=[g[5] for g in G]; dup.append(len(I)-len(set(I))); X={g[5]:np.array(g[:2])-R[g[5],:2] for g in G}; er+=[np.hypot(*v) for v in X.values()]; K=list(X); df+=[np.hypot(*(X[a]-X[b])) for a in K for b in K if a<b and np.hypot(*(R[a,:2]-R[b,:2]))<.8]
        print(f[-8:-4],net,"cameras",len(e.cams),"| ewes no camera sees %.1f%%"%(100*np.mean(un)),"| listed twice per moment %.1f"%np.mean(dup),"| place error median %.2f 90%% %.2f m"%(np.median(er),np.percentile(er,90)),"| neighbours differ by median %.2f 90%% %.2f"%(np.median(df),np.percentile(df,90)),"| ms per moment %.0f"%(1000*(time.time()-t0)/len(T)))
