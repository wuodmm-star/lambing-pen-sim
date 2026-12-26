"""can every ewe keep her number for hours? positions as the cameras would give them (errors, misses, animals hidden for a while); the number of ewes in the pen is known, so nobody gets a new number.
python src/id_test.py <seconds between pictures> <share hidden> <marks 0/1: a painted number is read now and then> [pens]"""
import sys,json,glob,numpy as np; sys.path.insert(0,"src"); import pen_sim as P; from scipy.optimize import linear_sum_assignment as pair; F=P.FI
dt=int(sys.argv[1]); hid=float(sys.argv[2]); mark=int(sys.argv[3]); R=[]
for f in sorted(glob.glob("runs/logic/s*.npz"))[:int(sys.argv[4]) if len(sys.argv)>4 else 3]:
    z=np.load(f,allow_pickle=True); S=z["S"]; m=json.loads(str(z["meta"])); E=np.where(~np.array(m["is_lamb"],bool))[0]; n=len(E); g=np.random.default_rng(2); tr=json.load(open(f[:-4]+"_truth.json"))
    X=S[0,E,:2].copy(); V=np.zeros((n,2)); BI=g.normal(0,.12,(n,2)); rho=np.exp(-dt/60.); last=np.zeros(n); who=np.arange(n); H=g.random(n)<hid; good=[]; sw=0; at={}
    births={b:x["ewe"] for x in tr for b in x["born"]}
    for t in range(dt,len(S),dt):
        BI=rho*BI+g.normal(0,.12*np.sqrt(1-rho**2),(n,2))                            # the error of a still animal under a fixed camera changes slowly (about a minute) + 4 cm jitter from picture to picture
        flip=g.random(n)<dt/120.; H[flip]=g.random(flip.sum())<hid                      # hidden for about two minutes at a time
        I=np.where(~H&(g.random(n)>.08))[0]; d=S[t,E[I],:2]+BI[I]+g.normal(0,.04,(len(I),2))
        gap=t-last; far=((X[:,None]-d[None])**2).sum(2); pr=X+V*np.minimum(gap,4)[:,None]; mv=((pr[:,None]-d[None])**2).sum(2); go=np.minimum(.6,.02+.012*gap**.6)[:,None]; walking=(np.hypot(*V.T)>.15)[:,None]; go=np.where(walking,.8,go)
        sv=(.06**2+2*.12**2*(1-np.exp(-gap/60.)))[:,None]
        dens=lambda q,v: np.exp(-q/(2*v))/(6.283*v)
        C=-np.log((1-go)*dens(far,sv)+go*dens(mv,sv+(.25*np.minimum(gap,4)**1.0)[:,None]**2+(.12*np.maximum(gap-4,0))[:,None])+1e-30)          # most sheep stand or lie still; walkers go on in their direction
        away=np.log(np.where(gap>max(3*dt,8),.98,.12))[:,None]; C=C+away                                                  # an animal seen a moment ago is rarely missed; one hidden for long may stay hidden
        if mark: rd=g.random(len(I))<.05*min(dt,10)/10*2; C[:,rd]+=60; C[I[rd],np.where(rd)[0]]-=60  # the number on the back can be read in about 1 of 10 pictures
        a,b=pair(C); ok=((X[a]-d[b])**2).sum(1)<np.minimum(12,1.2+.9*np.sqrt(t-last[a]))**2; a,b=a[ok],b[ok]; V[a]=np.where((last[a]>=t-3)[:,None],.5*V[a]+.5*(d[b]-X[a])/np.maximum(1,t-last[a])[:,None],0); new=I[b]; sw+=int((who[a]!=new).sum()); who[a]=new; X[a]=d[b]; last[a]=t
        if t%60<dt: good.append((who==np.arange(n)).mean())
        for q in [q for q in births if q<=t]: e=list(E).index(births.pop(q)); at[q]=who[e]==e
    R.append((np.mean(good),good[-1],good[min(len(good)-1,59)],sw/len(S)*3600,sum(at.values()),len(at)))
R=np.array(R); print(f"every {dt:>2} s, hidden {hid:.0%}, painted numbers {'yes' if mark else 'no '}: right number after 1 h {R[:,2].mean():.0%}, after 5 h {R[:,1].mean():.0%} | swaps per hour and pen {R[:,3].mean():.1f} | right number at the birth {int(R[:,4].sum())}/{int(R[:,5].sum())}")
