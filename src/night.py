"""A whole night in one pen: what the cameras report -> follow.py -> for every number twice a second where she is. Kept in a file, so that the rules for the states can be tested in a minute.
python src/night.py <pen.npz> [net=mix] [fps=4] [hours=99] [px=3] [miss=.03] [wrong=.04] [flip=0] [tag=]   -> <pen>_<net><tag>.night.npz + one line of numbers"""
import sys,json,math,time,collections,numpy as np; sys.path.insert(0,"src"); from views import Views; from follow import Follow
f=sys.argv[1]; o=dict(a.split("=") for a in sys.argv[2:]); net=o.get("net","mix"); fps=float(o.get("fps",4)); hrs=float(o.get("hours",99)); V=Views(f,net,0,None if hrs>=99 else hrs*60,fps,**{k:float(o[k]) for k in("px","miss","wrong","flip") if k in o}); n=V.n; T=Follow(V.C,V.f,V.start(),px=V.px); nc=len(V.f); idx={int(e):i for i,e in enumerate(V.E)}
keep=round(fps/2); K=V.N//keep+1; Z=np.full((K,n,6),np.nan,np.float32); RE=np.zeros((K,n),bool); BA=[]; own=np.arange(n); pend={}; ev=[]; right=[]; t0=time.time(); cnt=np.zeros((n,n))
for k,(t,B,rear,baby) in enumerate(V):
    if k==0: Z[0,:,:3]=[(x,y,h) for x,y,_,h in V.start()]; Z[0,:,3]=[c for _,_,c,_ in V.start()]; Z[0,:,4]=np.arange(n); Z[0,:,5]=1; BA.append(baby); continue
    R=np.concatenate(T.step(t,[B[B[:,0]==c][:,[2,3,4,5,6,7,9]] for c in range(nc)])); B=B[np.argsort(B[:,0],kind="stable")]; cnt[:]=0; q=R>=0; np.add.at(cnt,(R[q],[idx[int(i)] for i in B[q,1]]),1); hit=cnt.any(1); now=np.where(hit,cnt.argmax(1),-1); s=V.S[int(t)][V.E]
    for i in np.where((now>=0)&(now!=own)|np.isin(np.arange(n),list(pend)))[0]:                                       # which real ewe carries this number?
        b,c=now[i],own[i]
        if b<0: continue
        if b==c or np.hypot(*(T.S[i,:2]-s[c,:2]))<np.hypot(*(T.S[i,:2]-s[b,:2])): pend.pop(i,None); continue
        p=pend.get(i)
        if not p or p[1]!=b: p=pend[i]=[t,b,0]
        p[2]+=1
        if p[2]>=2*fps: ev.append((round(p[0],1),int(i),int(c),int(b))); own[i]=b; pend.pop(i)
    if k%keep==0:
        j=k//keep; Z[j,:,:3]=T.S[:,:3]; Z[j,:,3]=T.cl.argmax(1); Z[j,:,4]=now; Z[j,:,5]=t-T.last<1.6; RE[j]=[int(e) in rear for e in V.E]; BA.append(baby)
        if j%1200==0: right.append(round(float((own==np.arange(n)).mean()),2)); print(f"{t/60:.0f} min right {right[-1]} changes {len(ev)} {1000*(time.time()-t0)/k:.0f} ms",file=sys.stderr,flush=True)
J=j+1; np.savez_compressed(f[:-4]+f"_{net}{o.get('tag','')}.night.npz",Z=Z[:J],RE=RE[:J],baby=np.array([(k,x,y) for k,b in enumerate(BA[:J]) for x,y in b],np.float32).reshape(-1,3),ev=np.array(ev),step=keep/fps)
print(json.dumps(dict(pen=f[-8:-4],net=net,fps=fps,ewes=n,hours=round(V.N/fps/3600,2),right_at_the_end=float((own==np.arange(n)).mean()),right_every_10_min=right,changes=len(ev),per_ewe_hour=round(len(ev)/n/(V.N/fps/3600),3),seconds=round(time.time()-t0))))
