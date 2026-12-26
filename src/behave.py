"""what do the ewes do with their time, and do lying ones slide? behave.py <pen.npz> ..."""
import numpy as np,json,sys; sys.path.insert(0,"src"); import pen_sim as P; F=P.FI
for f in sys.argv[1:]:
    z=np.load(f,allow_pickle=True); S=z["S"]; n=json.loads(str(z["meta"]))["n"]; L=S[:,:n]; T=len(S); a=T//4; c=np.bincount(L[a:,:,3].astype(int).ravel(),minlength=20)/((T-a)*n); g=lambda *q:round(100*sum(float(c[P.PI[x]]) for x in q))
    d=np.hypot(np.diff(L[...,0],axis=0),np.diff(L[...,1],axis=0)); down=np.isin(L[1:,:,3],list(P.DOWN))&np.isin(L[:-1,:,3],list(P.DOWN)); h=T/3600
    print(f[-7:-4],"ewes",n,"| lying %d%% feeding %d%% standing %d%% walking %d%% licking %d%%"%(g("STERNAL","STERNAL_LOW","LATERAL","LATERAL_REST"),g("FEED"),g("STAND","LOOKBACK","HEADUP"),g("WALK"),g("LICK")),"| m walked/h %.0f"%(d[~down].sum()/n/h),"| lying ones slide cm/h %.0f, share of seconds with a slide > 1 cm %.1f%%"%(100*d[down].sum()/n/h,100*(d[down]>.01).mean()),"| ate at all %d%%"%(100*(L[:,:,3]==P.PI["FEED"]).any(0).mean()))
