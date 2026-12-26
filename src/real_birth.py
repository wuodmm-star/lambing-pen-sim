"""do the state rules of herd.py work on the REAL birth (Tjotta, postures read by eye)? real_birth.py [push=none|60] [parts=0|1] [birth=1|2|all] [rule=value] -> times of the messages, birth = 1845 s"""
import sys,json,numpy as np; sys.path.insert(0,"src"); import herd
o=dict(a.split("=") for a in sys.argv[1:]); T=json.load(open("data/real/tjotta/truth.json")); on=lambda k,t: any(a<=t<b for a,b in T[k]); g=np.random.default_rng(0)
W=herd.Herd(1,**{k:float(v) for k,v in o.items() if k in herd.DEF}); two=o.get("birth")=="2"; al=o.get("birth")=="all"; T["flatall"]=T["flat"]+T["flat_between"]+T["flat2"]; B=T["born2" if two else "born"]; F="flatall" if al else "flat2" if two else "flat"; E=[T["born"],T["born2"]] if al else [B]
for t in np.arange(7300 if two else 0,E[-1]+700,.5):
    fl=on(F,t); c=2 if fl else 1 if (not two and on("maybe_lying",t)) else 0; pu=None
    if o.get("push","none")!="none": pu=int(g.random()<(float(o["push"])/100 if fl and (t%6.5)<2.6 else .03))
    parts=[(1.,.4,.1)] if o.get("parts","1")=="1" and any(b-88<=t<b for b in E) and g.random()<.3 else []
    W.step(t,[(1.,1.,c,pu,True,True)],parts,[(1.2,.3)] if t>=E[0] and g.random()<.7 else [])
print(o,[(m["kind"],f"{(m['t']-B)/60:+.1f} min") for m in W.out],"lay down",len(W.E[0].downs))
