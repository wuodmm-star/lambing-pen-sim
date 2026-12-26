"""alerts of a set of nights. night_eval.py <name> <det json> [key=value ...] [--score]
Without --score it only writes the alerts (runs/<name>/alerts.json) and never opens the truth; with --score it opens the sealed truth, prints its SHA-256 and compares."""
import sys,json,hashlib,os; sys.path.insert(0,"src"); import watch as W
name,det=sys.argv[1:3]; p={k:float(v) for k,v in (a.split("=") for a in sys.argv[3:] if "=" in a)}; f=f"runs/{name}/cams.json"
K=json.load(open(f)) if os.path.exists(f) else W.calib(f"runs/{name}/raw",f); N=W.load(det); A={}
for n,D in sorted(N.items()): A[n]=W.watch(D,K,p)
json.dump(dict(param={**W.DEF,**p},alerts=A),open(f"runs/{name}/alerts.json","w")); print("nights",len(A),"messages",{k:sum(a["kind"]==k for x in A.values() for a in x) for k in("signs","stuck","born")})
if "--score" in sys.argv:
    b=open(f"runs/{name}/truth.json","rb").read(); print("truth sha256",hashlib.sha256(b).hexdigest()); T=json.loads(b)["truth"]; tot={}
    for n,D in sorted(N.items()):
        r=W.score(A[n],T[int(n[len(name):])],D[-1][0]); print(n,{k:v for k,v in r.items()})
        for k,v in r.items(): tot[k]=tot.get(k,[] if isinstance(v,list) else 0)+v
    h=sum(D[-1][0] for D in N.values())/3600; m=lambda v: sorted(v)[len(v)//2] if v else None
    print(f"TOTAL {h:.0f} pen-hours | births found within 10 min {tot['found']}/{tot['births']}, median delay {m(tot['delay'])} s | difficult births {tot['hard_found']}/{tot['hard']}, median {m(tot['hard_delay'])} s after start | labour noticed before the birth {tot['labour_found']}/{tot['labour']}, median lead {m(tot['lead'])} s | false per 10 h: born {tot['false_born']/h*10:.1f}, stuck {tot['false_stuck']/h*10:.1f}, signs {tot['false_signs']/h*10:.1f}")
