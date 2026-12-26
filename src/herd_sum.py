"""adds up the results of herd_test.py: python src/herd_sum.py <files...>"""
import json,sys,glob,numpy as np
F=sys.argv[1:] or sorted(glob.glob("runs/logic/*.herd.txt")); R=[json.loads(l) for f in F for l in open(f,encoding="utf8") if l.startswith('{"pen"')]; H=sum(r["hours"] for r in R); print("pens",len(R),"hours %.0f"%H)
for k in("labour","hard","lamb"): d=[x for r in R for x in r[k][2]]; print(k,"found",sum(r[k][1] for r in R),"of",sum(r[k][0] for r in R),"delay s median/90%/max",(np.median(d),np.percentile(d,90),max(d)) if d else None,*(["(within 5 min; earliest %d s)"%min(d)] if k=="labour" and d else []))
if "labour_too_early" in R[0]: print("labour called more than 10 min before the first push:",sum(r["labour_too_early"][1] for r in R),"of",sum(r["labour_too_early"][0] for r in R),"ewes; minutes and reason",[x for r in R for x in r["labour_too_early"][2]])
for k in("normal_called_hard","finished","same_number_during_labour"): a,b=np.sum([r[k] for r in R],0); print(k,(a,b))
print("needless per pen and 12 h night",{k:round(12/H*sum(r["false"][k] for r in R),1) for k in("soon","labour","hard","lamb")}); print("numbers right after 1 h",[round(r["id1h"],2) for r in R],"at the end",[round(r["id5h"],2) for r in R])
if "soon" in R[0]: d=[x for r in R for x in r["soon"][2]]; print("soon shown before",sum(r["soon"][1] for r in R),"of",sum(r["soon"][0] for r in R),"births, minutes ahead (median)",np.median(d)/60 if d else None)
