import json, urllib.request, urllib.parse, re, sys, os, concurrent.futures as cf
A="https://www.ebi.ac.uk/europepmc/webservices/rest/"
def get(u): return urllib.request.urlopen(urllib.request.Request(u,headers={"User-Agent":"literature-script/0.1"}),timeout=40).read()
Q={"gebhard":'DOI:"10.1002/vms3.71348"',"dystocia_review":'TITLE:"dystocia in sheep"',"labour_ewe":'(ewe OR ewes) AND (parturition OR lambing) AND behaviour AND (straining OR "second stage") AND OPEN_ACCESS:Y',
"lamb_stand":'lamb AND ("time to stand" OR "latency to stand") AND (birth OR neonatal) AND OPEN_ACCESS:Y',"malpres":'(malpresentation OR maldisposition OR "fetal malposition") AND (ewe OR ewes OR lambing) AND OPEN_ACCESS:Y',
"lying":'sheep AND "lying time" AND (housed OR indoor) AND (bouts) AND OPEN_ACCESS:Y',"gait":'sheep AND gait AND (kinematics OR "joint angle") AND (ovine) AND OPEN_ACCESS:Y',"bones":'sheep AND ("femur length" OR "metacarpal length" OR "humerus length") AND (tibia) AND OPEN_ACCESS:Y',
"pelvis":'(ewe OR ewes) AND (pelvimetry OR "pelvic area" OR "conjugate diameter") AND OPEN_ACCESS:Y',"accel":'(ewe OR ewes) AND parturition AND (accelerometer) AND OPEN_ACCESS:Y',"vertebrae":'sheep AND ("thoracolumbar" OR "vertebral number") AND vertebrae AND ribs AND OPEN_ACCESS:Y',"iup":'ewe AND "intrauterine pressure" AND parturition'}
def s(k):
    r=json.loads(get(A+"search?format=json&pageSize=12&resultType=lite&query="+urllib.parse.quote(Q[k])))
    return k,r["hitCount"],r["resultList"]["result"]
with cf.ThreadPoolExecutor(4) as ex:
    for k,n,rs in ex.map(s,Q):
        print("##",k,n)
        for r in rs: print("  ",r.get("pmcid"),r.get("isOpenAccess"),r.get("pubYear"),r["title"][:130])
