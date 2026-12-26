import gzip, json, sys, os, re, urllib.request, concurrent.futures as cf
root=sys.argv[1]; pat=re.compile(sys.argv[2],re.I); B="https://huggingface.co/datasets/allenai/objaverse/resolve/main/"
p=json.load(gzip.open(f"{root}/paths.json.gz")); sh=sorted({v.split("/")[1] for v in p.values()})
def one(s):
    f=f"{root}/meta/{s}.json.gz"
    if not os.path.exists(f): urllib.request.urlretrieve(B+f"metadata/{s}.json.gz",f+".part"); os.replace(f+".part",f)
    out=[]
    for u,m in json.load(gzip.open(f)).items():
        t=m["name"]+" "+" ".join(x["name"] for x in m["tags"])
        if pat.search(t): out.append((m["likeCount"],u,m["license"],m["faceCount"],m["animationCount"],m["name"],[x["name"] for x in m["tags"]][:7]))
    return out
R=[]
with cf.ThreadPoolExecutor(12) as ex:
    for r in ex.map(one,sh): R+=r
json.dump(R,open(f"{root}/search.json","w"))
print(len(sh),"shards",len(R),"hits")
