import gzip, json, sys, os, urllib.request, concurrent.futures as cf
root = sys.argv[1]
B = "https://huggingface.co/datasets/allenai/objaverse/resolve/main/"
l = json.load(gzip.open(f"{root}/lvis.json.gz")); p = json.load(gzip.open(f"{root}/paths.json.gz"))
uids = {u: k for k in ["sheep", "goat", "lamb_(animal)", "ram_(animal)"] for u in l[k]}
shards = {p[u].split("/")[1] for u in uids}
os.makedirs(f"{root}/meta", exist_ok=True); os.makedirs(f"{root}/glb", exist_ok=True)
def get(url, out):
    if not os.path.exists(out):
        urllib.request.urlretrieve(url, out + ".part"); os.replace(out + ".part", out)
    return out
with cf.ThreadPoolExecutor(16) as ex:
    list(ex.map(lambda s: get(B + f"metadata/{s}.json.gz", f"{root}/meta/{s}.json.gz"), shards))
    list(ex.map(lambda u: get(B + p[u], f"{root}/glb/{u}.glb"), uids))
rows = []
for u, k in uids.items():
    m = json.load(gzip.open(f"{root}/meta/{p[u].split('/')[1]}.json.gz"))[u]
    rows.append(dict(uid=u, cat=k, name=m["name"], lic=m["license"], faces=m["faceCount"], anim=m["animationCount"],
        likes=m["likeCount"], tags=[t["name"] for t in m["tags"]], user=m["user"]["username"], url=m["viewerUrl"], mb=round(os.path.getsize(f"{root}/glb/{u}.glb")/1e6, 1)))
json.dump(rows, open(f"{root}/models.json", "w"), indent=1)
for r in sorted(rows, key=lambda r: (r["cat"], -r["faces"])):
    print(r["cat"][:5], r["uid"][:8], r["lic"], r["faces"], "a%d" % r["anim"], "%.1fMB" % r["mb"], r["name"][:40], "|", ",".join(r["tags"])[:70])
