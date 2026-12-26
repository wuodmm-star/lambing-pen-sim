"""LambingSheep (CondorG, Hugging Face, Apache-2.0): 1775 pictures of ewes before lambing, 17 joints, fixed camera in a lambing shed in Gansu -> data/real/gansu"""
import json,os,time,urllib.request; from concurrent.futures import ThreadPoolExecutor
B="https://huggingface.co/datasets/CondorG/LambingSheep"; O="data/real/gansu/"; H={"User-Agent":"Mozilla/5.0 (research script)"}
get=lambda u:urllib.request.urlopen(urllib.request.Request(u,headers=H),timeout=60).read()
F=[s["rfilename"] for s in json.loads(get("https://huggingface.co/api/datasets/CondorG/LambingSheep"))["siblings"]]
def one(f):
    p=O+f
    if os.path.exists(p) and os.path.getsize(p): return 0
    os.makedirs(os.path.dirname(p) or O,exist_ok=True)
    for k in range(5):
        try: b=get(f"{B}/resolve/main/{f}"); open(p,"wb").write(b); return len(b)
        except Exception as e: time.sleep(5*(k+1)); m=e
    print(f,m,flush=True); return 0
with ThreadPoolExecutor(6) as ex: n=sum(ex.map(one,F))
print(len(F),"files",round(n/1e6),"MB")
