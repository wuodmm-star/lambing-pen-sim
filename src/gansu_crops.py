"""every sheep box in the Gansu pictures -> CLIP description, for sorting into ewe up / lying / lamb : data/real/gansu/crops.npz"""
import json,cv2,numpy as np,torch,clip; from PIL import Image
R=json.load(open("data/real/gansu/others_0.json")); M={}
for s in("train","val","test"):
    d=json.load(open(f"data/real/gansu/{s}.json")); C={c["id"]:c["name"] for c in d["categories"]}; I={i["id"]:i["file_name"] for i in d["images"]}
    for a in d["annotations"]: b=a["bbox"]; M[f"data/real/gansu/{s}/"+I[a["image_id"]]]=([b[0],b[1],b[0]+b[2],b[1]+b[3]],C[a["category_id"]])
def iou(a,b): w=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1])); return w/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-w+1e-9)
m,pre=clip.load("ViT-B/32",device="cuda"); m=m.float(); F=[];B=[];X=[];buf=[]
def flush():
    if buf:
        with torch.no_grad(): X.append(torch.nn.functional.normalize(m.encode_image(torch.stack(buf).cuda()),dim=1).cpu().numpy()); buf.clear()
for f,v in R.items():
    im=Image.open(f).convert("RGB"); g,act=M[f]; W,H=v["wh"]; L=[(1.,*g,act)]; K=[g]
    P=[(p,*b,"") for p,*b in v["coco"] if p>=.2]+[(p,*b,"w") for c,p,*b in v["world"] if c==1 and p>=.12]
    for x in sorted(P,key=lambda q:-q[0]):
        b=x[1:5]
        if min(b[2]-b[0],b[3]-b[1])<28 or any(iou(b,k)>.55 for k in K): continue
        K.append(b); L.append(x)
    for p,x0,y0,x1,y1,a in L:
        e=.12*max(x1-x0,y1-y0); buf.append(pre(im.crop((max(0,x0-e),max(0,y0-e),min(W,x1+e),min(H,y1+e))))); F.append(f); B.append((p,x0,y0,x1,y1,["","w","standing","lying","pawing","walking","standing_lying","lying_standing"].index(a)))
        if len(buf)==128: flush()
flush(); np.savez("data/real/gansu/crops.npz",F=np.array(F),B=np.array(B,np.float32),X=np.concatenate(X)); print(len(F))
