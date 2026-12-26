"""real exam of joints and postures: LambingSheep (Gansu lambing shed, one ewe marked per picture). gansu_exam.py <weights> <imgsz> [split=test] [conf=.25] [draw=out.jpg]
found = a ewe box overlapping the marked one by more than half; joints in % of the length neck-tail (a ewe: about 75 cm, so 4 % = 3 cm); turned = head and tail exchanged"""
import sys,json,os,random,numpy as np,cv2
from ultralytics import YOLO
import os; DEV=0 if os.environ.get('CUDA_VISIBLE_DEVICES','x') else 'cpu'      # CUDA_VISIBLE_DEVICES= : on the processor, while the card is training
a=dict(x.split("=",1) for x in sys.argv[3:]); sp=a.get("split","test"); R="data/real/gansu/"; d=json.load(open(R+sp+".json")); C={c["id"]:c["name"] for c in d["categories"]}; I={i["id"]:R+sp+"/"+i["file_name"] for i in d["images"]}
A=[x for x in d["annotations"] if os.path.exists(I[x["image_id"]])]; m=YOLO(sys.argv[1]); N=m.names; pose="pose" in m.task
OUR=[0,2,4,5,6,7,8,9,10,11,12,13,14,15,16]; HIS=[2,3,4,5,8,6,9,7,10,11,14,12,15,13,16]; NAME="nose neck tail elbow knee fhoof stifle hock hhoof".split(); GR=[0,1,2,3,3,4,4,5,5,6,6,7,7,8,8]
TL=json.load(open(R+'test_lambs.json')) if sp=='test' else {}; LB=[]; ov=lambda a,b:(lambda w:w/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-w+1e-9))(max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1])))
rows=[]; err=[[] for _ in NAME]; T=[]; pick=set(random.Random(2).sample(range(len(A)),12))
for i in range(0,len(A),8):
    B=A[i:i+8]
    for j,(x,r) in enumerate(zip(B,m.predict([I[x["image_id"]] for x in B],conf=float(a.get("conf",.25)),imgsz=int(sys.argv[2]),verbose=False,device=DEV,half=False))):
        bx=x["bbox"]; g=np.array([bx[0],bx[1],bx[0]+bx[2],bx[1]+bx[3]],float); b=r.boxes.xyxy.cpu().numpy(); c=r.boxes.cls.cpu().numpy().astype(int); act=C[x["category_id"]]; q=np.array(x["keypoints"],float).reshape(17,3)
        ew=np.array([("ewe" in N[k]) or N[k]=="sheep" for k in c],bool) if len(c) else np.zeros(0,bool); w=np.clip(np.minimum(b[:,2:],g[2:])-np.maximum(b[:,:2],g[:2]),0,None).prod(1) if len(b) else np.zeros(0); iou=np.where(ew,w/(((b[:,2:]-b[:,:2]).prod(1) if len(b) else 0)+bx[2]*bx[3]-w+1e-9),0) if len(b) else w
        if TL:
            v=TL[I[x['image_id']]]; pl=[q for q,k in zip(b,c) if 'lamb' in N[k]]; LB.append((I[x['image_id']].rsplit('_',1)[0],[any(ov(q,l)>.4 for q in pl) for l in v['lamb']],sum(all(ov(q,l)<.2 for l in v['lamb']+v['unsure']) for q in pl)))
        row=dict(act=act,found=bool(len(iou) and iou.max()>.5),lamb=int(sum(N[k]=="lamb" for k in c)))
        if row["found"]:
            k=int(iou.argmax()); row["cls"]=N[c[k]]; L=np.hypot(*(q[3,:2]-q[4,:2]))
            if pose and L>.35*max(bx[2:]):
                p=r.keypoints.xy[k].cpu().numpy(); e=np.hypot(*(p[OUR]-q[HIS,:2]).T)/L; ok=q[HIS,2]==2; row["turned"]=bool(np.hypot(*(p[2]-q[4,:2]))+np.hypot(*(p[4]-q[3,:2]))<np.hypot(*(p[2]-q[3,:2]))+np.hypot(*(p[4]-q[4,:2]))); [err[GR[t]].append(e[t]) for t in range(15) if ok[t] and not row["turned"]]
        rows.append(row)
        if "draw" in a and i+j in pick: im=r.plot(line_width=2,font_size=14); cv2.rectangle(im,(int(g[0]),int(g[1])),(int(g[2]),int(g[3])),(255,255,255),2); s=360/im.shape[0]; im=cv2.resize(im,None,fx=s,fy=s)[:,:480]; cv2.putText(im,act,(5,18),0,.6,(0,0,255),2); T.append(cv2.copyMakeBorder(im,0,0,0,480-im.shape[1],0,cv2.BORDER_CONSTANT))
if T: cv2.imwrite(a["draw"],np.vstack([np.hstack(T[k:k+4]) for k in range(0,12,4)]))
f=[r for r in rows if r["found"]]; print(sys.argv[1],sys.argv[2],"pictures",len(rows),"| ewe found",len(f),f"{len(f)/len(rows):.2f}")
for k in C.values(): s=[r for r in rows if r["act"]==k]; print(f"  {k:15s} found {sum(r['found'] for r in s)}/{len(s)}",{n:sum(r.get('cls')==n for r in s) for n in sorted({r['cls'] for r in s if 'cls' in r})})
t=[r["turned"] for r in rows if "turned" in r]
if t: print("  head/tail exchanged",sum(t),"of",len(t)); print("  joint error median / 90 % in % of trunk:",{n:(round(100*float(np.median(e)),1),round(100*float(np.quantile(e,.9)),1)) for n,e in zip(NAME,err) if e})

if LB: cl={}; [cl.setdefault(k,[]).extend(h) for k,h,_ in LB if h]; print("  LAMBS found",sum(sum(h) for _,h,_ in LB),"of",sum(len(h) for _,h,_ in LB),"| different scenes",sum(any(h) for h in cl.values()),"of",len(cl),"| pictures with a wrong lamb",sum(w>0 for *_,w in LB),"of",len(LB))
