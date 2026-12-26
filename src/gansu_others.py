"""proposals for the sheep and lambs that are NOT marked in the Gansu pictures: boxes of two ready-made models -> data/real/gansu/others_<part>.json. gansu_others.py <part> <parts>"""
import sys,json,glob
from ultralytics import YOLO,YOLOWorld
k,n=int(sys.argv[1]),int(sys.argv[2]); F=sorted(f for s in("train","val","test") for f in glob.glob(f"data/real/gansu/{s}/*.jpg"))[k::n]
A=YOLO("yolo/yolo26x.pt"); B=YOLOWorld("yolo/yolov8x-worldv2.pt"); B.set_classes(["adult sheep","newborn lamb"]); R={}
sh=[i for i,v in A.names.items() if v in("sheep","dog","cat","cow","teddy bear","bird")]
for i in range(0,len(F),4):
    P=F[i:i+4]; a=A.predict(P,conf=.15,imgsz=960,classes=sh,verbose=False,device=0); b=B.predict(P,conf=.08,imgsz=800,verbose=False,device=0)
    for f,x,y in zip(P,a,b): R[f]=dict(wh=[x.orig_shape[1],x.orig_shape[0]],coco=[[round(float(p),2),*[round(float(v)) for v in q]] for p,q in zip(x.boxes.conf,x.boxes.xyxy)],world=[[int(c),round(float(p),2),*[round(float(v)) for v in q]] for c,p,q in zip(y.boxes.cls,y.boxes.conf,y.boxes.xyxy)])
    if i%100==0: print(i,len(F),flush=True); json.dump(R,open(f"data/real/gansu/others_{k}.json","w"))
json.dump(R,open(f"data/real/gansu/others_{k}.json","w")); print("done",len(R))
