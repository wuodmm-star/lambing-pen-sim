"""run a detector over folders of pictures (WSL). det.py <weights> <out.json> <conf> <imgsz> <folder or glob> ... [--classes a,b,c for open vocabulary]"""
import sys,glob,json,os
from ultralytics import YOLO, YOLOWorld, RTDETR
a=sys.argv[1:]; voc=None
if "--classes" in a: i=a.index("--classes"); voc=a[i+1].split(","); a=a[:i]
w,out,conf,sz=a[0],a[1],float(a[2]),int(a[3]); fs=sorted(f for p in a[4:] for f in (glob.glob(p+"/*") if os.path.isdir(p) else glob.glob(p)) if f.lower().endswith((".jpg",".png",".jpeg")))
m=YOLOWorld(w) if voc else RTDETR(w) if "detr" in w.lower() else YOLO(w)
if voc: m.set_classes(voc)
R={}
for i in range(0,len(fs),8):
    for f,r in zip(fs[i:i+8],m.predict(fs[i:i+8],conf=conf,imgsz=sz,verbose=False,device=0,half=True)): b=r.boxes; R[f]=dict(wh=[r.orig_shape[1],r.orig_shape[0]],det=[[int(c),round(float(p),3)]+[round(float(v),1) for v in x] for c,p,x in zip(b.cls,b.conf,b.xyxy)]); R[f].update(kp=[[[round(float(u),1),round(float(v),1),round(float(q),2)] for (u,v),q in zip(P,Q)] for P,Q in zip(r.keypoints.xy,r.keypoints.conf)] if r.keypoints is not None and r.keypoints.conf is not None else None)
json.dump(dict(names=m.names if isinstance(m.names,dict) else dict(enumerate(m.names)),R=R),open(out,"w")); print("pictures",len(fs),"with something",sum(bool(v["det"]) for v in R.values()))
