"""real birth seen from the roof (Tjotta, lamb born at 1845 s): tjotta_exam.py <weights> <imgsz> [conf] : what a detector says every 30 s; f_0001 = 0 s"""
import sys,glob,collections; from ultralytics import YOLO,YOLOWorld
import os; DEV=0 if os.environ.get('CUDA_VISIBLE_DEVICES','x') else 'cpu'      # CUDA_VISIBLE_DEVICES= : on the processor, while the card is training
w,z,cf=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]) if len(sys.argv)>3 else .25; m=YOLOWorld(w) if "world" in w else YOLO(w)
if "world" in w: m.set_classes(["adult sheep","newborn lamb"])
F=sorted(glob.glob("data/real/tjotta/f_*.jpg")); c={"before":collections.Counter(),"after":collections.Counter()}; n=collections.Counter()
for i in range(0,len(F),8):
    for j,r in enumerate(m.predict(F[i:i+8],conf=cf,imgsz=z,verbose=False,device=DEV)):
        t=(i+j)*30; k="before" if t<1845 else "after"; n[k]+=1; x=r.boxes.xywh.cpu().numpy()
        S={m.names[int(q)] for q,b in zip(r.boxes.cls,x) if 55<b[0]<300}; [c[k].update([s]) for s in S]; c[k].update(["any ewe"]*any("ewe" in s or "sheep" in s for s in S))
print(w.split("/")[-1],z,cf,{k:{s:f"{v}/{n[k]}" for s,v in c[k].items()} for k in c})
