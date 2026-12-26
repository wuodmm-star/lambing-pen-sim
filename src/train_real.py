"""train on this machine's small card (GTX 1650: full precision only): train_real.py <name> <start weights> <epochs> <batch> <size> [d.yaml]; goes on from last.pt after a stop"""
import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))+"/"
import sys,os; from ultralytics import YOLO
if __name__=="__main__":
    n,w,e,b,z=sys.argv[1],sys.argv[2],*map(int,sys.argv[3:6]); y=sys.argv[6] if len(sys.argv)>6 else ROOT+"data/real/gansu_train/d.yaml"; R=ROOT+"yolo/tr_runs"; last=f"{R}/{n}/weights/last.pt"
    if os.path.exists(last): YOLO(last).train(resume=True)
    else: YOLO(w).train(data=y,epochs=e,imgsz=z,batch=b,device=0,workers=2,amp=False,project=R,name=n,exist_ok=True,cos_lr=True,close_mosaic=max(3,e//6),hsv_h=.03,hsv_s=.8,hsv_v=.5,degrees=8,scale=.6,translate=.15,fliplr=.5,mixup=.05,erasing=0.,patience=0,plots=False,verbose=False,seed=1)
