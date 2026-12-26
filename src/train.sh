ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); export ROOT; cd "$ROOT"
# train.sh <run name> <epochs> <start weights> [bones|boxes] [batch] [picture size] : copy the pictures into WSL and train (resumable: a stopped run goes on from last.pt)
# SETS="tr ts" picks the training sets, VAL=va the check set, WORK=6 the loader processes
# bones: learn boxes AND 17 joints per animal (labels_bones), otherwise boxes only
set -e; R=$ROOT; W=$ROOT/yolo; n=$1; mkdir -p $W; cd $W; [ "$4" = bones ] && { D=$W/data_b; S=labels_bones; } || { D=$W/data; S=labels; }
SETS=${SETS:-tr}; VAL=${VAL:-va}; for d in $SETS $VAL; do mkdir -p $D/$d/labels $D/$d/images; rsync -a --delete $R/runs/$d/ds/images/ $D/$d/images/; rsync -a --delete $R/runs/$d/ds/$S/ $D/$d/labels/; done
TI=$(for d in $SETS; do printf '%s/images, ' $d; done)
printf 'path: %s\ntrain: [%s]\nval: %s/images\nnames: {0: ewe_up, 1: ewe_lying, 2: ewe_flat, 3: lamb, 4: birth_parts}\n' $D "${TI%, }" $VAL > $D/d.yaml
[ "$4" = bones ] && printf 'kpt_shape: [17, 3]\nflip_idx: [0, 1, 2, 3, 4, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]\n' >> $D/d.yaml
rm -f $D/*/labels.cache; $ROOT/.venv-yolo/bin/python - "$n" "$2" "$3" "$D/d.yaml" "${5:-8}" "${6:-960}" <<'PY'
import sys,os
from ultralytics import YOLO,RTDETR
n,e,w,y=sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4]; bs,sz=int(sys.argv[5]),int(sys.argv[6]); detr="rtdetr" in w; M=RTDETR if detr else YOLO; more=dict(optimizer="AdamW",lr0=1e-4,warmup_epochs=1,deterministic=False,amp=False) if detr else {}      # transformer detector: small steps, full precision (half precision can give NaN)
last=f"{os.environ['ROOT']}/yolo/tr_runs/{n}/weights/last.pt"
if __name__=="__main__":
    if os.path.exists(last): M(last).train(resume=True)
    else: M(w).train(data=y,epochs=e,imgsz=sz,batch=bs,device=0,workers=int(os.environ.get('WORK','6')),project=os.environ["ROOT"]+"/yolo/tr_runs",name=n,exist_ok=True,cos_lr=True,close_mosaic=max(3,e//6),hsv_h=.03,hsv_s=.8,hsv_v=.5,degrees=8,scale=.6,translate=.15,perspective=.0 if "pose" in w else .0003,fliplr=.5,flipud=.0,mixup=.05,erasing=0.,patience=0,plots=False,verbose=False,seed=1,**more)
PY
cp tr_runs/$n/weights/best.pt $R/runs/det/$n.pt; echo TRAINED
