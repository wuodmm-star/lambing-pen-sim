"""Gansu pictures -> (1) exam: data/real/gansu/test_lambs.json, lambs checked by eye; (2) training set data/real/gansu_train (images, labels with 17 joints in our order), unsure sheep blurred
gansu_make.py <list of checked test crops>"""
import json,sys,os,cv2,numpy as np; from multiprocessing import Pool
D="data/real/gansu/"; O=json.load(open(D+"labels.json")); z=np.load(D+"crops.npz"); B=z["B"]; F=z["F"]
I=[int(x) for x in open(sys.argv[1]).read().split()]; P=lambda s:{int(r.split(":")[0])*12+int(k) for r in s.split() for k in r.split(":")[1].split(",")}
Y=P("0:1,2,5,6,7,8,9,10,11 1:0,1,2,4,5,6,7,8,9,10 3:9,11 4:2,4,5,6,7,11 5:1,2,3,4,6,7,9,11 6:3,5,7,8,9,10,11 7:1,2,5"); U=P("0:3,4 1:3 4:1 6:4,6 7:8 8:4,5")
T={f:dict(lamb=[],unsure=[]) for f in O if "/test/" in f}
for k in Y|U: i=I[k]; T[str(F[i])]["lamb" if k in Y else "unsure"].append([round(float(v)) for v in B[i,1:5]])
json.dump(T,open(D+"test_lambs.json","w")); print("exam: pictures",len(T),"with lamb",sum(bool(v["lamb"]) for v in T.values()),"lambs",sum(len(v["lamb"]) for v in T.values()),"clips",len({f.rsplit("_",1)[0] for f,v in T.items() if v["lamb"]}))
K={}
for s in("train","val"):
    d=json.load(open(D+s+".json")); N={i["id"]:D+s+"/"+i["file_name"] for i in d["images"]}; K.update({N[a["image_id"]]:a["keypoints"] for a in d["annotations"]})
OUR=[0,4,5,6,7,8,9,10,11,12,13,14,15,16]; HIS=[2,4,5,8,6,9,7,10,11,14,12,15,13,16]      # head base, neck, loin: he marks other places, left open
R="data/real/gansu_train/"; [os.makedirs(R+x,exist_ok=True) for x in("images","labels")]
def one(f):
    cv2.setNumThreads(1); im=cv2.imread(f); h0,w0=im.shape[:2]; k=min(1,800/max(h0,w0)); im=cv2.resize(im,None,fx=k,fy=k,interpolation=cv2.INTER_AREA); h,w=im.shape[:2]; L=[[*q[:2],*[v*k for v in q[2:6]]] for q in O[f]]; keep=np.zeros((h,w),bool); c=lambda q:(max(0,int(q[2])),max(0,int(q[3])),min(w,int(q[4])),min(h,int(q[5]))); n=[0]*4
    for q in L:
        if q[1]>=0: x0,y0,x1,y1=c(q); keep[y0:y1,x0:x1]=True
    bl=cv2.GaussianBlur(im,(0,0),max(12,w/45)); m=np.zeros((h,w),bool)
    for q in L:
        if q[1]<0: x0,y0,x1,y1=c(q); m[y0:y1,x0:x1]=True
    m&=~keep; im[m]=bl[m]; out=[]
    for q in L:
        if q[1]<0: continue
        x0,y0,x1,y1=c(q); kp=np.zeros((17,3))
        if q[0]: a=np.array(K[f],float).reshape(17,3); a[:,:2]*=k; kp[OUR]=a[HIS]; ok=(kp[:,2]>0)&(kp[:,0]>0)&(kp[:,0]<w)&(kp[:,1]>0)&(kp[:,1]<h); kp[~ok]=0; kp[:,0]/=w; kp[:,1]/=h
        out.append("%d %.5f %.5f %.5f %.5f"%(q[1],(x0+x1)/2/w,(y0+y1)/2/h,(x1-x0)/w,(y1-y0)/h)+"".join(" %.5f %.5f %d"%tuple(j) for j in kp)); n[q[1]]+=1
    b="gansu_"+os.path.basename(f)[:-4]; cv2.imwrite(R+f"images/{b}.jpg",im,[1,86]); open(R+f"labels/{b}.txt","w").write("\n".join(out)); return n
if __name__=="__main__":
    with Pool(2) as p: print("training pictures",len(K),"up/lying/flat/lamb",np.sum(p.map(one,sorted(K)),0))
