"""look at the Gansu pictures with their 17 joints: gansu_show.py <out.jpg> [split]"""
import json,cv2,numpy as np,random,sys
s0=sys.argv[2] if len(sys.argv)>2 else "test"; d=json.load(open(f"data/real/gansu/{s0}.json")); I={i["id"]:i for i in d["images"]}; C={c["id"]:c["name"] for c in d["categories"]}; random.seed(1); by={}; T=[]
for a in d["annotations"]: by.setdefault(C[a["category_id"]],[]).append(a)
for k,v in by.items():
    for a in random.sample(v,2 if k!="lying" else 6):
        im=cv2.imread(f"data/real/gansu/{s0}/"+I[a["image_id"]]["file_name"]); P=np.array(a["keypoints"],float).reshape(17,3); s=360/im.shape[0]; im=cv2.resize(im,None,fx=s,fy=s)
        for j,(x,y,q) in enumerate(P):
            if q: cv2.circle(im,(int(x*s),int(y*s)),4,(0,255,0) if q==2 else (0,140,255),-1); cv2.putText(im,str(j),(int(x*s)+4,int(y*s)-3),0,.45,(255,255,0),1)
        cv2.putText(im,k,(5,18),0,.6,(0,0,255),2); im=im[:,:480]; T.append(cv2.copyMakeBorder(im,0,0,0,480-im.shape[1],0,cv2.BORDER_CONSTANT))
cv2.imwrite(sys.argv[1],np.vstack([np.hstack(T[i:i+4]) for i in range(0,len(T),4)]))
