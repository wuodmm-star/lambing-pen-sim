"""12 training pictures with their boxes and joints: show_train.py <folder> <out.jpg> [seed]"""
import cv2,glob,numpy as np,random,sys
random.seed(int(sys.argv[3]) if len(sys.argv)>3 else 4); D=sys.argv[1]; A=glob.glob(D+"/labels/*.txt"); L=[f for f in A if any(l.startswith("3 ") for l in open(f))]; T=[]
for f in random.sample(L,8)+random.sample(A,4):
    im=cv2.imread(f.replace("labels","images").replace(".txt",".jpg")); h,w=im.shape[:2]
    for l in open(f):
        v=[float(x) for x in l.split()]; c=[(255,80,0),(255,200,0),(255,255,255),(0,0,255),(255,0,255)][int(v[0])]; cv2.rectangle(im,(int((v[1]-v[3]/2)*w),int((v[2]-v[4]/2)*h)),(int((v[1]+v[3]/2)*w),int((v[2]+v[4]/2)*h)),c,3)
        for x,y,q in np.array(v[5:]).reshape(-1,3):
            if q: cv2.circle(im,(int(x*w),int(y*h)),5,(0,255,0),-1)
    s=340/h; im=cv2.resize(im,None,fx=s,fy=s)[:,:480]; T.append(cv2.copyMakeBorder(im,0,0,0,480-im.shape[1],0,cv2.BORDER_CONSTANT))
cv2.imwrite(sys.argv[2],np.vstack([np.hstack(T[i:i+4]) for i in (0,4,8)]))
