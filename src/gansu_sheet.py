"""numbered sheet of crops: gansu_sheet.py <out.jpg> <file with crop numbers> [cols] [size]"""
import sys,cv2,numpy as np
z=np.load("data/real/gansu/crops.npz"); F,B=z["F"],z["B"]; I=[int(x) for x in open(sys.argv[2]).read().split()]; c=int(sys.argv[3]) if len(sys.argv)>3 else 16; s=int(sys.argv[4]) if len(sys.argv)>4 else 120; T=[]; last=(None,None)
for i in I:
    im=cv2.imread(str(F[i])); p,x0,y0,x1,y1,_=B[i]; e=.35*max(x1-x0,y1-y0); r=max(x1-x0,y1-y0)/2+e; cx,cy=(x0+x1)/2,(y0+y1)/2; q=cv2.copyMakeBorder(im,400,400,400,400,cv2.BORDER_CONSTANT)[int(max(0,cy-r+400)):int(cy+r+400),int(max(0,cx-r+400)):int(cx+r+400)]
    k=s/q.shape[0]; q=cv2.resize(q,(s,s)); a=int((cx-r)),int((cy-r)); cv2.rectangle(q,(int((x0-a[0])*k),int((y0-a[1])*k)),(int((x1-a[0])*k),int((y1-a[1])*k)),(0,0,255),1); cv2.putText(q,str(i),(2,13),0,.42,(0,0,0),3); cv2.putText(q,str(i),(2,13),0,.42,(0,255,255),1); T.append(q)
while len(T)%c: T.append(T[0]*0)
cv2.imwrite(sys.argv[1],np.vstack([np.hstack(T[i:i+c]) for i in range(0,len(T),c)]),[1,88])
