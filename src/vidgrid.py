import sys, imageio.v3 as iio, numpy as np
from PIL import Image, ImageDraw
v,out,n,cols=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); F=iio.imread(v); ix=np.linspace(0,len(F)-1,n).astype(int); h=300; w=int(F.shape[2]*h/F.shape[1])
W=Image.new("RGB",(w*cols,h*((n+cols-1)//cols)))
for k,i in enumerate(ix):
    im=Image.fromarray(F[i]).resize((w,h)); ImageDraw.Draw(im).text((5,5),f"{i}",fill="yellow"); W.paste(im,(k%cols*w,k//cols*h))
W.save(out)
