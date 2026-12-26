"""16-bit linear render -> what a cheap barn camera would deliver, plus labels in YOLO format. post.py <in dir> <out dir> [draw]
The look of one camera (distortion, noise, sharpness, tone) is fixed per pen, taken from the file tag."""
import sys, glob, json, os, cv2, numpy as np, zlib
from concurrent.futures import ProcessPoolExecutor
NAMES=["ewe_up","ewe_lying","ewe_flat","lamb","birth_parts"]
def one(a):
    f,out,draw=a; b=os.path.basename(f)[:-5]; tag=b.rsplit("_",1)[0]; j=json.load(open(f)); im=cv2.imread(f[:-5]+".png",cv2.IMREAD_UNCHANGED)
    if im is None: return b,None
    im=im.astype(np.float32)/65535.; g=np.random.default_rng(zlib.crc32(tag.encode())); h,w=im.shape[:2]; ir=j["light"]=="ir"; gt=np.random.default_rng(zlib.crc32(b.encode()))
    key=g.uniform(.16,.27); k1=g.uniform(.0,.16)*(j["fov"]>70); noise=g.uniform(.004,.022)*(1.4 if ir else 1 if j["light"]=="lamp" else .5); sharp=g.uniform(0,1.1); blur=g.uniform(.0,.8); gam=g.uniform(.85,1.12); q=int(g.integers(38,88)); wb=g.normal(1,.045,3); sat=g.uniform(.65,1.15)
    if ir: v=im@np.array([.12,.28,.60],np.float32); im=np.repeat(v[...,None],3,2)
    else: im=im*wb.astype(np.float32)
    L=im.mean(2); ex=key/max(1e-5,float(np.exp(np.log(L+1e-4).mean()))); ex=min(ex,.85/max(1e-5,np.percentile(L,97))*1.6); im=im*ex; im=im*(1+im/6)/(1+im)*1.18      # auto exposure + soft shoulder
    im=np.clip(im,0,1)**(gam/2.2)
    if not ir: m=im.mean(2,keepdims=True); im=m+(im-m)*sat
    # barrel distortion: output pixel -> source pixel
    f0=w/2; X,Y=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32)); x=(X-w/2)/f0; y=(Y-h/2)/f0; r2=x*x+y*y; s=(1+k1*r2)/(1+k1*(1+(h/w)**2)); im=cv2.remap(im,(x*s*f0+w/2).astype(np.float32),(y*s*f0+h/2).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    def fwd(p):
        p=(np.asarray(p,float)-[w/2,h/2])/f0; o=p.copy()
        for _ in range(8): r=(o**2).sum(1); o=p/((1+k1*r)/(1+k1*(1+(h/w)**2)))[:,None]
        return o*f0+[w/2,h/2]
    # dust: haze, dirty lens (fixed for one camera), specks floating in the air (new in every picture, bright under the infrared lamp)
    dusty=float(g.beta(1.3,2.2)); hz=.30*dusty*g.uniform(.3,1); rr=((X-w/2)**2+(Y-h/2)**2)/(w/2)**2; veil=(hz*(np.exp(-rr*1.1) if ir else np.ones_like(rr)))[...,None].astype(np.float32); im=im*(1-veil)+veil*(.62 if ir else np.array([.50,.57,.62],np.float32))
    gl=np.zeros((h//4,w//4),np.float32)
    for _ in range(int(g.poisson(14*dusty))): cv2.ellipse(gl,(int(g.integers(0,w//4)),int(g.integers(0,h//4))),(int(g.integers(2,20)),int(g.integers(2,14))),float(g.uniform(0,180)),0,360,float(g.uniform(-.22,.16)),-1)
    gl=cv2.resize(cv2.GaussianBlur(gl,(0,0),float(g.uniform(2,6))),(w,h))[...,None]; im=np.clip(im*(1+gl),0,None)
    sp=np.zeros((h,w),np.float32)
    for _ in range(int(gt.poisson(dusty*(45 if ir else 9)))):
        rd=float(np.clip(gt.lognormal(.9,.7),.8,16)); a=float(gt.uniform(.15,.9)*min(1,5/rd)*(1 if ir else .35)); c0=(int(gt.integers(0,w)),int(gt.integers(0,h))); an=gt.uniform(0,6.28); ln=gt.exponential(6); cv2.line(sp,c0,(int(c0[0]+ln*np.cos(an)),int(c0[1]+ln*np.sin(an))),a,max(1,int(rd*2)))
    sp=cv2.GaussianBlur(sp,(0,0),1.4)[...,None]; im=im*(1-sp)+sp*.95
    if blur>.15: im=cv2.GaussianBlur(im,(0,0),blur)
    n=gt.normal(0,1,im.shape[:2]+((1,) if ir else (3,))).astype(np.float32); n=cv2.GaussianBlur(n,(0,0),.6).reshape(h,w,-1); im=im+n*noise*1.8*(1.3-im)
    if sharp>.1: im=im+sharp*(im-cv2.GaussianBlur(im,(0,0),1.3))
    im=(np.clip(im,0,1)*255).astype(np.uint8).copy(); t=j["t"]; s0=int(g.integers(0,24)); ts=f"2026-12-{int(g.integers(1,29)):02d} {(s0+t//3600)%24:02d}:{t//60%60:02d}:{t%60:02d}"
    if g.random()<.8: 
        for c,dx in((0,1),(255,0)): cv2.putText(im,ts,(14+dx,30+dx),cv2.FONT_HERSHEY_SIMPLEX,.75,(c,c,c),2,cv2.LINE_AA)
    im=cv2.imdecode(cv2.imencode(".jpg",im,[1,q])[1],1); L=[]; K=[]
    for l in j["labels"]:
        x0,y0,x1,y1=l["box"]; e=np.linspace(0,1,9); P=np.r_[np.c_[x0+(x1-x0)*e,0*e+y0],np.c_[x0+(x1-x0)*e,0*e+y1],np.c_[0*e+x0,y0+(y1-y0)*e],np.c_[0*e+x1,y0+(y1-y0)*e]]; P=fwd(P); a0=np.clip(P.min(0),0,[w,h]); a1=np.clip(P.max(0),0,[w,h]); bw,bh=a1-a0; need={3:(.02,150),4:(0,72)}.get(l["cls"],(.04,300))      # (visible area as a share of about one square metre at her distance, in pixels): what a person could still recognise
        hide=(l["share"]<need[0] or l["area"]<need[1]) and not(l["cls"]==4 and l["vis"]>.3) if "share" in l else l["vis"]<{3:.20,4:.15}.get(l["cls"],.10)
        if hide or bw<6 or bh<6: continue
        L.append((l["cls"],*((a0+a1)/2/[w,h]),bw/w,bh/h)); kp=np.array(l.get("kp") or [[0,0,0]]*17,float); q=fwd(kp[:,:2]); q[kp[:,2]==0]=0; kv=kp[:,2]*((q>=0)&(q<[w,h])).all(1); q[kv==0]=0; K.append(np.c_[q/[w,h],kv].ravel())
        if draw=="bones" and l.get("kp"):
            c_=(60,255,255) if l["cls"]==3 else (255,255,255)
            for a_,b_ in((0,1),(1,2),(2,3),(3,4),(2,5),(5,7),(7,9),(2,6),(6,8),(8,10),(3,11),(11,13),(13,15),(3,12),(12,14),(14,16)):
                if kv[a_]>0 and kv[b_]>0: cv2.line(im,tuple(q[a_].astype(int).tolist()),tuple(q[b_].astype(int).tolist()),c_ if min(kv[a_],kv[b_])==2 else tuple(int(v*.45) for v in c_),2,cv2.LINE_AA)
            for p_,v_ in zip(q,kv):
                if v_>0: cv2.circle(im,tuple(p_.astype(int).tolist()),3,(40,40,255) if v_==2 else (90,90,120),-1,cv2.LINE_AA)
            continue
        if draw: c=[(200,200,60),(60,200,60),(40,140,255),(255,60,255),(40,40,255)][l["cls"]]; cv2.rectangle(im,tuple(a0.astype(int).tolist()),tuple(a1.astype(int).tolist()),c,2); cv2.putText(im,NAMES[l["cls"]],(int(a0[0]),int(a0[1])-4),0,.5,c,1,cv2.LINE_AA)
    os.makedirs(out+"/images",exist_ok=True); os.makedirs(out+"/labels",exist_ok=True); cv2.imwrite(f"{out}/images/{b}.jpg",im,[1,92]); open(f"{out}/labels/{b}.txt","w").write("\n".join("%d %.5f %.5f %.5f %.5f"%l for l in L)); os.makedirs(out+"/labels_bones",exist_ok=True); open(f"{out}/labels_bones/{b}.txt","w").write("\n".join("%d %.5f %.5f %.5f %.5f"%l+"".join(" %.5f"%v for v in k) for l,k in zip(L,K))); return b,len(L)
if __name__=="__main__":
    i,o=sys.argv[1:3]; d=sys.argv[3] if len(sys.argv)>3 else False; fs=[f for f in sorted(glob.glob(i+"/*.json")) if d or not os.path.exists(f"{o}/labels/{os.path.basename(f)[:-5]}.txt")]
    with ProcessPoolExecutor(6) as p: r=list(p.map(one,[(f,o,d) for f in fs],chunksize=4))
    print("images",len(r),"bad",[x for x,y in r if y is None][:5])
