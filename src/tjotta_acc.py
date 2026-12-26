"""collar accelerometer of 61 real lambing ewes (20 readings/s, figshare 28815974) -> one line every 2 s: seconds since 2024-04-01, mean x y z (milli-g), strength of movement
tjotta_acc.py <zip> <out folder> [processes]"""
import sys,zipfile,os,numpy as np; from numba import njit; from multiprocessing import Pool
@njit(cache=True)
def parse(b,n,out,cur,acc,k):
    """b: whole lines 'YYYY-MM-DD hh:mm:ss.mmm<sep>x<sep>y<sep>z<sep>temp'; acc: n, sums x y z, sums of squares; returns lines written, bytes used"""
    i=0; MD=(0,31,59,90,120,151,181,212,243,273,304,334)
    while True:
        e=i
        while e<n and b[e]!=10: e+=1
        if e>=n: break
        if e-i>25 and 48<=b[i]<=57 and b[i+4]==45:
            d=lambda p: (b[p]-48)*10+b[p+1]-48
            leap=1 if d(i+5)>2 else 0; t=((MD[d(i+5)-1]+leap+d(i+8)-1-91)*86400+d(i+11)*3600+d(i+14)*60+d(i+17))
            p=i+19
            while p<e and (b[p]==46 or 48<=b[p]<=57): p+=1
            v=[0.,0.,0.]; ok=True
            for q in range(3):
                p+=1; s=1.; x=0.; f=0.; dg=0
                while p<e and b[p]==32: p+=1
                if p<e and b[p]==45: s=-1.; p+=1
                while p<e and (48<=b[p]<=57 or b[p]==46):
                    if b[p]==46: f=1.
                    elif f>0: f*=.1; x+=f*(b[p]-48); dg+=1
                    else: x=x*10+b[p]-48; dg+=1
                    p+=1
                v[q]=s*x; ok&=dg>0
            if ok:
                c=t//2
                if c!=cur[0]:
                    if acc[0]>=5 and k<len(out):
                        m=acc[1:4]/acc[0]; out[k,0]=cur[0]*2; out[k,1]=m[0]; out[k,2]=m[1]; out[k,3]=m[2]; out[k,4]=np.sqrt(max(0.,(acc[4:7]/acc[0]-m*m).sum())); k+=1
                    cur[0]=c; acc[:]=0
                acc[0]+=1
                for q in range(3): acc[1+q]+=v[q]; acc[4+q]+=v[q]*v[q]
        i=e+1
    return k,i
def one(a):
    Z,name,out=a; z=zipfile.ZipFile(Z); o=os.path.join(out,os.path.basename(name)[:-4]+".npy"); N=z.getinfo(name).file_size
    R=np.zeros((N//40//20+1000,5),np.float32 if 0 else np.float64); cur=np.array([-1],np.int64); acc=np.zeros(7); k=0; rest=b""; first=None
    with z.open(name) as f:
        while c:=f.read(16<<20):
            if first is None: first=c[:120]
            b=np.frombuffer(rest+c,np.uint8); k,u=parse(b,len(b),R,cur,acc,k); rest=bytes(b[u:])
    np.save(o,R[:k].astype(np.int32)); return os.path.basename(name),k,round(k*2/3600,1),str(first[:90])
if __name__=="__main__":
    Z,out=sys.argv[1:3]; os.makedirs(out,exist_ok=True); L=sorted((i.file_size,i.filename) for i in zipfile.ZipFile(Z).infolist() if "/dataset/Animal" in i.filename and i.filename.endswith(".csv") and not i.filename.startswith("__"))[::-1]
    if len(sys.argv)>4: L=L[-int(sys.argv[4]):]
    with Pool(int(sys.argv[3]) if len(sys.argv)>3 else 4) as p:
        for r in p.imap_unordered(one,[(Z,n,out) for _,n in L]): print(*r,flush=True)
