"""score a detector on the real pictures. exam.py <det json> <lamb classes> [conf list]"""
import json,sys,os
G=json.load(open('data/real/exam_gt.json')); D=json.load(open(sys.argv[1])); N=D['names']; lc=set(sys.argv[2].split(',')); R={os.path.basename(k):v for k,v in D['R'].items()}
def iou(a,c): i=max(0,min(a[2],c[2])-max(a[0],c[0]))*max(0,min(a[3],c[3])-max(a[1],c[1])); return i/((a[2]-a[0])*(a[3]-a[1])+(c[2]-c[0])*(c[3]-c[1])-i+1e-9)
def ios(a,c): i=max(0,min(a[2],c[2])-max(a[0],c[0]))*max(0,min(a[3],c[3])-max(a[1],c[1])); return i/max(1e-9,min((a[2]-a[0])*(a[3]-a[1]),(c[2]-c[0])*(c[3]-c[1])))
for cf in [float(x) for x in (sys.argv[3].split(',') if len(sys.argv)>3 else ['.1','.25','.4','.55'])]:
    o=[]
    for g in ('video','photo','newborn','barn_top'):
        L=hit=0; ne=0; fp_img=0; adult=0; ad_hit=0
        for n,t in G.items():
            if t['group']!=g: continue
            dl=[d[2:] for d in R[n]['det'] if N[str(d[0])] in lc and d[1]>=cf]; al=[d[2:] for d in R[n]['det'] if d[1]>=cf]
            L+=len(t['L']); hit+=sum(any(iou(b,x)>.4 for x in dl) for b in t['L']); adult+=len(t['E']); ad_hit+=sum(any(iou(b,x)>.4 for x in al) for b in t['E'])
            if not t['L']: ne+=1; fp_img+=any(max([ios(x,b) for b in t['E']]+[0])>.0 or True for x in dl)
        o.append(f"{g}: lambs {hit}/{L}, adults found {ad_hit}/{adult}, pictures without lamb wrongly 'lamb' {fp_img}/{ne}")
    print(f"conf {cf}: "+" | ".join(o))
