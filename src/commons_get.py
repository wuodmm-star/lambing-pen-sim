import json,os,re,time,urllib.request
L=json.load(open('data/real/commons.json',encoding='utf8')); out='data/real/commons'; idx=[]
for i,x in enumerate(L):
    if not x['mime'].startswith('image/j') and not x['mime'].startswith('image/p'): continue
    f=f'{out}/{i:03d}.jpg'; idx.append(dict(i=i,title=x['title'],lic=x.get('lic'),q=x['q']))
    if os.path.exists(f): continue
    for k in range(4):
        try:
            u=(x.get('thumb') or x['url']).split('?')[0]
            b=urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'Mozilla/5.0 (research script)'}),timeout=30).read(); open(f,'wb').write(b); break
        except Exception as e: print(i,e,flush=True); time.sleep(15*(k+1))
    time.sleep(2)
json.dump(idx,open('data/real/commons_index.json','w',encoding='utf8'),ensure_ascii=False,indent=0); print('done',len(os.listdir(out)))
