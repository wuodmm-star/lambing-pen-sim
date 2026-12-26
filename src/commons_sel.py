import json,os,time,urllib.request
L=json.load(open('data/real/commons.json',encoding='utf8')); I=[172,173,174,175,176,177,178,179,180,181,182,183,184,185,186,205,227,75,76,78,79,80,85,86,87,88,92,93,94,98,73,77,81,82,83,84,90]
for i in I:
    f=f'data/real/commons/{i:03d}.jpg'
    if os.path.exists(f): continue
    u=(L[i].get('thumb') or L[i]['url']).split('?')[0]
    try: b=urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'Mozilla/5.0 (research script)'}),timeout=40).read(); open(f,'wb').write(b); print(i,len(b),flush=True); time.sleep(6)
    except Exception as e: print(i,str(e)[:60],flush=True); time.sleep(60)
print('done')
