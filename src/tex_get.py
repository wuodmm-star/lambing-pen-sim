import json,urllib.request,os
from concurrent.futures import ThreadPoolExecutor as T
H={'User-Agent':'Mozilla/5.0 (research script)'}
def g(u): return urllib.request.urlopen(urllib.request.Request(u,headers=H),timeout=60).read()
TX=['brown_mud_dry','brown_mud_02','brown_mud_leaves_01','brown_mud_03','brick_wall_003','brick_wall_10','brick_wall_006','clay_plaster','concrete_floor','concrete_wall_004','concrete_block_wall_03','brown_planks_05','brown_planks_08','box_profile_metal_sheet','clay_block_wall']
HD=['dry_hay_field','farmland_overcast','horn-koppe_snow','hayloft','hausdorf_clear_sky','farm_sunset','abandoned_workshop']
def tx(n):
    f=json.loads(g('https://api.polyhaven.com/files/'+n)); r=[]
    for m,k in (('Diffuse','d'),('nor_gl','n'),('Rough','r')):
        if m in f and '1k' in f[m]:
            o=f'assets/tex/{n}_{k}.jpg'
            if not os.path.exists(o): open(o,'wb').write(g(f[m]['1k']['jpg']['url']))
            r.append(k)
    return n,r
def hd(n):
    o=f'assets/tex/{n}.hdr'
    if not os.path.exists(o): f=json.loads(g('https://api.polyhaven.com/files/'+n)); open(o,'wb').write(g(f['hdri']['1k']['hdr']['url']))
    return n
def safe(fn):
    def w(n):
        try: return fn(n)
        except Exception as e: return n,'FAIL',str(e)[:80]
    return w
with T(5) as p: print(list(p.map(safe(tx),TX))); print(list(p.map(safe(hd),HD)))
