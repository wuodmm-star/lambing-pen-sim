import json,urllib.request
H={'User-Agent':'Mozilla/5.0 (research script)'}
for t in ('textures','hdris','models'):
    a=json.load(urllib.request.urlopen(urllib.request.Request(f'https://api.polyhaven.com/assets?t={t}',headers=H),timeout=60))
    keys=dict(textures=('straw','hay','mud','brick','corrug','concrete_wall','plank','dirt','ground','plaster','leaves','clay','adobe'),hdris=('barn','stable','farm','shed','garage','workshop','hall','winter','snow','overcast','field'),models=('barrel','bucket','wood','hay','lamp','bulb','crate','fence','trough','wheel'))[t]
    print(t,len(a),[k for k in a if any(x in k.lower() or x in ' '.join(a[k].get('tags',[])).lower() for x in keys)][:110])
