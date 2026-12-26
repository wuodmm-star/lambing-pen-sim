"""real birth videos on Wikimedia Commons (free licences): titles, length, licence -> data/real/video/list.json. Slow on purpose (one question every 6 s)."""
import json,urllib.request,urllib.parse,time
UA={'User-Agent':'Mozilla/5.0 (research script)'}; S={}
for q in('ewe lambing','sheep giving birth','lamb birth','goat kidding birth','cow calving birth'):
    u='https://commons.wikimedia.org/w/api.php?'+urllib.parse.urlencode(dict(action='query',generator='search',gsrsearch=q+' filetype:video',gsrnamespace=6,gsrlimit=20,prop='videoinfo',viprop='url|size|extmetadata',format='json'))
    for k in range(3):
        try: r=json.load(urllib.request.urlopen(urllib.request.Request(u,headers=UA),timeout=30)); break
        except Exception as e: print(q,e); time.sleep(20); r={}
    for p in r.get('query',{}).get('pages',{}).values(): v=p['videoinfo'][0]; S[p['title']]=dict(s=round(v.get('duration') or 0),w=v['width'],h=v['height'],lic=v['extmetadata'].get('LicenseShortName',{}).get('value'),url=v['url'])
    time.sleep(6)
json.dump(S,open('data/real/video/list.json','w'),indent=0,ensure_ascii=False); [print(t,v['s'],'s',v['w'],v['h'],v['lic']) for t,v in S.items()]
