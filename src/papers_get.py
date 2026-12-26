import urllib.request, re, html, concurrent.futures as cf
P=dict(gebhard="PMC13786109",periscore="PMC13857645",gait="PMC11144912",stage="PMC13169182",dyst302="PMC9297778",dystpen="PMC8869090",timebudget="PMC12985204",tjotta="PMC13005034",hind3d="PMC8415828")
def g(kv):
    k,i=kv
    x=urllib.request.urlopen(urllib.request.Request(f"https://www.ebi.ac.uk/europepmc/webservices/rest/{i}/fullTextXML",headers={"User-Agent":"literature-script/0.1"}),timeout=60).read().decode("utf8")
    x=re.sub(r"<ref-list.*?</ref-list>","",x,flags=re.S); x=re.sub(r"</(td|th)>"," | ",x); x=re.sub(r"</(p|title|tr|caption|sec|label)>","\n",x); t=html.unescape(re.sub(r"<[^>]+>","",x)); t=re.sub(r"[ \t]+"," ",t); t=re.sub(r"\n\s*\n+","\n",t)
    open(f"docs/papers/{k}.txt","w",encoding="utf8").write(t); return k,len(t)
with cf.ThreadPoolExecutor(4) as ex:
    for r in ex.map(lambda kv: (lambda: g(kv))() , P.items()): print(r)
