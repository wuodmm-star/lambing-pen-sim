# list real pictures / videos on Wikimedia Commons that may show birth, newborn lambs, sheep in barns
import json, urllib.request, urllib.parse, sys, concurrent.futures as cf
API = "https://commons.wikimedia.org/w/api.php?"
def q(**k):
    k.update(format="json", action="query")
    r = urllib.request.Request(API + urllib.parse.urlencode(k), headers={"User-Agent": "picture-research-script/0.1"})
    return json.load(urllib.request.urlopen(r, timeout=40))
Q = ["lambing sheep", "ewe giving birth", "sheep birth lamb", "newborn lamb", "newborn lamb ewe licking", "ewe lambing barn", "goat giving birth", "newborn goat kid", "kidding goat birth", "Lammen geboorte schaap", "Geburt Lamm Schaf", "agnelage brebis", "sheep in barn lying", "sheep barn straw", "cashmere goat", "goats in barn", "Neugeborenes Lamm", "agneau nouveau-né"]
def s(t):
    import time; time.sleep(2)
    d = q(generator="search", gsrsearch=t, gsrnamespace=6, gsrlimit=50, prop="imageinfo", iiprop="url|mime|size|extmetadata", iiextmetadatafilter="LicenseShortName|Artist", iiurlwidth=1280)
    return t, list(d.get("query", {}).get("pages", {}).values())
seen = {}
with cf.ThreadPoolExecutor(1) as ex:
    for t, ps in ex.map(s, Q):
        for p in ps:
            i = p["imageinfo"][0]
            seen.setdefault(p["title"], dict(title=p["title"], q=t, mime=i["mime"], w=i["width"], h=i["height"], url=i["url"], thumb=i.get("thumburl"), lic=i.get("extmetadata", {}).get("LicenseShortName", {}).get("value"), page=i["descriptionurl"], dur=i.get("duration")))
json.dump(list(seen.values()), open(sys.argv[1], "w", encoding="utf8"), indent=1, ensure_ascii=False)
print(len(seen))
for r in seen.values():
    if r["mime"].startswith("video") or r["title"].endswith((".webm", ".ogv")): print("VIDEO", r["title"][:90], r["lic"], r["dur"])
for r in seen.values():
    if not r["mime"].startswith("video"): print(r["title"][5:75], "|", r["lic"], "|", r["q"])
