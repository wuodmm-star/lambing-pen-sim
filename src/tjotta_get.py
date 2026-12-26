"""Tjotta lambing data (figshare 28815974): only the list of files and the video of one birth out of the 7 GB archive (read piecewise)"""
import io,sys,time,zipfile,urllib.request
class Far(io.RawIOBase):
    def __init__(s,u): s.src=u; s.fresh()
    def fresh(s): u=s.src; r=urllib.request.urlopen(urllib.request.Request(u,headers={"User-Agent":"Mozilla/5.0 (research script)","Range":"bytes=0-0"}),timeout=60); s.u=r.geturl(); s.n=int(r.headers["Content-Range"].split("/")[1]); s.p=getattr(s,'p',0)
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.p
    def seek(s,o,w=0): s.p=o if w==0 else s.p+o if w==1 else s.n+o; return s.p
    def readinto(s,b):
        if s.p>=s.n: return 0
        for k in range(6):          # the link to the store is only valid for some seconds
            try: d=urllib.request.urlopen(urllib.request.Request(s.u,headers={"User-Agent":"Mozilla/5.0 (research script)","Range":f"bytes={s.p}-{min(s.n,s.p+len(b))-1}"}),timeout=120).read(); break
            except Exception as e:
                if k==5: raise
                time.sleep(2*k); s.fresh()
        b[:len(d)]=d; s.p+=len(d); return len(d)
z=zipfile.ZipFile(io.BufferedReader(Far("https://ndownloader.figshare.com/files/60115202"),32<<20)); L=z.infolist(); print(len(L),"files"); [print(i.filename,round(i.file_size/1e6,1),"MB") for i in L if i.file_size>3e7 or not i.filename.lower().endswith(".csv")][:0]
V=[i for i in L if i.filename.lower().endswith((".mp4",".avi",".mov",".mkv",".webm",".m4v",".mts"))]; [print(i.filename,round(i.file_size/1e6,1),"MB") for i in L[:12]+V]
if len(sys.argv)>1:
    for i in V:
        with z.open(i) as a,open("data/real/video/tjotta_"+i.filename.split("/")[-1].replace(" ","_"),"wb") as b:
            while c:=a.read(4<<20): b.write(c)
