import sys, glob, os, math
from PIL import Image, ImageDraw
d, out, w, cols = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
fs = sorted(sum([glob.glob(os.path.join(d, e)) for e in ("*.png","*.jpg","*.jpeg","*.JPG")], []))
W = Image.new("RGB", (w*cols, w*math.ceil(len(fs)/cols)), "white"); dr = ImageDraw.Draw(W)
for i, f in enumerate(fs):
    im = Image.open(f).convert("RGB"); im.thumbnail((w, w)); x, y = i%cols*w, i//cols*w
    W.paste(im, (x, y)); dr.text((x+3, y+3), os.path.basename(f)[:28], fill="red")
W.save(out); print(len(fs), W.size)
