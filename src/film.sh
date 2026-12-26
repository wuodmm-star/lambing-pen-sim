ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); export ROOT; cd "$ROOT"
# film.sh <A|B> <fps> : render, camera look, video
export PYTHONUTF8=1; f=$1
${BLENDER:-$ROOT/tools/blender-5.3.0-linux-x64/blender} -b --python src/render_pen.py -- demo/film$f.json 2>&1 | grep -E "^JOB|Error|line [0-9]"
.venv/bin/python src/post.py demo/film$f demo/film${f}_p
.venv/bin/python -c "
import sys,glob,imageio,cv2
f,r=sys.argv[1],int(sys.argv[2]); w=imageio.get_writer(f'demo/film{f}.mp4',fps=r,quality=8,macro_block_size=4); X=sorted(glob.glob(f'demo/film{f}_p/images/*.jpg'))
for x in X: w.append_data(cv2.imread(x)[:,:,::-1])
w.close(); print('film',f,len(X),'pictures')" $f $2
