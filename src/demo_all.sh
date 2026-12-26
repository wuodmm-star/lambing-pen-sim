ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); export ROOT; cd "$ROOT"
export PYTHONUTF8=1
${BLENDER:-$ROOT/tools/blender-5.3.0-linux-x64/blender} -b --python src/render_pen.py -- demo/net.json 2>&1 | grep -E "^JOB|Error|line [0-9]"
bash src/film.sh A 8
