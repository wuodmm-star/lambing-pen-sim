ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); export ROOT; cd "$ROOT"
# render_all.sh <name> : resumable, one Blender at a time
export PYTHONUTF8=1
for j in runs/$1/jobs_*.json; do ${BLENDER:-$ROOT/tools/blender-5.3.0-linux-x64/blender} -b --python src/render_pen.py -- $j 2>&1 | grep -E "^JOB|Error|line [0-9]"; done
echo ALLDONE
