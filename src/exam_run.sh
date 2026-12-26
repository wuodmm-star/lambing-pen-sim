ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); export ROOT; cd "$ROOT"
# exam_run.sh <run> <picture size> : the trained model takes the exam on the 127 real pictures (Git Bash)
export PYTHONUTF8=1; R=$ROOT
bash $R/src/w.sh det.py $R/runs/det/$1.pt $R/runs/det/exam_$1_$2.json .05 $2 $R/data/real/exam 2>&1 | grep -E "pictures|Error"
.venv/bin/python src/exam.py runs/det/exam_$1_$2.json lamb .1,.25,.4,.55 | tee runs/det/exam_$1_$2.txt
