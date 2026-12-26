ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); export ROOT; cd "$ROOT"
export PYTHONUTF8=1 OUT=runs/lib
{ for s in $(seq 10 33); do echo normal $s; done; for c in one_leg_back both_legs_back head_back breech posterior oversize cervix; do for s in 10 11 12 13 14; do echo $c $s; done; done; } |
xargs -P 7 -L 1 bash -c 'f=runs/lib/birth_$0_$1.json; [ -f $f ] || .venv/bin/python src/birth_sim.py $0 $1 "" 200 2>&1 | tail -1 | cut -c1-230'
