#!/bin/bash
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); export ROOT; cd "$ROOT"
# all stretches with one way of following: src/follow_all.sh <new|old> <fps> [net=mix] [more options for follow_test]  (6 at a time, about 1-2 minutes)
cd $ROOT; export OMP_NUM_THREADS=1 PYTHONUTF8=1; w=$1; r=$2; n=${3:-mix}; shift 3
ls runs/logic/*_${n}_*_8.views.npz | grep -v s504_mix_60 | xargs -P 6 -I{} timeout 280 .venv/bin/python src/follow_test.py {} $w $r "$@" | .venv/bin/python -c "
import sys,json
R=sorted([json.loads(l) for l in sys.stdin if l.startswith('{')],key=lambda x:x['file'])
for x in R: print('  ',x['file'],'ewes',x['ewes'],'right',x['right'],'changes',x['changes'],'not seen',x['not_seen'],'ms',x['ms'])
print('$w $r/s $n $*','stretches',len(R),'changes',sum(x['changes'] for x in R),'per ewe hour %.3f'%(sum(x['changes'] for x in R)/sum(x['ewes']*x['minutes']/60 for x in R)))"
