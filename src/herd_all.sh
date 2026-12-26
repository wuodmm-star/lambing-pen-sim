#!/bin/bash
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); export ROOT; cd "$ROOT"
# state test of all pens of a folder with the kept nights: src/herd_all.sh <folder> [options of herd_test]   (about a minute)
cd $ROOT; export PYTHONUTF8=1 OMP_NUM_THREADS=1; d=$1; shift; o="$*"; n=$(echo "$o" | grep -o 'net=[a-z]*' | cut -d= -f2); t=$(echo "$o" | grep -o 'tag=[^ ]*' | cut -d= -f2)
P=$(ls $d/*_${n:-mix}$t.night.npz | sed "s/_${n:-mix}$t.night.npz//"); for p in $P; do echo $p; done | xargs -P 4 -I{} sh -c ".venv/bin/python src/herd_test.py {}.npz show=1 $o > {}.herd.txt 2>&1"
.venv/bin/python src/herd_sum.py $(for p in $P; do echo $p.herd.txt; done)
