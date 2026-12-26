ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); export ROOT; cd "$ROOT"
cd $ROOT/yolo; export P=$ROOT; exec $ROOT/.venv-yolo/bin/python "$P/src/$1" "${@:2}"
