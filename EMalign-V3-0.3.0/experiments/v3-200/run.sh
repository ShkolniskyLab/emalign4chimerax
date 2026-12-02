#!/usr/bin/env bash
set -eu
dir=$(cd "$(dirname "$0")" && pwd)
python_bin=${PYTHON:-python3}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0
case "${1:-}" in
    align|prepare)
        command=$1
        shift
        exec "$python_bin" "$dir/$command.py" "$@"
        ;;
    worker|preflight|study)
        : "${CPU_IDS:?Set CPU_IDS to ten available logical CPU IDs on separate physical cores}"
        exec taskset -c "$CPU_IDS" "$python_bin" "$dir/bench.py" "$@"
        ;;
    *)
        echo "Usage: bash run.sh {align|prepare|worker|preflight|study} [arguments]" >&2
        exit 2
        ;;
esac
