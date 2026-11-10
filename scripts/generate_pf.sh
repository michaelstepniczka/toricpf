#!/usr/bin/env bash
# generate_pf -- Picard-Fuchs ideals of every favorable GLSM class with h11 = n .. m.
#
#   ./generate_pf n [m] [c] [--option ...]   (options go to generate_pf.py)
#                                 n  smallest h11
#                                 m  largest h11            (default: n)
#                                 c  parallel processes     (default: CORES below)
#
#   ./generate_pf 1 5 8           h11 = 1..5 on 8 processes
#   ./generate_pf 4               h11 = 4 on CORES processes
#   ./generate_pf 4 4 8 --retry short --box-max 10      the short classes, wider boxes
#   ./generate_pf 5 5 8 --ladder cost --box-max 3       the cost-ordered ladder, small boxes
#
# Run it from scripts/ (it changes into its own folder, so calling it from elsewhere, or
# through a symlink on your PATH, works too).  For each h11 three steps, each safe to stop
# (Ctrl-C, kill, a closed terminal) and rerun -- finished work is never redone:
#
#   glsm_classes.py   DATA_DIR/polys{h}(.txt) -> OUT_DIR/h11_{h}/glsm_classes.json
#                     the favorable polytopes grouped by GLSM (cached while the file is unchanged)
#   generate_pf.py    one solve() per class on c processes -> OUT_DIR/h11_{h}/records.jsonl
#                     (append-only ledger written by one process; classes already there are skipped)
#   pf_outputs.py     the ledger as pandas tables (Parquet, or CSV without pyarrow) and a text view
#
# and after the last h11, scan_report.py n m -> OUT_DIR/scan_report.md: the diagnostics of
# the run (status counts, closing rungs, c_3 against c_3(kappa), the classes to act on).
#
# Everything printed also goes to OUT_DIR/logs/, so a long run can be left on its own:
#   nohup ./generate_pf 1 6 8 > /dev/null 2>&1 &        (or inside tmux / screen)
# Everything after the numbers that starts with -- goes to generate_pf.py (python
# generate_pf.py --help lists its options: --retry, --only, --box-max, --ladder, ...).
# TIMEOUT, GENERATE_ARGS, HIDE_4TI2 and KEEP_AWAKE below can also be set for a single run:
#   HIDE_4TI2=1 ./generate_pf 1          TIMEOUT=7200 GENERATE_ARGS="--retry" ./generate_pf 4 4 8
#   GENERATE_ARGS="--retry unproven --box-max 6" ./generate_pf 1 5   (the 'not proven' classes
#                                                      again, with a wider ansatz)
# Written for macOS's bash 3.2; works on Linux.

# ---------------------------------------------------------------- settings
CORES=4                  # parallel processes when no 3rd argument is given
TIMEOUT="${TIMEOUT:-3600}"   # seconds per GLSM class; a class that runs longer is recorded "timeout"
CONDA_ENV="toricpf"      # conda environment to activate; "" = use PYTHON as it is
PYTHON="python"          # the interpreter (looked up after activating CONDA_ENV)
DATA_DIR="../data"       # where polys{n} or polys{n}.txt live (relative to scripts/, or absolute)
OUT_DIR="${OUT_DIR:-../outputs}"   # results, one folder per h11 (OUT_DIR=... for one run)
GENERATE_ARGS="${GENERATE_ARGS:-}"   # more options for generate_pf.py, e.g. "--retry" or
                                     # "--retry unproven --box-max 6"
HIDE_4TI2="${HIDE_4TI2:-auto}"  # auto: test 4ti2's markov and graver once (the five-ray lattice)
                                #   and hide one from the run only if its test fails -- a broken
                                #   install aborts; 1: always hide them; 0: leave PATH alone.
                                #   Without 4ti2 the code uses its own Graver fallback (larger).
KEEP_AWAKE="${KEEP_AWAKE:-1}"  # 1: on macOS, keep the machine awake while it runs (caffeinate -i)
# ----------------------------------------------------------------

set -uo pipefail

usage() {
    sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
    exit "${1:-1}"
}

is_int() { case "$1" in ''|*[!0-9]*) return 1 ;; *) return 0 ;; esac; }

# the numbers first; from the first --option on, everything is passed to generate_pf.py
NPOS=0
while [ $# -gt 0 ]; do
    case "$1" in
        -h|--help) usage 0 ;;
        --*) break ;;
    esac
    NPOS=$((NPOS + 1))
    case "$NPOS" in
        1) N="$1" ;;
        2) M="$1" ;;
        3) C="$1" ;;
        *) echo "too many numbers: $1"; usage ;;
    esac
    shift
done
[ "$NPOS" -ge 1 ] || usage
M="${M:-$N}"; C="${C:-$CORES}"
is_int "$N" && is_int "$M" && is_int "$C" || { echo "n, m and c must be non-negative integers"; usage; }
[ "$N" -ge 1 ] && [ "$M" -ge "$N" ] && [ "$C" -ge 1 ] || { echo "need 1 <= n <= m and c >= 1"; usage; }

# the folder of this script, following symlinks (macOS has no readlink -f before 12.3)
SOURCE="$0"
while [ -L "$SOURCE" ]; do
    DIR="$(cd -P "$(dirname "$SOURCE")" && pwd)"
    SOURCE="$(readlink "$SOURCE")"
    case "$SOURCE" in /*) ;; *) SOURCE="$DIR/$SOURCE" ;; esac
done
cd -P "$(dirname "$SOURCE")" || exit 1

mkdir -p "$OUT_DIR/logs" || exit 1
LOG="$OUT_DIR/logs/generate_pf_$(date +%Y%m%d-%H%M%S)_h11_${N}-${M}.log"
# tee ignores the signals, so the log keeps the last lines of an interrupted run
exec > >(trap '' INT TERM HUP; exec tee -a "$LOG") 2>&1

# ---------------------------------------------------------------- environment
if [ -n "$CONDA_ENV" ] && [ "${CONDA_DEFAULT_ENV:-}" != "$CONDA_ENV" ]; then
    CONDA_BIN="$(command -v conda 2>/dev/null || true)"
    if [ -z "$CONDA_BIN" ] && [ -n "${CONDA_EXE:-}" ] && [ -x "$CONDA_EXE" ]; then
        CONDA_BIN="$CONDA_EXE"
    fi
    if [ -z "$CONDA_BIN" ]; then
        for c in "$HOME/miniforge3/bin/conda" "$HOME/mambaforge/bin/conda" \
                 "$HOME/miniconda3/bin/conda" "$HOME/anaconda3/bin/conda" \
                 /opt/homebrew/Caskroom/miniforge/base/bin/conda \
                 /opt/miniconda3/bin/conda /opt/anaconda3/bin/conda; do
            [ -x "$c" ] && { CONDA_BIN="$c"; break; }
        done
    fi
    if [ -z "$CONDA_BIN" ]; then
        echo "conda not found: install it, or set CONDA_ENV=\"\" to use $PYTHON from PATH"
        exit 1
    fi
    set +u                                   # conda's activation scripts use unset variables
    eval "$("$CONDA_BIN" shell.bash hook)"
    conda activate "$CONDA_ENV" || { echo "cannot activate conda environment '$CONDA_ENV'"; exit 1; }
    set -u
fi

PY="$(command -v "$PYTHON" || true)"         # resolved before PATH is touched below
[ -n "$PY" ] || { echo "no '$PYTHON' on PATH"; exit 1; }

# ---------------------------------------------------------------- 4ti2
# solve() calls 4ti2's markov or graver when a class needs more than the Mori monomials.
# A program to hide is taken off PATH like this: a folder outside the conda env that holds it
# (e.g. /opt/homebrew/bin) is replaced by a temporary copy made of links to everything in it
# except the 4ti2 programs, so the rest of the folder stays available.
FIVE_RAY='4 9
0 0 0 1 0 0 1 -1 -1
0 0 1 0 0 0 -1 1 -1
0 1 0 0 0 0 -1 -1 1
-4 0 1 0 1 1 0 1 0'

ti2_prog() { command -v "$1" || command -v "4ti2-$1" || command -v "4ti2_$1"; }

ti2_test() {      # $1 = markov or graver: run it on the five-ray lattice; sets TEST_RC
    local prog dir ext
    TEST_RC=0
    prog="$(ti2_prog "$1")" || return 0                # not installed: nothing to test
    ext=mar; [ "$1" = graver ] && ext=gra
    dir="$(mktemp -d "${TMPDIR:-/tmp}/generate_pf_4ti2.XXXXXX")" || return 0
    printf '%s\n' "$FIVE_RAY" > "$dir/L.lat"
    "$prog" -q "$dir/L" < /dev/null > /dev/null 2>&1
    TEST_RC=$?
    if [ "$TEST_RC" = 0 ] && [ ! -s "$dir/L.$ext" ]; then TEST_RC=1; fi
    rm -rf "$dir"
    [ "$TEST_RC" = 0 ]
}

HIDE=""; FAILED_4TI2=""
case "$HIDE_4TI2" in
    1) HIDE="markov graver" ;;
    0) ;;
    *) for p in markov graver; do
           if ! ti2_test "$p"; then
               HIDE="$HIDE $p"; FAILED_4TI2="$FAILED_4TI2 $(ti2_prog "$p") (exit $TEST_RC)"
           fi
       done ;;
esac
TI2=""
for p in $HIDE; do TI2="$TI2 $p 4ti2-$p 4ti2_$p"; done
HIDDEN=""
if [ -n "$TI2" ]; then
    NEWPATH=""; SHADOW=""; k=0
    OLDIFS="$IFS"; IFS=":"
    for d in $PATH; do
        IFS="$OLDIFS"
        found=0
        case "$d" in
            "${CONDA_PREFIX:-/nonexistent}"/*) ;;
            *) for t in $TI2; do [ -x "$d/$t" ] && found=1; done ;;
        esac
        if [ "$found" = "1" ]; then
            if [ -z "$SHADOW" ]; then
                SHADOW="$(mktemp -d "${TMPDIR:-/tmp}/generate_pf.XXXXXX")" || exit 1
                trap 'rm -rf "$SHADOW"' EXIT
            fi
            k=$((k + 1)); mkdir "$SHADOW/$k"
            ln -s "$d"/* "$SHADOW/$k"/ 2> /dev/null
            for t in $TI2; do rm -f "$SHADOW/$k/$t"; done
            NEWPATH="${NEWPATH:+$NEWPATH:}$SHADOW/$k"; HIDDEN="$HIDDEN $d"
        else
            NEWPATH="${NEWPATH:+$NEWPATH:}$d"
        fi
        IFS=":"
    done
    IFS="$OLDIFS"
    PATH="$NEWPATH"; export PATH
fi

if [ "$KEEP_AWAKE" = "1" ] && [ -x /usr/bin/caffeinate ]; then
    /usr/bin/caffeinate -i -w $$ > /dev/null 2>&1 &     # until this script exits
fi

# one process per core is the parallelism: keep every library single-threaded
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1

NCPU="$(sysctl -n hw.ncpu 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo '?')"
echo "generate_pf: h11 = $N..$M, $C processes (this machine has $NCPU), timeout ${TIMEOUT}s"
[ -n "$GENERATE_ARGS$*" ] && echo "  options for generate_pf.py: $GENERATE_ARGS $*"
echo "  $(date)  $(hostname)"
echo "  python: $PY ($("$PY" -c 'import sys; print(sys.version.split()[0])'))${CONDA_ENV:+, conda env $CONDA_ENV}"
echo "  data: $DATA_DIR   outputs: $OUT_DIR   log: $LOG"
MARKOV="$(ti2_prog markov || true)"
STILL="$(for p in $HIDE; do ti2_prog "$p"; done | tr '\n' ' ')"
if [ -n "$FAILED_4TI2" ]; then
    echo "  4ti2: failed its test run:$FAILED_4TI2"
    [ -n "$HIDDEN" ] && echo "        hidden for this run; reinstall 4ti2 (e.g. brew reinstall 4ti2) to use it"
elif [ -n "$HIDDEN" ]; then
    echo "  4ti2: hid markov/graver in:$HIDDEN (HIDE_4TI2=1)"
fi
[ -n "$STILL" ] && echo "        not hidden, being in the conda environment: $STILL"
case " $HIDE " in
    *" markov "*) ;;
    *) if [ -n "$MARKOV" ]; then
           if [ "$HIDE_4TI2" = 0 ]; then echo "  4ti2: $MARKOV (not tested: HIDE_4TI2=0)"
           else echo "  4ti2: $MARKOV (works on the five-ray lattice)"; fi
       elif [ -z "$FAILED_4TI2$HIDDEN" ]; then
           echo "  4ti2: none on PATH (the code uses its own Graver fallback)"
       fi ;;
esac
if is_int "$NCPU" && [ "$C" -gt "$NCPU" ]; then
    echo "  note: more processes than cores"
fi

# ---------------------------------------------------------------- the run
# Each step runs in the background while this script waits for it, so that Ctrl-C, kill or a
# closed terminal reach it at once: the trap passes the signal on as TERM, which the Python
# steps treat like Ctrl-C (generate_pf.py stops its workers; every finished record is kept).
CHILD=""
interrupted() {
    trap '' INT TERM HUP
    if [ -n "$CHILD" ]; then
        kill -TERM "$CHILD" 2> /dev/null
        wait "$CHILD" 2> /dev/null
    fi
    echo
    echo "generate_pf: interrupted -- run the same command again to continue"
    exit 130
}
trap interrupted INT TERM HUP

step() {
    "$@" &
    CHILD=$!
    wait "$CHILD"
    local rc=$?
    CHILD=""
    [ "$rc" -eq 130 ] && interrupted               # the step itself was stopped
    return "$rc"
}

FAILED=""
h="$N"
while [ "$h" -le "$M" ]; do
    echo
    echo "=================================== h11 = $h ==================================="
    if ! step "$PY" glsm_classes.py "$h" --data "$DATA_DIR" --out "$OUT_DIR" --cores "$C"; then
        FAILED="$FAILED $h(classes)"
    elif ! step "$PY" generate_pf.py "$h" --data "$DATA_DIR" --out "$OUT_DIR" \
            --cores "$C" --timeout "$TIMEOUT" $GENERATE_ARGS "$@"; then
        FAILED="$FAILED $h(solve)"
    elif ! step "$PY" pf_outputs.py "$h" --out "$OUT_DIR"; then
        FAILED="$FAILED $h(outputs)"
    fi
    h=$((h + 1))
done

echo
echo "=================================== report ======================================"
if [ -f scan_report.py ]; then
    # the diagnostics of the whole run in one file (printed too); a failure here is not fatal
    step "$PY" scan_report.py "$N" "$M" --out "$OUT_DIR" || echo "generate_pf: scan_report.py failed (see $LOG)"
fi

echo
if [ -n "$FAILED" ]; then
    echo "generate_pf: finished with failures:$FAILED (see $LOG)"
    exit 1
fi
echo "generate_pf: done, h11 = $N..$M -> $OUT_DIR  ($(date))"
