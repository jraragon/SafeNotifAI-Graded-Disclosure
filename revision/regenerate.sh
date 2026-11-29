#!/usr/bin/env bash
# SafeNotifAI v1.1.0 — regenerates N0 (preregistered comparison) and the revision analyses
# from this repository, in a clean virtual environment, and compares them with the stored results.
# It does not change any protocol, seed, budget, model or parameter.
#
# Usage (from any directory):
#   bash revision/regenerate.sh <empty_work_dir>
# Options (environment variables):
#   ONLY_N0=1               run only the preregistered comparison (decisivo.py, ~1-2 min)
#   PYTHON=<interpreter>    interpreter used to create the venv (default: python3)
#   ALLOW_OTHER_PYTHON=1    continue with a Python other than 3.13.18 (then tolerances T1/T2 apply, see revision/README.md)
# Requirements: bash, git, network access to GitHub (OffendES) and PyPI. Duration of the full run: ~25 min on 2 CPUs.
set -euo pipefail

PY_EXPECTED="3.13.18"
CORPUS_URL="https://github.com/fmplaza/OffendES"
CORPUS_COMMIT="3a15cde85f5aeb920da36737daa79982a6e8b88d"

REV=$(cd "$(dirname "$0")" && pwd)
ROOT=$(dirname "$REV")
D=${1:?usage: bash revision/regenerate.sh <empty_work_dir>}
ONLY_N0=${ONLY_N0:-0}
PY=${PYTHON:-python3}

# 1. Exact Python version.
PY_REAL=$("$PY" -c 'import sys; print(".".join(map(str, sys.version_info[:3])))')
if [ "$PY_REAL" != "$PY_EXPECTED" ]; then
  echo "ERROR: Python $PY_REAL found; byte-level reproduction (T0) requires exactly $PY_EXPECTED." >&2
  echo "       Use PYTHON=<interpreter>, or ALLOW_OTHER_PYTHON=1 and apply tolerances T1/T2." >&2
  [ "${ALLOW_OTHER_PYTHON:-0}" = 1 ] || exit 2
fi

mkdir -p "$D"; D=$(realpath "$D")
[ -z "$(ls -A "$D" | grep -v '^logs$' || true)" ] || { echo "ERROR: $D is not empty" >&2; exit 3; }
mkdir -p "$D/logs"
exec > >(tee -a "$D/logs/regeneration.log") 2>&1
echo "== Start $(date -u +%FT%TZ) | Python $PY_REAL | repository $ROOT"

# 2. Snapshot of this repository (working tree, without .git, venvs or local corpus copies).
mkdir -p "$D/repo"
tar -C "$ROOT" --exclude=.git --exclude=.venv --exclude=venv --exclude='datos/offendes' --exclude='__pycache__' -cf - . | tar -C "$D/repo" -xf -
if git -C "$ROOT" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  echo "repository commit $(git -C "$ROOT" rev-parse HEAD) | uncommitted changes: $(git -C "$ROOT" status --porcelain | wc -l)"
fi

# 3. OffendES labels and splits, obtained from the original source (not redistributed by this repository).
git clone -q "$CORPUS_URL" "$D/corpus"
git -C "$D/corpus" checkout -q "$CORPUS_COMMIT"
echo "corpus $(git -C "$D/corpus" rev-parse HEAD)"
mkdir -p "$D/repo/datos/offendes" && cp "$D"/corpus/split_MeOffendES/*.tsv "$D/repo/datos/offendes/"

# 4. Clean environment with pinned versions + full inventory.
"$PY" -m venv "$D/venv" && . "$D/venv/bin/activate"
pip install -q --upgrade pip
pip install -q -r "$REV/requirements-lock.txt"
{ echo "# Python $(python -c 'import sys;print(sys.version)')"; echo "# $(uname -srm)"; pip freeze --all; } > "$D/logs/environment_freeze.txt"

# 5. Run. Revision scripts are copied unchanged next to the v1.0.0 modules they import.
cd "$D/repo"
cp "$REV"/scripts/an_*.py .
mkdir -p salidas_repro salidas_revision fig
sed 's#SALIDA = "salidas"#SALIDA = "salidas_repro"#' decisivo.py > decisivo_repro.py   # only the output directory changes
LIST="decisivo_repro an_N1_fronteras an_N2_capacidad_bootstrap an_N2b_bootstrap an_N2c_mcnemar_corregido an_N3_N8 an_N3_verif an_N5_reglas an_A1_expletivo an_figuras"
[ "$ONLY_N0" = 1 ] && LIST=decisivo_repro
for s in $LIST; do
  t0=$(date +%s); echo "== $s  $(date -u +%T)"
  python "$s.py" > "$D/logs/$s.log" 2>&1
  echo "   ok ($(( $(date +%s) - t0 )) s)"
done
[ -f "$D/logs/an_A1_expletivo.log" ] && cp "$D/logs/an_A1_expletivo.log" salidas_revision/A1_expletivo.txt   # A1 prints to stdout
find salidas_repro salidas_revision fig -type f | sort | xargs sha256sum > "$D/logs/regenerated.sha256"

# 6. Comparison with the stored results.
#    N0 is compared with the preregistered v1.0.0 outputs (salidas/01_preregistered/);
#    the revision analyses with revision/results/{exploratory,retrospective}/.
if [ "$ONLY_N0" = 1 ]; then
  ok=1
  for f in decisivo_tabla.csv decisivo.json; do
    if cmp -s "$ROOT/salidas/01_preregistered/$f" "salidas_repro/$f"; then echo "N0 $f: identical"; else echo "N0 $f: DIFFERENT"; ok=0; fi
  done
  [ $ok = 1 ] || exit 4
else
  REF="$D/reference"; mkdir -p "$REF/salidas_repro" "$REF/salidas_revision"
  cp "$ROOT"/salidas/01_preregistered/decisivo_tabla.csv "$ROOT"/salidas/01_preregistered/decisivo.json "$REF/salidas_repro/"
  cp "$REV"/results/exploratory/* "$REV"/results/retrospective/* "$REF/salidas_revision/"
  python "$REV/scripts/comparar.py" "$REF" "$D/repo" "$D/comparison" > "$D/logs/comparison.log"
  python - "$D/comparison/comparacion_resumen.json" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1]))
print(f"files identical: {r['ficheros_identicos']}/{r['ficheros']} | figures within tolerance: {r['cifras_OK']}/{r['cifras']}")
sys.exit(0 if r["ficheros_identicos"] == r["ficheros"] and r["cifras_OK"] == r["cifras"] else 4)
EOF
fi
echo "== End $(date -u +%FT%TZ)"
