#!/usr/bin/env bash
# =============================================================================
# run_pipeline.sh — Credit Default Scoring System
# Installs dependencies, registers the Jupyter kernel, and executes all
# notebooks in order, saving outputs in-place.
#
# Usage:
#   chmod +x run_pipeline.sh   (first time only)
#   ./run_pipeline.sh
# =============================================================================

set -euo pipefail

# --- Colours -----------------------------------------------------------------
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
CYAN='\033[0;36m'; BOLD='\033[1m'; NC='\033[0m'

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$SCRIPT_DIR/venv"
NOTEBOOKS=(
  "notebooks/01_eda.ipynb"
  "notebooks/02_woe_iv_features.ipynb"
  "notebooks/03_modeling.ipynb"
  "notebooks/04_model_validation.ipynb"
)

# --- Helpers -----------------------------------------------------------------
log()     { echo -e "${CYAN}[INFO]${NC}  $*"; }
success() { echo -e "${GREEN}[OK]${NC}    $*"; }
warn()    { echo -e "${YELLOW}[WARN]${NC}  $*"; }
error()   { echo -e "${RED}[ERROR]${NC} $*"; exit 1; }
section() { echo -e "\n${BOLD}$*${NC}"; echo "$(printf '─%.0s' {1..60})"; }

elapsed() {
  local seconds=$1
  printf '%dm %02ds' $((seconds / 60)) $((seconds % 60))
}

# =============================================================================
section "Credit Default Scoring — Pipeline Runner"
echo "Project: $SCRIPT_DIR"
echo "Started: $(date '+%Y-%m-%d %H:%M:%S')"
PIPELINE_START=$(date +%s)

# =============================================================================
section "Step 1 — Activate virtual environment"

[[ -f "$VENV/bin/activate" ]] || error "venv not found at $VENV. Run: python3 -m venv venv"
source "$VENV/bin/activate"
success "Activated: $(python --version)"

# =============================================================================
section "Step 2 — Register Jupyter kernel"

KERNEL_NAME="credit-scoring"
if ! python -m ipykernel --version &>/dev/null; then
  warn "ipykernel not found — using default python3 kernel."
  KERNEL_NAME="python3"
elif jupyter kernelspec list 2>/dev/null | grep -q "$KERNEL_NAME"; then
  success "Kernel '$KERNEL_NAME' already registered."
else
  python -m ipykernel install --user \
    --name="$KERNEL_NAME" \
    --display-name="Python (credit-scoring)"
  success "Kernel '$KERNEL_NAME' registered."
fi

# =============================================================================
section "Step 3 — Create outputs directory"

mkdir -p "$SCRIPT_DIR/outputs"
success "outputs/ ready."

# =============================================================================
section "Step 4 — Execute notebooks"

NOTEBOOK_TIMES=()
ALL_PASSED=true

for NB_REL in "${NOTEBOOKS[@]}"; do
  NB_PATH="$SCRIPT_DIR/$NB_REL"
  NB_NAME="$(basename "$NB_PATH")"

  echo ""
  log "Running: $NB_NAME"
  NB_START=$(date +%s)

  # nbconvert executes the notebook in-place (overwrites with cell outputs)
  if jupyter nbconvert \
       --to notebook \
       --execute \
       --inplace \
       --ExecutePreprocessor.timeout=1800 \
       --ExecutePreprocessor.kernel_name="$KERNEL_NAME" \
       "$NB_PATH" 2>&1 | \
     grep -v "^$" | \
     sed "s/^/         /"; then

    NB_END=$(date +%s)
    SECS=$((NB_END - NB_START))
    NOTEBOOK_TIMES+=("$NB_NAME: $(elapsed $SECS)")
    success "$NB_NAME completed in $(elapsed $SECS)"
  else
    NB_END=$(date +%s)
    SECS=$((NB_END - NB_START))
    NOTEBOOK_TIMES+=("$NB_NAME: FAILED after $(elapsed $SECS)")
    warn "$NB_NAME FAILED after $(elapsed $SECS)"
    ALL_PASSED=false
    # Continue to show remaining notebooks in summary, but don't run them
    for REMAINING in "${NOTEBOOKS[@]}"; do
      [[ "$REMAINING" == "$NB_REL" ]] && continue
      NOTEBOOK_TIMES+=("$(basename $REMAINING): skipped")
    done
    break
  fi
done

# =============================================================================
section "Run Summary"

PIPELINE_END=$(date +%s)
TOTAL=$((PIPELINE_END - PIPELINE_START))

for entry in "${NOTEBOOK_TIMES[@]}"; do
  if [[ "$entry" == *"FAILED"* ]]; then
    echo -e "  ${RED}✗${NC} $entry"
  elif [[ "$entry" == *"skipped"* ]]; then
    echo -e "  ${YELLOW}–${NC} $entry"
  else
    echo -e "  ${GREEN}✓${NC} $entry"
  fi
done

echo ""
echo "Total runtime: $(elapsed $TOTAL)"
echo "Finished:      $(date '+%Y-%m-%d %H:%M:%S')"

if $ALL_PASSED; then
  echo ""
  echo -e "${GREEN}${BOLD}Pipeline complete. Outputs saved to outputs/${NC}"
  echo ""
  echo "Key output files:"
  for f in \
    "outputs/woe_pipeline.pkl" \
    "outputs/iv_table.csv" \
    "outputs/lr_scorecard.pkl" \
    "outputs/xgb_challenger.pkl" \
    "outputs/scorecard_points.csv" \
    "outputs/validation_report.csv" \
    "outputs/ifrs9_staging_output.csv"; do
    [[ -f "$SCRIPT_DIR/$f" ]] \
      && echo -e "  ${GREEN}✓${NC} $f" \
      || echo -e "  ${YELLOW}?${NC} $f (not found)"
  done
else
  echo ""
  echo -e "${RED}${BOLD}Pipeline failed. Check the notebook above for the error.${NC}"
  echo "Tip: open the failed notebook in Jupyter to inspect cell-level output."
  exit 1
fi
