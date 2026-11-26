#!/usr/bin/env bash
# Full pipeline on one scan.
#
#   bash run_all.sh SCAN.tif WORKDIR [CONFIG.json] [--peel-mode MODE] [--peel N] [--peel-air]
#                    [--peel-class CLASS] [--peel-max-tier K] [--tight-mask] [--drop-dark-cells] [--skip-volumes]
#                    [--tight-mask-level F] [--tight-mask-trim N] [--tight-mask-width W] [--dark-cell-share S]
#
# Peeling of the outer layers (default: none):
#   --peel-mode layers --peel 2     leave the 2 outermost CELL LAYERS out of the MorphoGraphX stacks (whole cells)
#   --peel-mode depth  --peel 10    leave out cells whose centre is closer than 10 VOXELS to the surface (whole cells)
#   --peel-mode erode  --peel 6     erode the tissue by 6 VOXELS before segmentation (cells at the new rim are cut)
#   --peel-air                      count enclosed air spaces as outside too (default: outer tissue surface only)
#   --peel-class objects_only       peel only above low-confidence tissue: objects_only (dense, walls not verifiable)
#                                   or unresolved (objects_only + transition); default all
#   --peel-max-tier 2               layers / depth only: peel only cells with evidence tier <= 2
# Mask and verification (default: off):
#   --tight-mask                    tighter tissue mask: opens narrow dark gaps between organs, trims the halo
#   --tight-mask-level 0.6          strength of the tight mask (default 0.4; higher = more aggressive); implies --tight-mask
#   --tight-mask-trim 6             depth (voxels) to which dark voxels are removed at the surface (default 4)
#   --drop-dark-cells               leave cells flagged dark_cell (dark space, not tissue) out of the exported stacks
#   --dark-cell-share 0.3           bright share below which a cell reaching the outside is flagged dark_cell (default 0.2)
# --skip-volumes leaves out the three whole-volume TIFFs (about 6 x the input size).
set -euo pipefail
usage() { sed -n '2,22p' "$0"; exit "${1:-0}"; }
EXTRA=()
POS=(); MODE=""; N=""; AIR=0; SKIP=0; CLS=""; TIER=""; TIGHT=0; NODARK=0
while [ $# -gt 0 ]; do
    case "$1" in
        --peel-mode) [ $# -ge 2 ] || usage 2; MODE="$2"; shift 2 ;;
        --peel)      [ $# -ge 2 ] || usage 2; N="$2"; shift 2 ;;
        --peel-air)  AIR=1; shift ;;
        --peel-class)    [ $# -ge 2 ] || usage 2; CLS="$2"; shift 2 ;;
        --peel-max-tier) [ $# -ge 2 ] || usage 2; TIER="$2"; shift 2 ;;
        --skip-volumes) SKIP=1; shift ;;
        --tight-mask)      TIGHT=1; shift ;;
        --tight-mask-level|--tight-mask-trim|--tight-mask-width|--dark-cell-share) [ $# -ge 2 ] || usage 2; EXTRA+=("$1" "$2"); shift 2 ;;
        --drop-dark-cells) NODARK=1; shift ;;
        -h|--help)   usage 0 ;;
        --*)         echo "unknown option: $1" >&2; usage 2 ;;
        *)           POS+=("$1"); shift ;;
    esac
done
if [ ${#POS[@]} -lt 2 ] || [ ${#POS[@]} -gt 3 ]; then usage 2; fi
INPUT="${POS[0]}"; WORK="${POS[1]}"; CONFIG=""
if [ ${#POS[@]} -eq 3 ]; then CONFIG="${POS[2]}"; fi
DIR="$(cd "$(dirname "$0")" && pwd)"

A0=(--input "$INPUT" --work "$WORK")
if [ -n "$CONFIG" ]; then A0+=(--config "$CONFIG"); fi
if [ -n "$MODE" ];   then A0+=(--peel-mode "$MODE"); fi
if [ -n "$N" ];      then A0+=(--peel "$N"); fi
if [ "$AIR" = 1 ];   then A0+=(--peel-air); fi
if [ -n "$CLS" ];    then A0+=(--peel-class "$CLS"); fi
if [ -n "$TIER" ];   then A0+=(--peel-max-tier "$TIER"); fi
if [ "$TIGHT" = 1 ];  then A0+=(--tight-mask); fi
if [ "$NODARK" = 1 ]; then A0+=(--drop-dark-cells); fi
if [ ${#EXTRA[@]} -gt 0 ]; then A0+=("${EXTRA[@]}"); fi
python "$DIR/s00_calibrate.py" "${A0[@]}"
python "$DIR/s01_masks.py" --work "$WORK"
# erode + air (from the command line or the config file) needs a first, standard segmentation to find the air spaces
TWO_PASS=$(python -c "import json,sys; c=json.load(open(sys.argv[1])); print(int(c.get('peel_mode')=='erode' and bool(c.get('peel_air'))))" "$WORK/config_used.json")
if [ "$TWO_PASS" = 1 ]; then python "$DIR/s02_segment.py" --work "$WORK" --first-pass; fi
python "$DIR/s02_segment.py" --work "$WORK"
python "$DIR/s03_measure.py" --work "$WORK"
A4=(--work "$WORK")
if [ "$SKIP" = 1 ]; then A4+=(--skip-volumes); fi
python "$DIR/s04_export.py" "${A4[@]}"
python "$DIR/s05_qc.py" --work "$WORK"
echo "done: results in $WORK (see log.txt, cells.csv, mgx*/, qc/)"
