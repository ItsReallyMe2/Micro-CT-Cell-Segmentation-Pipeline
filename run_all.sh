#!/usr/bin/env bash
# Full pipeline on one scan.
#
#   bash run_all.sh SCAN.tif WORKDIR [CONFIG.json] [--peel-mode MODE] [--peel N] [--peel-air]
#                    [--peel-class CLASS] [--peel-max-tier K] [--tight-mask] [--drop-dark-cells] [--skip-volumes]
#                    [--tight-mask-level F] [--tight-mask-trim N] [--tight-mask-width W] [--dark-cell-share S]
#                    [--stop-after-masks] [--organs KITDIR] [--crop z0:z1,y0:y1,x0:x1] [--crop-margin N|full] [--mask-signal]
#                    [--proofread | --no-proofread]
#                    [--validate [clear|unresolved|dense|all]] [--validate-scale 1|2|3] [--validate-max-blocks N]
#
# Part of the scan only (default: whole file):
#   --crop 1000:1700,130:800,200:900   process only this box (voxels: slices, rows, columns); positions in all outputs
#                                   are counted from the corner of the box; the calibration still uses the whole file
#   --crop-margin 200 | full        for a box that cuts through tissue, above all a thin one: masks and segmentation work
#                                   on the box enlarged by this many voxels on every side (full: the whole file), and the
#                                   cells whose centre lies inside the box are kept, whole. Positions then count from the
#                                   corner of the larger box
# Your own organs (default: automatic geometric pieces):
#   --stop-after-masks              stop after the masks (minutes) and write WORKDIR/organs for  python organs_napari.py WORKDIR/organs
#   --organs WORKDIR/organs         same command again with this flag: full run; cell table, MorphoGraphX stacks and QC use
#                                   the organs you marked (stacks in mgx_organs/, none for the organ named `other`)
# Clean-up packages (default: written for your named organs when --organs is given):
#   with --organs, the run ends by writing one clean-up package per named organ into WORKDIR/proofread/NAME, ready for
#   python proofread_napari.py WORKDIR/proofread/NAME ; a package that already holds corrections is left untouched
#   --proofread                     also without --organs: one package per automatic piece of at least 200 cells
#   --no-proofread                  write no packages
# Second opinion (default: off; needs a GPU to be practical):
#   --validate                      after the segmentation, Cellpose segments the larger cells as well (transition tissue and
#                                   tissue with resolved walls) and every cell there gets a verdict (val_agreement in
#                                   cells.csv: match, split, merged, not_found, partial). Nothing is replaced.
#                                   `--validate unresolved`, `dense` or `all` choose other tissue
#   --validate-scale S              enlargement of the image before Cellpose (default 2; cost grows with S^3)
#   --validate-max-blocks N         trial on the N blocks with most cells to test
#   other settings (model, normalisation, CPU) and labels from another tool: see README, "Validation"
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
# --mask-signal: the MorphoGraphX signal stack of an organ shows only that organ (neighbouring tissue in the box is black).
# --skip-volumes leaves out the three whole-volume TIFFs (about 6 x the input size).
set -euo pipefail
usage() { awk 'NR>1 && /^#/ {print; next} NR>1 {exit}' "$0"; exit "${1:-0}"; }
EXTRA=()
POS=(); MODE=""; N=""; AIR=0; SKIP=0; CLS=""; TIER=""; TIGHT=0; NODARK=0; STOP=0; ORG=""; MASKSIG=0; PROOF=""
while [ $# -gt 0 ]; do
    case "$1" in
        --peel-mode) [ $# -ge 2 ] || usage 2; MODE="$2"; shift 2 ;;
        --peel)      [ $# -ge 2 ] || usage 2; N="$2"; shift 2 ;;
        --peel-air)  AIR=1; shift ;;
        --peel-class)    [ $# -ge 2 ] || usage 2; CLS="$2"; shift 2 ;;
        --peel-max-tier) [ $# -ge 2 ] || usage 2; TIER="$2"; shift 2 ;;
        --skip-volumes) SKIP=1; shift ;;
        --tight-mask)      TIGHT=1; shift ;;
        --tight-mask-level|--tight-mask-trim|--tight-mask-width|--dark-cell-share|--crop) [ $# -ge 2 ] || usage 2; EXTRA+=("$1" "$2"); shift 2 ;;
        --validate) if [ $# -ge 2 ] && [[ "$2" =~ ^(clear|unresolved|dense|all)$ ]]; then EXTRA+=("$1" "$2"); shift 2; else EXTRA+=("$1" clear); shift; fi ;;
        --validate-scale|--validate-max-blocks|--crop-margin) [ $# -ge 2 ] || usage 2; EXTRA+=("$1" "$2"); shift 2 ;;
        --drop-dark-cells) NODARK=1; shift ;;
        --stop-after-masks) STOP=1; shift ;;
        --mask-signal) MASKSIG=1; shift ;;
        --proofread)    PROOF=1; shift ;;
        --no-proofread) PROOF=0; shift ;;
        --organs)    [ $# -ge 2 ] || usage 2; ORG="$2"; shift 2 ;;
        -h|--help)   usage 0 ;;
        --*)         echo "unknown option: $1" >&2; usage 2 ;;
        *)           POS+=("$1"); shift ;;
    esac
done
if [ ${#POS[@]} -lt 2 ] || [ ${#POS[@]} -gt 3 ]; then usage 2; fi
INPUT="${POS[0]}"; WORK="${POS[1]}"; CONFIG=""
if [ ${#POS[@]} -eq 3 ]; then CONFIG="${POS[2]}"; fi
DIR="$(cd "$(dirname "$0")" && pwd)"
if [ "$STOP" = 1 ] && [ -n "$ORG" ]; then echo "use --stop-after-masks first, mark the organs, then run again with --organs" >&2; exit 2; fi
if [ -n "$ORG" ] && [ ! -f "$ORG/strokes.npz" ]; then echo "no saved strokes in $ORG: mark the organs first (python organs_napari.py $ORG, Save)" >&2; exit 2; fi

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
if [ "$STOP" = 1 ]; then
    python "$DIR/s06_organs.py" prepare --work "$WORK"
    echo "stopped after the masks. Mark the organs:  python $DIR/organs_napari.py $WORK/organs"
    echo "then repeat this command with  --organs $WORK/organs  in place of  --stop-after-masks"
    exit 0
fi
# erode + air (from the command line or the config file) needs a first, standard segmentation to find the air spaces
TWO_PASS=$(python -c "import json,sys; c=json.load(open(sys.argv[1])); print(int(c.get('peel_mode')=='erode' and bool(c.get('peel_air'))))" "$WORK/config_used.json")
if [ "$TWO_PASS" = 1 ]; then python "$DIR/s02_segment.py" --work "$WORK" --first-pass; fi
python "$DIR/s02_segment.py" --work "$WORK"
VAL=$(python -c "import json,sys; print(json.load(open(sys.argv[1])).get('validate', 'none'))" "$WORK/config_used.json")
if [ "$VAL" != "none" ]; then python "$DIR/s02b_validate.py" --work "$WORK" --no-update; fi
python "$DIR/s03_measure.py" --work "$WORK"
if [ -n "$ORG" ]; then python "$DIR/s06_organs.py" apply --work "$WORK" --kit "$ORG" --write-cells; fi
A4=(--work "$WORK")
if [ "$SKIP" = 1 ]; then A4+=(--skip-volumes); fi
if [ "$MASKSIG" = 1 ]; then A4+=(--mask-signal); fi
python "$DIR/s04_export.py" "${A4[@]}"
python "$DIR/s05_qc.py" --work "$WORK"
if [ -z "$PROOF" ]; then if [ -n "$ORG" ]; then PROOF=1; else PROOF=0; fi; fi
if [ "$PROOF" = 1 ]; then
    A7=(--work "$WORK"); if [ -n "$ORG" ]; then A7+=(--kit "$ORG"); fi
    python "$DIR/s07_proofread.py" export-all "${A7[@]}"
    echo "clean-up, one organ at a time:"
    echo "  python $DIR/proofread_napari.py $WORK/proofread/NAME"
    echo "  python $DIR/s07_proofread.py import --pkg $WORK/proofread/NAME"
fi
echo "done: results in $WORK (see log.txt, cells.csv, mgx*/, qc/)"
