#!/bin/bash
# SpliSync: predict splice sites from long-read alignments and correct the reads.
#
# Usage:
#   bash run_inference.sh -b reads.bam -r genome.fa [-m model.ckpt] [-p predictions.tsv]
#                         [-o outdir/prefix] [-w workers] [-t threads]
#
#   -b  coordinate-sorted BAM of long-read alignments
#   -r  reference FASTA used for the alignment (indexed with samtools faidx if needed)
#   -m  model checkpoint (default: model_weights/cdna_r9.ckpt in the SpliSync directory)
#   -p  existing SpliSync predictions: skip curation and inference, only correct the reads
#   -o  output prefix, or an existing directory (default: the BAM path without .bam)
#   -w  Dask workers for curation (default: 64)
#   -t  threads for samtools (default: 4)
#
# Needs samtools, bedtools, bedToBam, and python with pandas, pysam, torch and
# pytorch_lightning on the PATH (the splisync conda env). Inference needs a GPU.
# Set SPLISYNC_DIR if this script is moved out of the SpliSync directory.
# Output: <prefix>.corrected.bam.final.bam and its index; log: <prefix>.run_inference.log
set -eo pipefail

usage() {
    sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'
    exit "${1:-0}"
}
die() {
    echo "error: $*" >&2
    exit 1
}

SPLISYNC_DIR="${SPLISYNC_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
MODEL="$SPLISYNC_DIR/model_weights/cdna_r9.ckpt"
WORKERS=64
THREADS=4
while getopts "b:r:m:p:o:w:t:h" opt; do
    case "$opt" in
        b) BAM=$OPTARG ;;
        r) REF=$OPTARG ;;
        m) MODEL=$OPTARG ;;
        p) PRED=$OPTARG ;;
        o) PREFIX=$OPTARG ;;
        w) WORKERS=$OPTARG ;;
        t) THREADS=$OPTARG ;;
        h) usage 0 ;;
        *) usage 1 ;;
    esac
done
[ -n "$BAM" ] && [ -n "$REF" ] || usage 1
PREFIX="${PREFIX:-${BAM%.bam}}"

# ==============================================================================
# 1. Check inputs before the long steps
# ==============================================================================
for f in "$BAM" "$REF"; do
    [ -s "$f" ] || die "$f not found or empty"
done
SCRIPTS="bed12_to_introns.py update_introns.py correct_bed_blocks.py remove_zero_blocks.py transfer_bam_tags.py addXS"
MODULES="pandas, pysam"
if [ -n "$PRED" ]; then
    [ -s "$PRED" ] || die "$PRED not found or empty"
else
    [ -s "$MODEL" ] || die "model checkpoint $MODEL not found"
    SCRIPTS="$SCRIPTS curate_dataset.inference.py run_splisync.py checkpoints"
    MODULES="$MODULES, torch, pytorch_lightning"
fi
for f in $SCRIPTS; do
    [ -e "$SPLISYNC_DIR/$f" ] || die "$SPLISYNC_DIR/$f not found; set SPLISYNC_DIR to the SpliSync directory"
done
for tool in samtools bedtools bedToBam python; do
    command -v "$tool" > /dev/null || die "$tool not found on the PATH"
done
python -c "import $MODULES" 2> /dev/null || die "python needs $MODULES"
HEADER=$(samtools view -H "$BAM")
grep -q '^@HD.*SO:coordinate' <<< "$HEADER" || die "$BAM is not coordinate-sorted (run samtools sort)"
if [ ! -s "$REF.fai" ]; then
    samtools faidx "$REF" || die "cannot index $REF; run samtools faidx where the FASTA is writable"
fi

if [ -d "$PREFIX" ] || [[ "$PREFIX" == */ ]]; then
    PREFIX="${PREFIX%/}/$(basename "${BAM%.bam}")"
fi
mkdir -p "$(dirname "$PREFIX")"

LOG="$PREFIX.run_inference.log"
exec > >(tee -a "$LOG") 2>&1
step() { echo "[$(date '+%F %T')] $*"; }

step "SpliSync $([ -n "$PRED" ] && echo "correction with existing predictions" || echo "inference and correction")"
echo "  BAM:         $BAM"
echo "  reference:   $REF"
if [ -n "$PRED" ]; then echo "  predictions: $PRED"; else echo "  model:       $MODEL"; fi
echo "  outputs:     $PREFIX.*"

# Later steps pair records one-to-one with the output of bedtools bamtobed, so the
# reads must be mapped primary alignments only. Curation also writes its features
# next to this BAM, so it is placed under the output prefix.
step "checking for unmapped, secondary, supplementary, QC-fail and duplicate records"
KEPT=$(samtools view -c -F 3844 -@ "$THREADS" "$BAM")
if [ -e "$BAM.bai" ] || [ -e "${BAM%.bam}.bai" ]; then
    TOTAL=$(samtools idxstats "$BAM" | awk '{ n += $3 + $4 } END { print n }')
else
    TOTAL=$(samtools view -c -@ "$THREADS" "$BAM")
fi
[ "$KEPT" -gt 0 ] || die "$BAM has no mapped primary alignments"
WORK_BAM="$PREFIX.F3844.bam"
if [ "$(readlink -m "$WORK_BAM")" = "$(readlink -f "$BAM")" ]; then
    [ "$KEPT" -eq "$TOTAL" ] || die "-o $PREFIX would overwrite the input BAM; choose another output prefix"
elif [ "$KEPT" -eq "$TOTAL" ]; then
    rm -f "$WORK_BAM.bai"
    ln -sf "$(readlink -f "$BAM")" "$WORK_BAM"
    [ ! -e "$BAM.bai" ] || ln -sf "$(readlink -f "$BAM.bai")" "$WORK_BAM.bai"
else
    step "keeping $KEPT of $TOTAL records (samtools view -F 3844) in $WORK_BAM"
    rm -f "$WORK_BAM.bai"
    samtools view -b -F 3844 -@ "$THREADS" -o "$WORK_BAM" "$BAM"
fi

# ==============================================================================
# 2. Data curation and SpliSync model inference
# ==============================================================================
if [ -z "$PRED" ]; then
    [ -e "$WORK_BAM.bai" ] || samtools index "$WORK_BAM"

    step "bedtools merge"
    bedtools merge -i "$WORK_BAM" > "$WORK_BAM.merge"

    step "curate_dataset.inference.py"
    python "$SPLISYNC_DIR/curate_dataset.inference.py" "$WORK_BAM" "$REF" "$WORKERS"

    # run_splisync.py loads the pretrained HyenaDNA files from ./checkpoints.
    DATA_DIR="$(dirname "$WORK_BAM")/inferencedata_$(basename "$WORK_BAM").merge"
    ABS_DATA_DIR=$(readlink -f "$DATA_DIR")
    ABS_MODEL=$(readlink -f "$MODEL")
    step "run_splisync.py"
    (cd "$SPLISYNC_DIR" && python run_splisync.py --data_dir "$ABS_DATA_DIR" --model_path "$ABS_MODEL")
    PRED="$DATA_DIR.predictions.tsv"
    [ -s "$PRED" ] || die "inference did not write $PRED"
fi

# ==============================================================================
# 3. BED block correction
# ==============================================================================
step "bedtools bamtobed"
bedtools bamtobed -i "$WORK_BAM" -bed12 > "$PREFIX.bed12"

step "bed12_to_introns.py"
python "$SPLISYNC_DIR/bed12_to_introns.py" "$PREFIX.bed12" > "$PREFIX.intron_marks"

step "update_introns.py"
python "$SPLISYNC_DIR/update_introns.py" "$PREFIX.intron_marks" "$PRED" \
    --bed "$PREFIX.bed12" -o "$PREFIX.updated_introns.threshold21"

step "correct_bed_blocks.py"
python "$SPLISYNC_DIR/correct_bed_blocks.py" "$PREFIX.bed12" "$PREFIX.updated_introns.threshold21"

step "remove_zero_blocks.py"
python "$SPLISYNC_DIR/remove_zero_blocks.py" "$PREFIX.bed12.corrected"

# ==============================================================================
# 4. BAM reconstruction & tag transfer
# ==============================================================================
step "bedtools getfasta, bedToBam, addXS"
bedtools getfasta -fi "$REF" -bed "$PREFIX.bed12.corrected.rm0block" -split -bedOut \
    > "$PREFIX.bed12.corrected.rm0block.getfasta" &
GETFASTA_PID=$!
bedToBam -i "$PREFIX.bed12.corrected.rm0block" -g "$REF.fai" -bed12 > "$PREFIX.corrected.bam"
samtools index "$PREFIX.corrected.bam"
samtools view -h "$PREFIX.corrected.bam" | "$SPLISYNC_DIR/addXS" "$REF" > "$PREFIX.corrected.bam.addxs"
wait "$GETFASTA_PID"

step "transfer_bam_tags.py"
python "$SPLISYNC_DIR/transfer_bam_tags.py" "$WORK_BAM" "$PREFIX.corrected.bam" \
    "$PREFIX.bed12.corrected.filtered_indices" "$PREFIX.bed12.corrected.rm0block.getfasta" \
    "$PREFIX.corrected.bam.addxs"
samtools index "$PREFIX.corrected.bam.final.bam"

DROPPED=$(wc -l < "$PREFIX.bed12.corrected.filtered_indices")
step "done: $PREFIX.corrected.bam.final.bam ($((KEPT - DROPPED)) of $KEPT reads kept)"
