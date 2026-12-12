"""Transfer tags and sequences between BAM records using BED and addXS inputs.

Usage:
    transfer_bam_tags.py INPUT_BAM CORRECTED_BAM FILTERED_INDICES GETFASTA_BED ADDXS_SAM

INPUT_BAM must hold exactly the alignments given to `bedtools bamtobed`
(mapped primary alignments, e.g. `samtools view -F 3844`): its records are
paired with CORRECTED_BAM in file order, and their names must match.

Tags that describe the uncorrected alignment or read sequence (NM, MD, AS, ms,
cs, cg, de, dv, nn, MM, ML, MN) are dropped, the uncorrected alignment is kept
in the OA tag, and XS is derived from the splice motif that addXS prints
(GT-AG, GC-AG: +; CT-AC, CT-GC: -; anything else: ?).
"""

import argparse

import pysam

STALE_TAGS = {"NM", "MD", "AS", "ms", "cs", "cg", "de", "dv", "nn", "MM", "ML", "MN"}

# AT-AC / GT-AT are left out: in long-read alignments they are mostly misaligned GT-AG junctions.
MOTIF_STRAND = {"GTAG": "+", "GCAG": "+", "CTAC": "-", "CTGC": "-"}


def load_filtered_indices(path):
    with open(path, "r") as filtered_indices_file:
        return {int(line) for line in filtered_indices_file if line.strip()}


def advance_to_first_data_line(handle):
    line = next(handle)
    while line[0] == "@":
        line = next(handle)
    return line


def motif_strand(addxs_columns, alignment):
    """Strand of the splice motif addXS printed for the junction that set the strand."""
    # addXS's own XS tag is not used: it becomes unreliable once addXS has processed
    # a read with a long exon (fixed-size buffers in its low-complexity check overflow).
    strand = MOTIF_STRAND.get(addxs_columns[0][-4:], "?")
    if strand == "?" and addxs_columns[-1][:2] == "YS":
        alignment.set_tag("YS", int(addxs_columns[-1].split(":")[-1]), value_type="i")
    return strand


def original_alignment(alignment):
    """Value of the SAM OA tag for the uncorrected alignment."""
    nm = alignment.get_tag("NM") if alignment.has_tag("NM") else ""
    strand = "-" if alignment.is_reverse else "+"
    return (
        f"{alignment.reference_name},{alignment.reference_start + 1},{strand},"
        f"{alignment.cigarstring},{alignment.mapping_quality},{nm};"
    )


def build_parser():
    p = argparse.ArgumentParser(
        description="Copy tags from the input BAM onto the corrected BAM and set XS."
    )
    p.add_argument("source_bam", help="input BAM given to bedtools bamtobed")
    p.add_argument("target_bam", help="corrected BAM from bedToBam")
    p.add_argument("filtered_indices", help="indices of reads removed by remove_zero_blocks.py")
    p.add_argument("bed", help="bedtools getfasta -split -bedOut output for the corrected BED")
    p.add_argument("addxs", help="addXS output for the corrected BAM")
    return p


def main():
    args = build_parser().parse_args()

    bam_file_in1 = pysam.AlignmentFile(args.source_bam, "rb")
    bam_file_in2 = pysam.AlignmentFile(args.target_bam, "rb")
    target_bam_filtered_indices = load_filtered_indices(args.filtered_indices)
    bam_file_out = pysam.AlignmentFile(
        f"{args.target_bam}.final.bam", "wb", template=bam_file_in2
    )

    with open(args.bed, "r") as seqs_in, open(args.addxs, "r") as addxs_in:
        addxs_line = advance_to_first_data_line(addxs_in)

        for i, alignment_in1 in enumerate(bam_file_in1):
            if i in target_bam_filtered_indices:
                continue

            alignment_in2 = next(bam_file_in2, None)
            if alignment_in2 is None or alignment_in2.query_name != alignment_in1.query_name:
                found = "no record" if alignment_in2 is None else alignment_in2.query_name
                raise SystemExit(
                    f"Record {i} of {args.source_bam} ({alignment_in1.query_name}) does not "
                    f"match {args.target_bam} ({found}). The input BAM must hold only the "
                    "alignments converted by bedtools bamtobed (samtools view -F 3844)."
                )
            seq = next(seqs_in).rstrip("\n").split("\t")[12]

            # pysam infers B-array subtypes itself and rejects an explicit "B".
            alignment_in2.set_tags(
                [
                    (tag, value) if value_type == "B" else (tag, value, value_type)
                    for tag, value, value_type in alignment_in1.get_tags(with_value_type=True)
                    if tag not in STALE_TAGS
                ]
            )
            alignment_in2.set_tag("OA", original_alignment(alignment_in1), value_type="Z")
            alignment_in2.mapping_quality = alignment_in1.mapping_quality
            alignment_in2.seq = seq.strip()

            if "N" in alignment_in2.cigarstring:
                addxs_cols = addxs_line.strip().split("\t")
                strand = motif_strand(addxs_cols, alignment_in2)
                alignment_in2.set_tag("XS", strand, value_type="A")

            bam_file_out.write(alignment_in2)
            addxs_line = next(addxs_in, None)

        if next(bam_file_in2, None) is not None:
            raise SystemExit(f"{args.target_bam} has more records than {args.source_bam}.")

    bam_file_in1.close()
    bam_file_in2.close()
    bam_file_out.close()


if __name__ == "__main__":
    main()
