from collections import defaultdict
import pandas as pd

from scbamtools.annotation import (
    load_GTF,
    GenomeAnnotation,
    decompose,
    GTFClassifier,
    default_lookup,
    IsoformOverlap,
)

##TO DO: 1) make explicit event tables out of blocks and junctions (initially just casette exons and alt 5/3)
# 2) download vastdb table on the fly (human) and match to the events we have 
def make_gene_table(raw_df):
    '''
    Takes the output of load_GTF and produces a gene table with one row per gene.
    '''
    tx_rows = raw_df[raw_df['feature'] == 'transcript']
    return (
        tx_rows.groupby('gene_id', as_index=False)
        .agg(
            gene_name=('gene_name', 'first'),
            chrom=('chrom', 'first'),
            start=('start', 'min'),
            end=('end', 'max'),
            strand=('strand', 'first'),
        )
    )

def make_transcript_table(raw_df):
    '''
    Takes output of load_GTF and produces a transcript table with one row per transcript.
    '''
    tx_rows = raw_df[raw_df['feature'] == 'transcript']
    return (
        tx_rows.groupby('transcript_id', as_index=False)
        .agg(
            gene_id=('gene_id', 'first'),
            transcript_type=('transcript_type', 'first'),
            chrom=('chrom', 'first'),
            start=('start', 'min'),
            end=('end', 'max'),
            strand=('strand', 'first'),
        )
    )


def make_junction_table(raw_df):
    '''
    Takes output of load_GTF and produces two normalized tables:

      junctions_df            — one row per unique (chrom, left, right) junction
      junction_transcripts_df — one row per (junction_id, transcript_id) pair, basically mapping which transcripts use which junctions.

    Coordinates are strand-agnostic like in SAM format: "left" is the genomically lower endpoint
    (end of the upstream exon in genomic order), "right" is the genomically
    higher endpoint (start of the downstream exon). 
    
    Only real introns are kept (insplico style guard)
    ("left" < "right") — guards against zero/negative-length junctions from
    adjacent or overlapping exons.

    Returns: (junctions_df, junction_transcripts_df)
    '''
    exon_df = raw_df[raw_df['feature'] == 'exon']

    # (chrom, left, right) -> set of transcripts using this junction
    junctions = defaultdict(set)

    for tx_id, tx_exons in exon_df.groupby('transcript_id'):
        exons = tx_exons.sort_values('start')
        chrom = exons.iloc[0]['chrom']
        ends = exons['end'].values
        starts = exons['start'].values

        for i in range(len(exons) - 1):
            left = int(ends[i])
            right = int(starts[i + 1])
            if left >= right:
                continue  # require a real intron gap
            junctions[(chrom, left, right)].add(tx_id)

    junction_rows = []
    membership_rows = []
    for jid, ((c, l, r), txs) in enumerate(junctions.items()):
        junction_rows.append({
            'junction_id': jid,
            'chrom': c,
            'left': l,
            'right': r,
        })
        for tx_id in sorted(txs):
            membership_rows.append({
                'junction_id': jid,
                'transcript_id': tx_id,
            })

    return pd.DataFrame(junction_rows), pd.DataFrame(membership_rows)


def make_block_table(ga, raw_df):
    '''
    Decompose the GenomeAnnotation into non-overlapping blocks and produce two
    normalized tables:

      blocks_df         — one row per block (block_id, chrom, start, end, is_event)
      block_isoforms_df — one row per (block_id, transcript_id) pair, with role
                          ('inclusion' / 'exclusion') and feature_type ('C'/'U'/'N',
                          NULL for exclusion)

    For each segment (from decompose), we look at the frozenset of GTF feature
    row indices and determine for each transcript whether it includes the block
    (if it has an exon here, then inclusion isoform) or excludes it (splices over it, then
    exclusion isoform). Pure intron blocks (no inclusion isoforms) are dropped.

    Returns: (blocks_df, block_isoforms_df)
    '''
    block_rows = []
    isoform_rows = []
    block_id = 0

    for chrom, nc in ga.chrom_ncls_map.items():
        for start, end, row_ids in decompose(nc):
            inclusion = {}     # tx_id -> 'C' / 'U' / 'N'
            exclusion = set()

            # Group features per transcript and apply bit-flag lookup
            isoform_overlaps = defaultdict(IsoformOverlap)
            for rid in row_ids:
                row = raw_df.iloc[rid]
                info = isoform_overlaps[row['transcript_id']]
                info.flags |= row['feature_flag']

            for tx_id, info in isoform_overlaps.items():
                char = default_lookup[info.flags]
                # 'C'/'U'/'N' = exonic here (this tx includes the block); 'I' = intronic (excludes it); antisense/'-' ignored
                if char in 'CUN': 
                    inclusion[tx_id] = char
                elif char == 'I':
                    exclusion.add(tx_id)
                # other chars (lowercase antisense, '-' intergenic) are ignored

            # Drop pure-intron blocks
            if not inclusion:
                continue

            block_rows.append({
                'block_id': block_id,
                'chrom': chrom,
                'start': int(start),
                'end': int(end),
                'is_event': bool(inclusion and exclusion),
            })
            for tx_id, ft in inclusion.items():
                isoform_rows.append({
                    'block_id': block_id,
                    'transcript_id': tx_id,
                    'role': 'inclusion',
                    'feature_type': ft,
                })
            for tx_id in exclusion:
                isoform_rows.append({
                    'block_id': block_id,
                    'transcript_id': tx_id,
                    'role': 'exclusion',
                    'feature_type': None,
                })
            block_id += 1

    return pd.DataFrame(block_rows), pd.DataFrame(isoform_rows)
