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
