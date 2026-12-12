# Publication figure and table crosswalk

The final article uses the order of first citation for its figure and table labels. The scientific values, vector panel coordinates, plotting conventions and source data are identical to the frozen [Zenodo v1.1.0 reproducibility record](https://doi.org/10.5281/zenodo.25081751). Some labels in the final manuscript therefore differ from the archive names. Read the final numbering in [the panel crosswalk](PUBLICATION_FIGURE_MAPPING.tsv) and [the table-member crosswalk](PUBLICATION_TABLE_MAPPING.tsv).

The seven main figure identifiers are retained. The six supplementary figures are renumbered as follows.

| Zenodo v1.1.0 label | Final label |
|---|---|
| S1 | S1 |
| S2 | S4 |
| S3 | S2 |
| S4 | S3 |
| S5 | S5 |
| S6 | S6 |

The supplementary table ZIP also carries the final article numbering. Numerical members are byte-identical, and archive-specific identifiers embedded in provenance columns follow their original meanings.

| Zenodo v1.1.0 table | Final table |
|---|---|
| S1 | S2 |
| S2 | S6 |
| S3 | S8 |
| S4 | S7 |
| S5 | S3 |
| S6 | S4 |
| S7 | S1 |
| S8 | S5 |

## Reproduce the article files

Use the verified core ZIP, its manifest and the environment listed in the archive. Extract the core, then run:

    python scripts/revision/publication/reproduce_publication_figures.py --archive /path/to/extracted/core --output publication-replay

The wrapper uses the original figure pipeline and applies the crosswalk to the output filenames. The exact article PDFs are in [publication/figures](publication/figures). The [supplementary table ZIP](publication/tables/Supplementary_Tables_S1_S8.zip) contains the final captions and a data index identifying each archive source member. The published GitHub tag and Zenodo dataset retain their v1.1.0 identities.
