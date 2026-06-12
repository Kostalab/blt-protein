# Protein Toy Data

This directory is a tiny smoke-test dataset for adapting BLT to protein
sequences.

- `toy_proteins.fasta` is the source FASTA input.
- `toy_proteins.jsonl` is the BLT-ready output. BLT reads the protein sequence
  from the `text` field and keeps the FASTA header in metadata.

Regenerate the JSONL:

```bash
python scripts/fasta_to_blt_jsonl.py \
  data/protein_toy/toy_proteins.fasta \
  data/protein_toy/toy_proteins.jsonl
```

Inspect JSONL reading, byte tokenization, and patch lengths:

```bash
python scripts/verify_blt_protein_data.py data/protein_toy/toy_proteins.jsonl --limit 3
```

If BLT's runtime dependencies are missing from the active environment, the
verifier falls back to plain JSONL reading and equivalent static or byte patch
lengths.
