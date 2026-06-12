#!/usr/bin/env python
"""Convert protein FASTA records into BLT JSONL examples.

BLT's JSON reader expects a text-like field. For proteins, the sequence belongs
in `text`; FASTA header details are preserved as metadata fields.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


DEFAULT_ALLOWED_RESIDUES = "ACDEFGHIKLMNPQRSTVWYBXZUO"


@dataclass(frozen=True)
class FastaRecord:
    header: str
    sequence: str


def parse_fasta(path: Path) -> Iterable[FastaRecord]:
    header: str | None = None
    sequence_lines: list[str] = []

    with path.open(encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    yield FastaRecord(header=header, sequence="".join(sequence_lines))
                header = line[1:].strip()
                if not header:
                    raise ValueError(f"{path}:{line_number}: FASTA header is empty")
                sequence_lines = []
            else:
                if header is None:
                    raise ValueError(
                        f"{path}:{line_number}: sequence line appears before header"
                    )
                sequence_lines.append(re.sub(r"\s+", "", line).upper())

    if header is not None:
        yield FastaRecord(header=header, sequence="".join(sequence_lines))


def sample_id_from_header(header: str, index: int) -> str:
    first_field = header.split(None, 1)[0]
    clean = re.sub(r"[^A-Za-z0-9_.:-]+", "_", first_field).strip("_")
    return clean or f"sample_{index:06d}"


def validate_sequence(sequence: str, allowed_residues: set[str], source: str) -> None:
    if not sequence:
        raise ValueError(f"{source}: sequence is empty")
    invalid = sorted(set(sequence) - allowed_residues)
    if invalid:
        residues = ", ".join(invalid)
        raise ValueError(f"{source}: unsupported residue character(s): {residues}")


def convert_fasta_to_jsonl(
    fasta_path: Path,
    output_path: Path,
    *,
    allowed_residues: set[str],
) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0

    with output_path.open("w", encoding="utf-8") as out:
        for index, record in enumerate(parse_fasta(fasta_path), start=1):
            validate_sequence(
                record.sequence,
                allowed_residues,
                f"{fasta_path}:{record.header}",
            )
            example = {
                "sample_id": sample_id_from_header(record.header, index),
                "text": record.sequence,
                "fasta_header": record.header,
                "source_file": str(fasta_path),
            }
            out.write(json.dumps(example, sort_keys=True) + "\n")
            count += 1

    return count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert protein FASTA records to BLT-compatible JSONL."
    )
    parser.add_argument("fasta", type=Path, help="Input FASTA file")
    parser.add_argument("output", type=Path, help="Output JSONL file")
    parser.add_argument(
        "--allowed-residues",
        default=DEFAULT_ALLOWED_RESIDUES,
        help=(
            "Residue alphabet to allow. Default includes the 20 canonical amino "
            "acids plus B, X, Z, U, and O."
        ),
    )
    args = parser.parse_args()

    count = convert_fasta_to_jsonl(
        args.fasta,
        args.output,
        allowed_residues=set(args.allowed_residues.upper()),
    )
    print(f"Wrote {count} BLT JSONL example(s) to {args.output}")


if __name__ == "__main__":
    main()
