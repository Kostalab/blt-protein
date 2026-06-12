#!/usr/bin/env python
"""Inspect BLT tokenization and simple patching for protein JSONL records.

When BLT's full data dependencies are installed, this uses ArrowFileIterator for
the JSONL read path and Patcher for patch lengths. In a lightweight notebook
environment, it falls back to plain JSONL reading and equivalent static/byte
patch lengths so tokenization can still be inspected.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bytelatent.tokenizers.blt_tokenizer import BltTokenizer


@dataclass(frozen=True)
class JsonlExample:
    sample_id: str
    text: str


def iter_plain_jsonl_examples(path: Path, limit: int):
    with path.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if index >= limit:
                break
            row = json.loads(line)
            yield JsonlExample(sample_id=str(row["sample_id"]), text=row["text"])


def iter_arrow_examples(path: Path, limit: int):
    from bytelatent.data.iterators.arrow_iterator import ArrowFileIterator

    iterator = ArrowFileIterator(
        file_path=str(path),
        worker_id=0,
        num_workers=1,
        preprocess_dir=None,
        entropy_model_name=None,
        arrow_batch_size=100,
        file_format="json",
    )
    for index, example in enumerate(iterator.create_iter()):
        if index >= limit:
            break
        yield example


def iter_examples(path: Path, limit: int, reader: str):
    if reader == "jsonl":
        print("reader:    plain JSONL fallback")
        yield from iter_plain_jsonl_examples(path, limit)
        return

    try:
        iterator = iter_arrow_examples(path, limit)
        first = next(iterator)
    except StopIteration:
        return
    except Exception as error:
        if reader == "arrow":
            raise
        print(f"reader:    plain JSONL fallback ({type(error).__name__}: {error})")
        yield from iter_plain_jsonl_examples(path, limit)
        return

    print("reader:    BLT ArrowFileIterator")
    yield first
    yield from iterator


def fallback_patch_lengths(
    token_count: int,
    *,
    patching_mode: str,
    patch_size: int,
) -> list[int]:
    if patching_mode == "byte":
        return [1] * token_count
    full_patches = token_count // patch_size
    remainder = token_count % patch_size
    patches = [patch_size] * full_patches
    if remainder:
        patches.append(remainder)
    return patches


def patch_lengths_with_blt(
    tokens: list[int],
    *,
    patching_mode: str,
    patch_size: int,
) -> tuple[list[int], str]:
    try:
        import torch

        from bytelatent.data.patcher import PatcherArgs, PatchingModeEnum

        patcher = PatcherArgs(
            patching_mode=PatchingModeEnum(patching_mode),
            patch_size=patch_size,
            patching_device="cpu",
            device="cpu",
        ).build()
        patch_lengths = patcher.patch(
            torch.tensor(tokens, dtype=torch.long).unsqueeze(0),
            include_next_token=False,
        )[0].tolist()
        return [int(length) for length in patch_lengths if int(length) > 0], "BLT Patcher"
    except Exception as error:
        return (
            fallback_patch_lengths(
                len(tokens),
                patching_mode=patching_mode,
                patch_size=patch_size,
            ),
            f"fallback patching ({type(error).__name__}: {error})",
        )


def verify(path: Path, *, limit: int, patching_mode: str, patch_size: int, reader: str):
    tokenizer = BltTokenizer(add_bos=True, add_eos=True)

    for example in iter_examples(path, limit, reader):
        tokens = tokenizer.encode(example.text)
        decoded = tokenizer.decode(tokens)
        patch_lengths, patch_source = patch_lengths_with_blt(
            tokens,
            patching_mode=patching_mode,
            patch_size=patch_size,
        )

        print(f"sample_id: {example.sample_id}")
        print(f"text:      {example.text}")
        print(f"tokens:    {tokens}")
        print(f"decoded:   {decoded!r}")
        print(f"shape:     [1, {len(tokens)}]")
        print(f"patcher:   {patch_source}")
        print(f"patches:   {patch_lengths}  sum={math.fsum(patch_lengths):g}")
        print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify BLT JSONL reading, byte tokenization, and patch lengths."
    )
    parser.add_argument("jsonl", type=Path, help="BLT JSONL file")
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument(
        "--patching-mode",
        choices=["static", "byte"],
        default="static",
        help="Use static for short patch groups or byte for one patch per token.",
    )
    parser.add_argument("--patch-size", type=int, default=4)
    parser.add_argument(
        "--reader",
        choices=["auto", "arrow", "jsonl"],
        default="auto",
        help="Use auto to prefer BLT ArrowFileIterator and fall back to plain JSONL.",
    )
    args = parser.parse_args()

    verify(
        args.jsonl,
        limit=args.limit,
        patching_mode=args.patching_mode,
        patch_size=args.patch_size,
        reader=args.reader,
    )


if __name__ == "__main__":
    main()
