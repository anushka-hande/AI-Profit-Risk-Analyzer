"""Step 1 of the mapper: read a text export safely (MAPPING.md §4, step 1).

Works on a binary file object, never a path: uploads live in the database (D-20).
Every cell stays text. The normalisers decide later what a value means.
"""
import codecs
import csv
import re
from collections import Counter
from typing import NamedTuple

import pandas as pd

DELIMITERS = (",", ";", "\t", "|")
HEAD_BYTES = 65_536
# How many rows at the top are looked at to find the delimiter and the header.
SAMPLE_ROWS = 30
NUMBER = re.compile(r"[-+₹$.,%\d\s]+")


class TextLayout(NamedTuple):
    encoding: str
    delimiter: str
    header_row: int  # rows above it (titles, blank lines) are skipped


def detect_layout(source) -> TextLayout:
    """Work out how to read a file. Looks at the first 64 KB, except for the encoding, then rewinds."""
    head = source.read(HEAD_BYTES)
    encoding = detect_encoding(head, source)
    source.seek(0)
    # final=False: the sample may end halfway through a character.
    text = codecs.getincrementaldecoder(encoding)().decode(head, final=False)
    lines = text.splitlines()[:SAMPLE_ROWS + 1]
    if not text.endswith(("\n", "\r")):
        lines = lines[:-1]  # the last line was cut off by the sample
    delimiter = detect_delimiter(lines)
    return TextLayout(encoding, delimiter, find_header_row(list(csv.reader(lines, delimiter=delimiter))))


def detect_encoding(head: bytes, rest) -> str:
    if head.startswith(codecs.BOM_UTF8):
        return "utf-8-sig"
    # Excel's "Unicode text" export. Checked before cp1252, which would decode it into garbage.
    if head.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return "utf-16"
    # An Excel CSV can be plain English for thousands of rows before its first Windows-only
    # byte, so the whole file must decode as UTF-8, not just the top.
    decoder = codecs.getincrementaldecoder("utf-8")()
    try:
        decoder.decode(head)
        for block in iter(lambda: rest.read(1 << 20), b""):
            decoder.decode(block)
        decoder.decode(b"", final=True)
        return "utf-8"
    except UnicodeDecodeError:
        return "cp1252"


def detect_delimiter(lines) -> str:
    """The delimiter that splits the most rows into the same number of columns (quotes respected)."""
    def score(delimiter):
        widths = Counter(len(row) for row in csv.reader(lines, delimiter=delimiter) if row)
        if not widths:
            return (0, 0)
        width, rows = widths.most_common(1)[0]
        return (rows if width > 1 else 0, width)
    return max(DELIMITERS, key=score)


def find_header_row(rows) -> int:
    """The first row about as wide as the data and mostly words. A one-cell title row fails the width test."""
    widths = Counter(len(row) for row in rows if row)
    if not widths:
        raise ValueError("The file has no rows")
    data_width = widths.most_common(1)[0][0]
    for index, row in enumerate(rows):
        cells = [cell.strip() for cell in row if cell.strip()]
        words = [cell for cell in cells if not NUMBER.fullmatch(cell)]
        if len(cells) >= 0.8 * data_width and len(words) > len(cells) / 2:
            return index
    return 0


def read_chunks(source, layout: TextLayout, chunk_rows=50_000):
    """Yield the file as DataFrames of text, chunk_rows rows at a time, to stay inside 512 MB."""
    with pd.read_csv(source, sep=layout.delimiter, encoding=layout.encoding, skiprows=layout.header_row,
                     dtype=str, keep_default_na=False, chunksize=chunk_rows) as reader:
        yield from reader
