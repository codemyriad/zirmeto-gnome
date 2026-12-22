"""Verify direct loading of locally compiled stages against the warm TPU run."""

import sys
from pathlib import Path
from statistics import median

from compare import load


def times(rows):
    return [sum(r[k] for k in ("mel_ms", "encode_ms", "decode_ms")) for r in rows]


if __name__ == "__main__":
    names = Path(sys.argv[1]).read_text().splitlines()
    ref = load(sys.argv[2], "prime", names, warm=False)
    for file in sys.argv[3:]:
        rows = load(file, "prime", names, warm=False)
        if any((a["text"], a["words"]) != (b["text"], b["words"])
               for a, b in zip(ref, rows, strict=True)):
            raise ValueError(f"Compiled graph result mismatch in {file}")
        first, *warm = times(rows)
        print(file, "first clip ms", round(first, 1), "warm median ms", round(median(warm), 1))
