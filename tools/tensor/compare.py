"""Compare paired CLI runs without printing transcripts."""

import json
import sys
from pathlib import Path
from statistics import median


def load(file, mode, names, *, warm=True):
    log = Path(file).read_text()
    rows = [json.loads(line[line.index('{"file":'):])
            for line in log.splitlines() if '{"file":' in line]
    if [r["file"] for r in rows] != names or any("error" in r for r in rows):
        raise ValueError(f"Incomplete or unpaired batch in {file}")
    if mode != "cpu":
        head = "CPU" if mode == "dense" else "TPU"
        stages = 25 if "TPU ready, 25 stages" in log else 26
        if (f"TPU ready, {stages} stages, boundary={head}" not in log
                or log.count(f"{stages} stages, heads 1") != len(rows)
                or "Pixel CPU fallback" in log):
            raise ValueError(f"Unconfirmed acceleration in {file}")
    elif "Pixel TPU:" in log:
        raise ValueError("Unexpected TPU control")
    return rows[1:] if warm else rows


def compare(ref, rows):
    pairs = [(a, b) for a, b in zip(ref, rows, strict=True) if a["text"] == b["text"]]
    shifts = []
    for a, b in pairs:
        for x, y in zip(a["words"], b["words"], strict=True):
            if x[0] != y[0]:
                raise ValueError("Different tokenization")
            shifts.append(max(abs(x[i] - y[i]) for i in (1, 2)))
    return len(pairs), len(rows), sum(s > 0 for s in shifts), len(shifts), max(shifts, default=None)


if __name__ == "__main__":
    names = Path(sys.argv[1]).read_text().splitlines()
    runs = {}
    for mode, file in zip(("cpu", "dense", "compact", "prime"), sys.argv[2:], strict=True):
        rows = runs[mode] = load(file, mode, names)
        total = [sum(r[k] for k in ("mel_ms", "encode_ms", "decode_ms")) for r in rows]
        print(mode, "warm median ms", round(median(total), 1),
              "encoder ms", round(median(r["encode_ms"] for r in rows), 1))
    for mode in ("cpu", "dense"):
        print(mode, "vs compact (text matches, inputs, shifted words, words, max ms)",
              compare(runs[mode], runs["compact"]))
    if any((a["text"], a["words"]) != (b["text"], b["words"])
           for a, b in zip(runs["compact"], runs["prime"], strict=True)):
        raise ValueError("Core selection changed the transcript or word timing")
