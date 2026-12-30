# First-minute native audio replay (D-1581)

Run from the checkout with the Python test dependencies. Add `--trace` to print
each track poll and stage event after its JSON summary.

```sh
python3 tests/native_clock_replay.py
pytest -q tests/test_native_clock_replay.py
```

The replay writes a temporary mono 48 kHz native session. A tone from 350 to
2150 ms of each four-second interval drives the test energy detector. Each
100 ms packet advances the simulated host stamp by 100.01 ms (+100 ppm).
The capture keeps one permanent clock point per ten seconds of audio (one per
minute after eight hours). The writer checkpoints once per input second. Model
calls use the same deterministic Whistle stand-in and cost 40 simulated ms each. File reads,
FIR, gate and callback dispatch cost zero simulated ms. The callback is
`SessionFollower.on_segment`. Screen latency and real inference time are unmeasured.

## First phrase

| Stage (simulated ms) | No anchors | Normal anchors | Disposable |
| --- | ---: | ---: | ---: |
| First committed frames | 1000 | 1000 | 1000 |
| First readable input | 1000 | 11000 | 1000 |
| Gate closes, decode starts | 3000 | 11000 | 3000 |
| Decode ends | 3040 | 11040 | 3040 |
| Verified callback | 3040 | 11040 | none |

The empty poll at zero has no committed frames. At second 10 the normal
follower has 480,000 frames and a safe end of zero. At second 11 the
newest observation has moved past the ten-second knot and the safe end reaches
480,047 timeline frames. The first phrase spans [1024, 44544) at 16 kHz
in all three reads. The **8 s difference** precedes decoding. In the
unanchored busy control a 250 ms queue delay moves decode start to 3250 ms
and the callback to 3290 ms. Quiet input advances without a gate close.

## Cost and Stop checks

| Case | Verified entries before Stop | Extra decodes | PCM hash misses | Final segments |
| --- | ---: | ---: | ---: | ---: |
| 66 s drift | 15 | 13 | 13 | 17 |
| 5 s drift | 0 | 1 | 1 | 2 |
| Drift with deterministic jitter | 0 | 2 | 2 | 2 |
| Physical rotation every 1.5 s | 2 | 0 | 0 | 2 |
| Ownership cut back to 900 ms | 0 | 1 | 1 | 1 |
| Stop during speech | 0 | 0 | 0 | 1 |
| 45 s with 1.5 ms stamp noise | 10 | 9 | 9 | 12 |
| 45 s with one 210 ms clock correction | 10 | 10 | 10 | 12 |
| 90 s with one 500 ms loss | 20 | 20 | 20 | 23 |
| 45 s with a 210 ms loss 10 s before Stop | 7 | 9 | 9 | 12 |
| 79 s, new file at 40 s | 17 | 8 | 8 | 20 |
| The same with a 210 ms loss at 35 s | 17 | 8 | 8 | 20 |

With noisy stamps at most ten seconds of committed audio are unread at any poll.
A loss under 1 s stays in the stamps, and the map's 1 % speed limit spreads it
over at least 100 times its length: 21 s for 210 ms, 90 s for 900 ms. The reader
waits for that line once, to the next kept point: 30 s of unread audio in the
210 ms case, 60 s in the 500 ms case. Audio next to a loss can be misplaced by
almost its whole length.

When a file ends before such a line fits, the capture removes the last few kept
points (at most 200 s back, never the first), so the end is at its host time.
If the live reader had used one of them it drops its prefix and staged speaker
audio, and the read after Stop starts again. Only finished words whose audio is
unchanged are reused.

A full WAV file ends the same way while the recording goes on. The live reader
then continues from the same session time with the new map. It leaves out samples
that it has already used, so no words come twice: at most the length of the loss
is silent there. Lines already shown keep their place, and live speakers go on.
This happens at most once per file. Any other change to used points still stops
live reading of the track until Stop.

If a word is being spoken at that point, the live reader hears its first part,
then silence, then the rest. The live text can then show that word twice, or as
two fragments, until the final transcript replaces it.

Lines shown while recording keep their old times, but the read after Stop places
their words up to about the length of the loss later. A word that ends up just
after its line is not added to the page again.

The experimental read runs only on an idle poll with simulated demand,
capacity and explicit continuous ownership. It rebuilds at most four seconds
of the newest committed source on a nominal grid. Only the newest
silence-closed phrase qualifies. It drops the PCM and raw result, retaining
positions and hashes for comparison. Each miss compares against the verified
phrase in the same four-second interval. Even identical boundaries can
contain different PCM, so none of this work is offered for reuse.

After Stop the replay checks the full masked sample stream by SHA-256,
then compares ordered gate ranges and model input hashes with a sealed cold
`process_tracks` run. A second run with verified prefixes and verified raw
entries must match the cold segments, placed words and language with zero
new model calls. The experiment lives entirely under `tests/`.
