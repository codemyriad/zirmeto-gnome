# Optional speaker diarization (D24)

Tell speakers apart uses `nemotron-3-diarization-int8`, downloaded only on an
explicit request in Settings → Transcription → Speakers. The registry is
`src/zirmeto/models.json`. Both the manifest and the compressed and raw
files must match its pins. The model's licence is **OpenMDW-1.1**; the actual dist
notice is retained with the revision. The weights are not included in a package.

The existing pinned sherpa runtime must pass a separate child-process capability
check before the row shows On. The feature does not load a native library, NumPy,
or ONNX Runtime in the GTK process. A Whistle-only build remains usable without
sherpa or these optional weights. Removing the model leaves existing transcripts
and speaker names intact.

For new write-down jobs, both speech engines run diarization after recognition
in their speech child. The configuration is zero-initialized except for the
Nemotron model path, CPU provider, thread count and minimum on/off durations of
0.3/0.5 seconds. A new session for a finished recording uses up to four CPU
threads, capped by the available physical cores and the recognition worker's
CPU budget. A session opened during recording has two threads. It is kept when
at most 2 minutes are left to read after Stop (see "Speakers found while
recording"); otherwise the model is loaded again. With 4 or 5 usable CPUs it has
the final threads from the start and need not be loaded again. There is no extra
VAD or clustering stage. The existing compiled ABI test checks the C layouts
against the pinned header.

D11 groups are preserved. System sound, browser mixed-audio sources, locally
transcribed received audio and a sole microphone group are eligible. A browser remote group is eligible only when it is the sole remote group and
none of its tracks carries a participant name or DOM label. Silent remote groups
count toward this limit. Live staging and warming follow the same rule. Audio uses the shared downmix/FIR and s16 to
float32 conversion; spans are summed on the meeting clock, with silent gaps.
An unnamed disk-backed scratch file is mapped by the child rather than decoding
an entire long meeting into RAM or `/tmp`. Inputs shorter than 0.2 seconds do not
construct or call the model.

G14: the voice step also keeps at most one group's scratch file, 64 KB per second
of meeting, whatever the number of sources or spans. It rejoins each group to pick
windows. When the open file holds all the chosen windows, the worker reads them
there. This is common with a single imported recording or a call where only
system sound needs voice matching. Otherwise it closes that file and rebuilds
each needed group in order, rejecting any change in its fingerprint between
reads. A print's audio, at most 45 s
of float32 (2.9 MB), is embedded and freed as soon as all its windows are read.
Only a speaker merged across groups keeps its own audio until its last group;
prints are still sent in their original order, each finished one waiting as a
512-value vector. The voice pass checks for live recordings when it starts, not
when writing down started.

Before every scratch file, diarization and the voice step require free space for
that file plus a 1 GiB floor. When the app has a recording running on the same
volume as the job starts, the recorder's reserve, max(1 GiB, 2 %), applies
instead. A recording that starts mid-job is covered only by the floor and by the
recorder's own low-disk handling; that gap is accepted. Without the space nothing
is written and the transcript is kept:

- Diarization: that group keeps D11. When no group could be separated and every
  skip was for disk space (groups shorter than 0.2 s aside), `speakerSeparation`
  records `skipped` with reason `lowDisk` (D56); when other groups were separated
  it is `partial`, with reason `lowDisk` unless a group also failed for another
  reason (`processingFailed`). The numbers go to the app log.
- Voice step: the whole step fails, as a full disk did before, so saved voices,
  matches and rejections stay as they were. The numbers go to the app log; the
  file records nothing (D56).

D56: tracks with fewer than 32 non-zero 32 ms frames (see `docs/transcription.md`,
Silent tracks) are left out of every group's rejoin, in diarization and in the
voice step; a voice job outside the writing-down takes them from meeting.json.
Eligibility is still decided on every track, so a silent remote never
makes the microphone the only group. A group of only silent tracks is absent;
when no eligible group is left, `speakerSeparation` is `skipped`,
`notApplicable`.

The pure word assignment follows the shared S-11 vectors. Stable IDs use the
original group followed by `~n`; display numbering follows speaking word order.
If fewer than two voices receive words, the D11 speaker is retained. A model
error keeps the recognised words. A child crash after the recognition-complete
marker also finishes with D11 speakers instead of failing that transcript.

After sending that marker and before separating speakers, a single-job
Parakeet worker releases its recognizer. A Cohere worker does the same when
only voice matching can follow. Both keep prepared audio and any speaker
model warmed during recording. A Cohere worker that can take another speech
job keeps its recognizer, as does the persistent Whistle worker.

`speaker-turns.json` is atomic app-owned cache data and is not exported. Its
optional per-group `inputSHA256` is the hash of rejoined float32 PCM. A retry can
reuse turns only when the model, parameters, duration and actual input hash
match. Words are reassigned once after recognition, with their text, timing and
other fields preserved.

A `<group>~n` id is only a rank of first turns, so a name is tied to the input
that produced it (G12). Each diarized speaker entry in `meeting.json` carries
`voiceSource: {inputSHA256, turnsSHA256}`: the group's input hash and the
SHA-256 of the group's usable turns as canonical JSON `[startMs, endMs,
ordinal]` rows in turn order. On a rerun, a typed, recognised or cleared name
stays on its id only when the stamp is equal, as it is for reused turns.
Otherwise the entry becomes unnamed with the new stamp, as does any other
`<group>~*` entry of a re-diarized group, and merges from or into those ids are
removed in the same write. A dropped name is only logged (`voiceNameReset`).
Entries without a stamp count as different; D11 ids such as `me`, `others` and
`track-<id>` are unchanged. Renames and merges keep the stamp. The private voice
cache carries a confirmed match, its print and rejections only for an equal
stamp. Remember, preparation checks and Merge/Undo or background recomputation
treat a cached print whose stamp differs from the same id in `meeting.json` as
absent, and recomputed prints take their stamp from `meeting.json`. Voice
preparation labels saved ids from turns only for an equal stamp. The field name and shape are provisional until coordinator decision R74.

## Verification

Run `pytest` for the shared 22 assignment/group/rejoin cases, cache invalidation,
model lifecycle, actual child-crash salvage and compiled C layouts. Run Ruff on
`src tests build-aux`; vendored conformance scripts retain their upstream bytes.

The offline workflow prepares the pinned model through the real D4 store and
rebuilds the natural two-reader LibriSpeech input from immutable hashes. It runs
`tests/diarization/run.sh` against installed modules with both Whistle and
Parakeet. The container has no network, a read-only root, two CPUs and 2 GiB RAM.
The shared checker requires two voices, at least 98% frozen-word agreement and
turn boundaries within 160 ms. It also checks cache reuse and the production
queue, including keeping a typed speaker name and capture bytes on retry.
`live_probe.py` checks live labels with the real model: a reader who returns after
more than a whole window of someone else keeps the same number.

`tests/ui/diarization-models.py`, through `build-aux/ux-screenshot.sh`, drives the
real model store against tiny loopback fixture weights. Only its native
capability check is injected. Both light and dark modes cover Download, Cancel,
failed transfer, Try again, On and Remove. The settings-transcription board shows
On using the existing screenshot fixture mechanism; it never downloads weights.

## Live speakers while recording (D118, D-1368)

"Transcript so far" names who speaks while a meeting records (HARMONY §3.1):

- **Tier 1, no model:** each line is labelled from its capture track as it
  arrives: the microphone is "You" (`live.speaker.you`), a Browser Companion
  participant track carries the name the call showed (`labelSource: "dom"`),
  and system or other unseparated remote audio is "Others"
  (`live.speaker.others`).
- **Tier 2, mixed audio:** when the Speakers model is enabled, the follow child
  also keeps the newest 28 s of the one mixed track D24 would diarize (system
  audio, a shared tab, or a sole room microphone; never a named participant
  track) in memory, and every 14 s of new audio, once recognition has caught
  up, runs the warm D24 model. With a runtime that offers speaker memory, the
  model keeps its speaker numbers for the whole track. It runs at least every
  12.5 s on the audio since the memory was last saved, and the memory is saved
  only in steps of 24 s: saved after shorter pieces, one person could get a
  second number. A whole step also reads 3.2 s ahead; the memory forgets that
  part and the next step reads it again. For this the child keeps the newest
  40 s. It drops the memory when the track restarts. Without those calls the model reads the whole window
  afresh, and window speakers are tied to stable live ids by their overlap with
  the previous window, so someone who returns after a longer silence gets a new
  number. Lines read "Speaker 1", "Speaker 2", …. When saved voices exist, one CAM++ print is
  taken per live speaker once it has 4 s of clean speech; the app matches it
  against the voice store and, on an automatic match only, the speaker's lines
  read the saved name in place. The chip has a fixed width, so relabelling
  never moves the transcript.

`live_resources.LiveTranscriptionGate` sheds live work strictly top-down as the
computer gets busy: voice prints (below 4 free CPUs or 1.75 GiB available),
then speakers (3 CPUs, 1.25 GiB), then recognition (2 CPUs, 768 MiB); capture
is never touched. Each rung resumes only after the one below it, with its own
hysteresis. Live voice prints need at least 6 usable CPUs and live speakers at
least 4. With 4 or 5, speakers start at 3.25 free CPUs instead of 4, and are shed
below 2.5 instead of 3: on 4 CPUs they start when everything but the speech child
uses at most 0.75 CPU. See "With 4 or 5 usable CPUs" below.

Starting live recognition needs 3 free CPUs and 1,536 MiB available when
memory can be measured. A pause needs two good samples to resume. After a
CPU-only pause the speech model is still loaded. If the same worker stays
present and at least 1,280 MiB remained available during the two busy samples
and the pause, it can resume with as much memory as the higher of those two
samples, up to the normal 1,536 MiB. A memory pause always uses the normal
reserve. The CPU and speaker thresholds stay the same.

At Stop, the live ASR cache (`zirmeto.recognition-cache.v2`) is reused as
before. The windowed live speakers are not batch-equivalent to D24's
whole-group pass (`live_speakers.batch_equivalent`), so their labels are never
published. The warm model and the staged group audio are handed to the final
speaker step.

## Speakers found while recording

The whole steps of 24 s described above also serve the finished transcript
(`followed_speakers.py`). They read the staged group audio on disk, from its
start and without gaps, and their turns and speaker memory stay with that staged
file. After Stop the model reads only the rest, normally less than one step and
its look-ahead. When speakers were shed for longer than the live buffer holds,
the live labels go on at the newest audio with their own memory, and the missed
steps are read from the staged file when nothing else is due. After each such
step the child rests for as long as the step took, until the recording has ended
and is recognised. Until the missed steps are done, the new audio is read twice.
Then the live labels go on from the staged steps, and one pass serves both
again. Speaker numbers are matched to the live ids by the overlap of all turns so
far, so people keep their live number. While the latest whole step took more
than 2 s, nothing is caught up, because Stop waits 3 s for the child.
What is still missing at Stop is read after it, and the time left counts only
that part.

The model itself joins turns of one speaker with at most 0.5 s between them and
drops turns shorter than 0.3 s in every call. A turn that crosses the end of a
step therefore keeps up to 0.3 s of the look-ahead, which the next call could
drop. Then the same two rules are applied over all steps. The result is close to
one whole pass, not equal to it.

The whole pass still runs over the complete audio when:

- nothing was found while recording: received and imported audio, a retry in a
  new child, speakers off or shed throughout, a computer below the limits above,
  a runtime without speaker memory, or a recording shorter than one step;
- the staged audio was dropped, or does not match the finished recording:
  changed audio, clock or microphone and system choices, another source in the
  group, or low disk space;
- the meeting has more than one eligible group;
- a speaker model call failed, during the recording or after it, the memory had
  an unexpected form, or the turns are not valid. After a failure at Stop the
  model is loaded again for the whole pass.

`speaker-turns.json` marks a group found this way with `"method": "followed"`.
Groups without that key come from one whole pass. A retry with the same audio
reuses either.

### With 4 or 5 usable CPUs

Only the whole steps run, without the calls for the live labels in between, so a
line can show its live speaker up to about half a minute later. On four Arm cores
two threads read 501 s in 18.2 s (see "Four usable CPUs" in
`recognition-threads.md`): about 1 s for a whole step, or 0.08 CPU on average. By
the same measure, the calls in between would add about 0.04 CPU.

- Every step is the next one of the staged file, so all of them count after Stop.
  When speakers start late or were shed for longer than the live buffer holds, the
  missed steps come first, with rests of three step times. The live labels go on
  after them. Without a staged file no step runs.
- The model is loaded when the first whole step is due, so a recording shorter
  than that never loads it early. A runtime without speaker memory is not used.
- Recognition waits while a step runs, and goes first after it. When two steps in
  a row take more than 2 s, missed ones included, live speakers end for this
  recording, and what the steps found still counts. The model stays loaded, because Stop needs it.
- While speakers are shed or have ended and less than 1.25 GiB is available, the
  model is closed. It is loaded again for the next step, or once the recording has
  ended. How much memory it uses has not been measured on a small computer.
- A step or a model load cannot be interrupted. When speakers were on during the
  recording, Stop therefore waits up to 7 s for the child instead of 3 s. It
  answers as soon as the call ends, and the call's result is used after Stop. From
  5 s after the earliest time at which Stop can have asked, the child starts
  nothing new and leaves the remaining words to the normal transcription. A child
  that does not answer in time is killed: the recognised words are on disk, but
  the loaded models, the staged audio and the speakers found so far are lost.
