# Recording on the Meeting page and with Zirmeto hidden

Opening the active Library row, clicking the timer or starting native capture
opens the same `MeetingPage` used for transcription and playback (D130).
`RecordingControls` provides the timer, levels and **Sources** menu below the
header. The silent microphone warning stays visible with the menu closed.
**Stop** and **Mark a moment** stay in the bottom dock. While this meeting is
open, the sidebar shows its timer and leaves **Stop** in the dock.

On Stop the page retains its [transcript](exact-transcript.md), scroll position,
Find field and marked moments. A mark with matching speech scrolls to it during
capture. Without matching speech only the remove action is available. When the
player is available, a mark seeks to its timestamp, including during transcription.
Speaker labels are read-only during capture.

Native microphone/system meters use actual GStreamer levels; browser meters
read at most one second of complete PCM per validated active track. Remote
voices are counted from live remote tracks. The microphone warning starts after
20 seconds below -55 dBFS; Check opens GNOME sound settings. A source becoming
silent between observations is covered by the recent one-second sound window.
A Browser-only window can supply controller paths even without a Library window;
models are scanned off GTK and refreshed when tracks join or end. Capture
liveness always comes from the controller, never file age.

GNOME's GlobalShortcuts portal owns the Ctrl+Alt+R registration and desktop
permission. The shortcut toggles capture; an accepted first-run preference lets
it start without presenting a hidden window. Session/request cleanup and denial
are handled. Native and browser capture inhibit suspend while active. Hidden
capture updates one GNotification each second with Stop and Open Zirmeto; later
updates use low priority. The browser notification uses the shared catalog body.
Until the coordinator publishes native-specific body copy (R16), native capture
shows its actual title rather than claiming it records a browser.

Disk space keeps max(1 GiB, 2% capacity) in reserve. Estimated minutes use active
PCM byte rates. Below 30 minutes there is a line and one warning, without a
recovery button; a below-10-minute start is allowed and immediately warned.
Reaching reserve stops and keeps the capture, and the affected saved Meeting
retains the stopped line. Browser stop is scoped by capture path, works even
when meeting inventory is absent, and requires the broker's stopped state before
starting writing down. This changes app/broker IPC only, not the extension or
shared browser protocol.

Run the relevant checks in the private harnesses.

```sh
ZIRMETO_TEST_BUILD="$PWD/_build-shot" build-aux/ux-screenshot.sh tests/ui/recording.py /tmp/recording.png
ZIRMETO_TEST_BUILD="$PWD/_build-shot" build-aux/ux-screenshot.sh tests/ui/meeting.py /tmp/meeting.png
ZIRMETO_TEST_BUILD="$PWD/_build-shot" build-aux/ux-screenshot.sh tests/ui/moments.py /tmp/moments.png
tests/recording/run.sh /usr/bin/python3 tests/recording/comfort.py --build _build-shot
ZIRMETO_TEST_BUILD="$PWD/_build-shot" tests/recording/run.sh node tests/recording/app-control.mjs
build-aux/ux-boards.sh _install-shot/bin/zirmeto /tmp/ux-boards
```

The recording test exercises portal wire requests (including immediate responses,
denial, activation and cleanup), actual GNotification payloads/actions, title
edits, a 10,000-segment live transcript, silent/disk UI, and browser-only hidden
capture with a newly joined track. The Meeting test follows a Find result from
capture through publication. The moments test checks previews, removal and the
switch from scrolling to seeking. The Pulse test uses private sound, keyboard
events, portal activation and notification actions. It checks the disk warning,
low-space start, reserve stop and the final keystroke surviving quit. It allows a fresh
window after hidden capture completion. The extension proof retains real
Chromium/app Record/Stop, automatic recording, notification Stop and saved WAVs.

All displays, session buses, HOME/XDG state and Pulse servers are private. The
harness never targets the user's Wayland desktop, browser profile, audio device
or sound-settings window. The board fixture derives four remote tracks with an
audible tail and a silent microphone, without changing shared fixture bytes or
expected outputs. The artifact contains light/dark 1120x720 recording.png and
notification.json. Native-only wording and actual Shell notification chrome are
explicit platform/catalog limits, not screenshots of fake Shell widgets.

Background completion retires only windows hidden by Keep recording. Reopening
Zirmeto removes the other hidden windows, while an active legacy recorder window
stays owned until its recording finishes. A background Stop persists any saved
meeting's writing-down intent before removing the final window; the normal queue
keeps its own application holds until it finishes. This path does not call the
explicit Quit cancellation path. Stop and save only begins that cancellation
after capture finalization and the resumable intent checkpoint succeed. A native
error followed by a finalized recording is saved, while a preparation/legacy
failure without a finished signal keeps the window visible for diagnosis.

The private-Xvfb process-exit probe covers native and simulated browser hidden
completion with a delayed writing-down job, Keep recording with two windows,
reopening two hidden windows, and interrupted native finalization. The browser
stop unit cases cover a concurrent completed stop and an already-running save.

The application serializes title and marked-moment edits on the same worker.
The inline title editor debounces changes during capture and flushes pending
text before Stop. The application retains the draft until a scan confirms the
edit, so reopening the page or receiving an older snapshot preserves the title.
The entry and writer enforce the schema's 500-character limit and preserve
existing notes in `meeting.json`. Text focus keeps spaces and arrow keys in the
editor and disables the `Ctrl+Shift+M` shortcut.

Missing desktop sound settings are caught as a launch diagnostic. Native capture
notifications also work when the Library window is absent. During capture,
Space cannot play a previously selected meeting. Export follows the displayed
meeting state and browser Stop buttons are disabled while a save is pending.
The default native capture path was already canonicalized by #35; a regression
asserts this under a symlinked Library.
When the only visible window is a legacy player, it cannot take over browser
polling from a hidden Library/Browser window. The hidden observer stays owned
until capture saves, then the same saved-intent checkpoint runs before that
window closes. A new capture started during the asynchronous checkpoint keeps
its observer/windows. The process probe covers a browser-only hidden Library
with a visible legacy player and verifies completed writing-down before exit.

A source which has never delivered PCM must not block Quit in PulseAudio's
first-buffer preroll. Native Stop classifies sources on its IO worker, retires
only empty branches, then drains the healthy branches normally with EOS before
closing their WAVs. No capture-selection or timing/bleed threshold changes are
needed. The existing ten-second finalization watchdog remains for other errors.

`tests/recording/no-frames.py --build BUILD` runs through the isolated recording
harness. It creates a private PipeWire server with hardware discovery disabled,
a driverless microphone and a healthy system tone. The real GTK Quit action and
Stop-and-keep confirmation must close the windows within three seconds, finalize
every WAV, retain the captured system PCM byte for byte and record `appQuit`.
Its process deadline stays armed through interpreter shutdown to catch a stuck
IO worker. Evidence includes the frame counts, elapsed time, callbacks and
thread dumps. Run it with `tests/recording/run.sh`; no desktop audio is used.
