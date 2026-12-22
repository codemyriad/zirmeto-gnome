# SPDX-License-Identifier: GPL-3.0-or-later
"""D130: the Meeting page’s pinned recording strip and dock."""

import logging
import threading

from gi.repository import Gtk, Pango

from . import ux_formats as fmt
from .i18n import number
from .inline_line import InlineLine
from .spectrogram_strip import SpectrogramStrip
from .strings import plural, text

LOG = logging.getLogger(__name__)


class _StopContent(Gtk.Box):
    def __init__(self, initial_label):
        super().__init__(spacing=7, halign=Gtk.Align.CENTER, valign=Gtk.Align.CENTER)
        self.append(
            Gtk.Box(
                width_request=9,
                height_request=9,
                valign=Gtk.Align.CENTER,
                css_classes=["recording-stop-glyph"],
                accessible_role=Gtk.AccessibleRole.PRESENTATION,
            )
        )
        self._label = Gtk.Label(label=initial_label)
        self.append(self._label)

    def get_label(self):
        return self._label.get_label()

    def set_label(self, value):
        self._label.set_label(value)


class RecordingControls(Gtk.Box):
    """Capture-only widgets. The page owns navigation, Find, the title and all transcript state."""

    def __init__(self, page, meeting):
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=8, css_classes=["recording-strip"])
        self.page, self.meeting = page, meeting
        self.window = page.window
        self.app = self.window.get_application()
        self._closed = False
        self._line_signature = None
        self.sources_dialog = None
        self._count = None

        live = Gtk.Box(spacing=12, valign=Gtk.Align.CENTER)
        self.dot = Gtk.Box(
            width_request=9,
            height_request=9,
            valign=Gtk.Align.CENTER,
            margin_start=5,
            css_classes=["recording-dot"],
            accessible_role=Gtk.AccessibleRole.PRESENTATION,
        )
        live.append(self.dot)
        self.timer = Gtk.Label(css_classes=["recording-timer"], xalign=0)
        live.append(self.timer)
        self.meter = SpectrogramStrip(kind="pill", lanes=("me", "others"))
        live.append(self.meter)
        self.sources_button = Gtk.MenuButton(
            label=text("recording.sources"),
            always_show_arrow=True,
            halign=Gtk.Align.END,
            hexpand=True,
            tooltip_text=text("recording.changeWhatIsRecorded"),
            css_classes=["flat"],
        )
        live.append(self.sources_button)
        self.append(live)
        self.lines = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, visible=False)
        self.append(self.lines)

        self.dock = Gtk.Box(
            spacing=12,
            halign=Gtk.Align.CENTER,
            valign=Gtk.Align.END,
            margin_bottom=16,
            css_classes=["meeting-player", "recording-dock"],
        )
        self.stop_content = _StopContent(text("common.stop"))
        self.saving_spinner = Gtk.Spinner(spinning=False, accessible_role=Gtk.AccessibleRole.PRESENTATION)
        self.saving_label = Gtk.Label(label=text("states.badge.saving"))
        self.saving_content = Gtk.Box(spacing=8, halign=Gtk.Align.CENTER, valign=Gtk.Align.CENTER)
        self.saving_content.append(self.saving_spinner)
        self.saving_content.append(self.saving_label)
        self.stop = Gtk.Button(
            child=self.stop_content, css_classes=["zirmeto-record", "recording-stop"], valign=Gtk.Align.CENTER
        )
        self._stop_a11y_label = text("common.stop")
        self.stop.update_property([Gtk.AccessibleProperty.LABEL], [self._stop_a11y_label])
        self.stop.connect("clicked", self._stop)
        self.dock.append(self.stop)

        # D116 (D-1292): Mark a moment, right after Stop; Ctrl+Shift+M does the same.
        mark_content = Gtk.Box(spacing=7, halign=Gtk.Align.CENTER, valign=Gtk.Align.CENTER)
        mark_content.append(
            Gtk.Image(icon_name="bookmark-new-symbolic", accessible_role=Gtk.AccessibleRole.PRESENTATION)
        )
        self.mark_label = Gtk.Label(label=text("moments.markDuringRecording"), visible=not page.narrow)
        mark_content.append(self.mark_label)
        self.count_label = Gtk.Label(css_classes=["recording-mark-count", "numeric"], visible=False)
        mark_content.append(self.count_label)
        self.mark_button = Gtk.Button(
            child=mark_content,
            css_classes=["recording-mark"],
            valign=Gtk.Align.CENTER,
            tooltip_text=text("moments.markDuringRecording"),
        )
        self.mark_button.update_property([Gtk.AccessibleProperty.LABEL], [text("moments.markDuringRecording")])
        self.mark_button.update_property([Gtk.AccessibleProperty.KEY_SHORTCUTS], ["Control+Shift+M"])
        self.mark_button.connect("clicked", lambda *_: self.mark_moment())
        self.dock.append(self.mark_button)

        sources = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, css_classes=["recording-sources"])
        self.mic_row = Gtk.Box(spacing=14, valign=Gtk.Align.CENTER, css_classes=["recording-source"])
        mic_labels = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2, hexpand=True, valign=Gtk.Align.CENTER)
        mic_labels.append(
            Gtk.Label(
                label=text("common.yourMicrophone"),
                css_classes=["recording-source-title"],
                xalign=0,
                wrap=True,
                wrap_mode=Pango.WrapMode.WORD_CHAR,
            )
        )
        self.mic_warning = Gtk.Label(
            label=text("errors.micSilentRow.line"),
            css_classes=["small", "recording-source-warning"],
            xalign=0,
            wrap=True,
            visible=False,
        )
        self.mic_row.append(mic_labels)
        self.mic_level = SpectrogramStrip(kind="row", lanes=("me",))
        self.mic_row.append(self.mic_level)
        self.check = Gtk.Button(
            label=text("errors.micSilentRow.action"),
            valign=Gtk.Align.CENTER,
            halign=Gtk.Align.START,
            visible=False,
            css_classes=["spectro-check"],
        )
        self.check.connect("clicked", self._check_sound)
        # A silent microphone must be noticeable even with Sources closed.
        self.warning = Gtk.Box(spacing=10, css_classes=["mic-silent"], visible=False)
        self.mic_warning.set_hexpand(True)
        self.warning.append(self.mic_warning)
        self.warning.append(self.check)
        self.append(self.warning)
        sources.append(self.mic_row)

        self.source_separator = Gtk.Separator(css_classes=["recording-source-sep"])
        sources.append(self.source_separator)

        others = self.others_row = Gtk.Box(spacing=14, valign=Gtk.Align.CENTER, css_classes=["recording-source"])
        others_labels = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2, hexpand=True, valign=Gtk.Align.CENTER)
        others_labels.append(
            Gtk.Label(
                label=text("common.theOthers"),
                css_classes=["recording-source-title"],
                xalign=0,
                ellipsize=Pango.EllipsizeMode.END,
            )
        )
        self.others_caption = Gtk.Label(css_classes=["small", "dim-label"], xalign=0, wrap=True)
        others_labels.append(self.others_caption)
        others.append(others_labels)
        self.others_level = SpectrogramStrip(kind="row", lanes=("others",))
        others.append(self.others_level)
        sources.append(others)

        self.change_separator = Gtk.Separator(css_classes=["recording-source-sep"])
        sources.append(self.change_separator)

        change_box = Gtk.Box(spacing=8, valign=Gtk.Align.CENTER)
        change_box.append(
            Gtk.Image(
                icon_name="audio-input-microphone-symbolic",
                pixel_size=16,
                accessible_role=Gtk.AccessibleRole.PRESENTATION,
                css_classes=["recording-change-icon"],
            )
        )
        change_box.append(
            Gtk.Label(
                label=text("recording.changeWhatIsRecorded"),
                css_classes=["recording-change-label"],
                xalign=0,
                hexpand=True,
                wrap=True,
            )
        )
        change_box.append(
            Gtk.Image(
                icon_name="go-next-symbolic",
                pixel_size=14,
                accessible_role=Gtk.AccessibleRole.PRESENTATION,
                css_classes=["recording-change-chevron"],
            )
        )
        self.change_sources = Gtk.Button(
            child=change_box,
            hexpand=True,
            css_classes=["flat", "recording-change-row"],
        )
        self.change_sources.update_property([Gtk.AccessibleProperty.LABEL], [text("recording.changeWhatIsRecorded")])
        self.change_sources.connect("clicked", self._change_sources)
        sources.append(self.change_sources)
        self.sources_button.set_popover(Gtk.Popover(child=sources, halign=Gtk.Align.END))
        self.set_narrow(page.narrow)
        self.update_status()

    def set_narrow(self, narrow):
        self.mark_label.set_visible(not narrow)
        for row in (self.mic_row, self.others_row):
            row.set_orientation(Gtk.Orientation.VERTICAL if narrow else Gtk.Orientation.HORIZONTAL)
            row.set_spacing(6 if narrow else 14)

    def set_count(self, count):
        if self._count == count:
            return
        self._count = count
        self.count_label.set_label(str(number(count)))
        self.count_label.set_visible(count > 0)
        self.mark_button.update_property(
            [Gtk.AccessibleProperty.DESCRIPTION], [plural("moments.card.heading", count, count=count)]
        )

    def _stop(self, *_):
        self.page.title_editor.flush_edits()
        self.window.stop_meeting(self.meeting)

    def mark_moment(self):
        if self._closed or not self.mark_button.get_sensitive():
            return False
        from .moments import position_for

        at_ms = position_for("recording", recording_ms=self.app.comfort.elapsed(self.meeting))
        return self.page.mark_moment(at_ms, source="recording")

    def _change_sources(self, *_):
        from .what_is_recorded import WhatIsRecorded

        self.sources_button.popdown()
        if self.sources_dialog is None or self.sources_dialog.closed:
            self.sources_dialog = WhatIsRecorded(self)
        self.sources_dialog.present(self.window)

    def _check_sound(self, *_):
        # The desktop owns its sound preferences. No change to devices by Zirmeto.
        # On a worker: the launch, through the Flatpak host bridge in the sandbox, waits for an early exit.
        def work():
            from . import desktop_settings

            try:
                desktop_settings.open_panel("sound")
            except Exception as error:
                LOG.warning("Could not open desktop sound settings: %s", error)

        threading.Thread(target=work, name="ct-open-sound", daemon=True).start()

    def update(self, meeting):
        self.meeting = meeting
        if self.sources_dialog is not None:
            self.sources_dialog.update(meeting)
        self.update_status()

    def contains_focus(self):
        # GTK can still report focus on the hidden Check sound button until the next frame.
        focus = self.window.get_focus()
        if focus is None or not focus.get_mapped():
            return False
        # The dock is a separate overlay, outside the status strip.
        return self.page._focus_in(self) or self.page._focus_in(self.dock)

    def update_status(self):
        status = self.app.comfort.status(self.meeting)
        sources = self.app.comfort.sources(self.meeting)
        self.timer.set_label(fmt.live_big(self.app.comfort.elapsed(self.meeting)))
        from pathlib import Path

        from .capture_guard import browser_stopping, recorder_stopping
        from .library import meeting_id

        stopping = browser_stopping(self.app)
        stopping_ids = {
            identifier for entry in stopping if isinstance(entry, str) and (identifier := meeting_id(Path(entry)))
        }
        local_native = self.app.comfort._native_for(self.meeting)
        is_stopping = (
            self.meeting.lifecycle == "saving"
            or recorder_stopping(local_native)
            or None in stopping
            or str(self.meeting.directory) in stopping
            or self.meeting.id in stopping_ids
        )
        stop_label = text("states.badge.saving" if is_stopping else "common.stop")
        self.stop_content.set_label(stop_label)
        self.saving_label.set_label(stop_label)
        self.saving_spinner.set_spinning(is_stopping)
        target_child = self.saving_content if is_stopping else self.stop_content
        if self.stop.get_child() is not target_child:
            self.stop.set_child(target_child)
        if getattr(self, "_stop_a11y_label", None) != stop_label:
            # Each update_property is an AT-SPI change, even with the same label (D-1437).
            self._stop_a11y_label = stop_label
            self.stop.update_property([Gtk.AccessibleProperty.LABEL], [stop_label])
        (self.dot.add_css_class if is_stopping else self.dot.remove_css_class)("saving")
        can_act = self.meeting.lifecycle == "recording" and not is_stopping
        had_focus = self.contains_focus()
        self.stop.set_sensitive(can_act)
        self.page.rename_button.set_sensitive(can_act and self.meeting.metadata_editable)
        self.mark_button.set_sensitive(can_act and self.meeting.metadata_editable)
        self.change_sources.set_sensitive(can_act and str(self.meeting.directory) not in self.app._source_changes)
        self.mic_row.set_visible(sources.me)
        self.others_row.set_visible(sources.others)
        self.source_separator.set_visible(sources.me and sources.others)
        self.change_separator.set_visible(sources.me or sources.others)
        silent = sources.me and status["silent"]
        self.warning.set_visible(silent)
        self.window.bind_spectrogram(self.meter, self.meeting, silent=silent, stopping=is_stopping)
        self.mic_warning.set_visible(silent)
        self.check.set_visible(silent)
        for bar, level in zip((self.mic_level, self.others_level), status["levels"], strict=True):
            bar.set_fraction(level)
            self.window.bind_spectrogram(bar, self.meeting, silent=silent, stopping=is_stopping)
        browser = sources.source == "browser"
        self.others_caption.set_label(
            text("recording.others.browserVoices", n=status["voices"]) if browser else text("recordFirst.sound.title")
        )
        refused = tuple(tuple(sorted(line.items())) for line in self.window._refusal_lines(self.meeting))
        signature = (
            status["line"],
            status["minutes"],
            sources.fallback,
            status.get("output_muted", False),
            status.get("source_problem", False),
            refused,
        )
        if signature != self._line_signature:
            self._line_signature = signature
            while child := self.lines.get_first_child():
                self.lines.remove(child)
            self.lines.set_visible(bool(signature[0] or signature[2] or signature[3] or signature[4] or refused))
            if signature[0]:
                self.lines.append(InlineLine(signature[0], n=signature[1]))
            if signature[3]:
                self.lines.append(InlineLine("recording.systemMuted"))
            if signature[4]:
                self.lines.append(InlineLine("recording.sourceProblem"))
            # One line per refused side (R79 §3); the fallback line as before.
            self.window.append_refusal_lines(self.lines, refused, signature[2], self.meeting)
        if had_focus and not self.contains_focus():
            self.page._focus_reading_surface()

    def close(self):
        self._closed = True
        self.sources_button.popdown()
        if self.sources_dialog is not None and not self.sources_dialog.closed:
            self.sources_dialog.force_close()
        for picture in (self.meter, self.mic_level, self.others_level):
            self.window.spectrograms.remove(picture)
