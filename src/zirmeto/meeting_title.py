# SPDX-License-Identifier: GPL-3.0-or-later
"""One inline meeting title. Capture edits are debounced and flushed before Stop."""

import logging

from gi.repository import Gdk, GLib, Gtk

from .meeting_rename import rename_meeting, renames, title_value
from .strings import text

LOG = logging.getLogger(__name__)


class MeetingTitle(Gtk.Stack):
    def __init__(self, page, title_row):
        super().__init__(hhomogeneous=False, vhomogeneous=False)
        self.page = page
        self.window = page.window
        self.app = self.window.get_application()
        self.meeting = None
        self._timer = 0
        self._saving = set()
        self._dirty = self._updating = False
        self.add_named(title_row, "view")
        self.entry = Gtk.Entry(
            placeholder_text=text("library.untitled"),
            max_length=500,
            hexpand=True,
            css_classes=["meeting-title-entry"],
        )
        self.entry.update_property([Gtk.AccessibleProperty.LABEL], [text("meeting.rename.field")])
        self.window.protect_text_input(self.entry)
        self.entry.connect("changed", self._changed)
        self.entry.connect("activate", lambda *_: self.finish())
        focus = Gtk.EventControllerFocus()
        focus.connect("leave", lambda *_: self.finish(refocus=False))
        self.entry.add_controller(focus)
        keys = Gtk.EventControllerKey()
        keys.connect("key-pressed", self._key)
        self.entry.add_controller(keys)
        self.add_named(self.entry, "edit")
        page.rename_button.connect("clicked", lambda *_: self.start())

    def _key(self, _keys, key, *_):
        if key != Gdk.KEY_Escape:
            return False
        self.finish(cancel=True)
        return True

    def start(self):
        if self.page._closed or not self.page.rename_button.get_sensitive():
            return
        self.page.set_scrolled_header(False)
        self.set_visible_child_name("edit")
        self.entry.grab_focus()
        self.entry.select_region(0, -1)

    def finish(self, *, cancel=False, refocus=True):
        if self.get_visible_child_name() != "edit":
            return
        self.set_visible_child_name("view")
        if self.meeting.lifecycle != "saved":
            self.flush_edits()
        elif cancel:
            self.update(self.meeting)
        elif self.window.rename_allowed(self.meeting):
            value = self.entry.get_text()
            if renames(self.meeting, self.meeting.metadata, title_value(value)):
                self.app.hold()
                try:
                    future = self.app.comfort.editor.submit(rename_meeting, self.meeting.directory, value)
                except RuntimeError:
                    self.app.release()
                    self._rename_failed(self.meeting)
                else:
                    future.add_done_callback(lambda f, m=self.meeting: GLib.idle_add(self._renamed, f, m))
        if refocus and self.page.rename_button.get_mapped():
            self.page.rename_button.grab_focus()

    def _rename_failed(self, meeting):
        LOG.exception("Could not rename the meeting")
        if not self.page._closed and meeting.key == self.meeting.key:
            self.window.visible_toast(text("common.tryAgain"))
            self.update(self.meeting)

    def _renamed(self, future, meeting):
        try:
            future.result()
        except Exception:
            self._rename_failed(meeting)
        else:
            if not self.window.monitor._closed:
                self.window.monitor.refresh({meeting.directory})
        finally:
            self.app.release()
        return GLib.SOURCE_REMOVE

    def _display(self, title):
        self.page.title_label.set_label(title)
        self.page.title_label.set_tooltip_text(title)
        self.page.compact_title.set_label(title)
        self.page.compact_title.set_tooltip_text(title)
        self.page.headline.set_title(title)
        self.page.set_title(title)
        if self.window._external_meeting:
            self.window.set_title(title)

    def _changed(self, *_):
        if self._updating or self.meeting.lifecycle != "recording":
            return
        self._dirty = True
        self._display(self.entry.get_text().strip() or self.meeting.title)
        if self._timer:
            GLib.source_remove(self._timer)
        self._timer = GLib.timeout_add(250, self._save)

    def _save(self):
        self._timer = 0
        if self._dirty:
            self._dirty = False
            directory = self.meeting.directory
            future = self.app.comfort.edit(directory, title=self.entry.get_text())
            self._saving.add(future)
            future.add_done_callback(lambda f: GLib.idle_add(self._saved, f, directory))
        return GLib.SOURCE_REMOVE

    def _saved(self, future, directory):
        current = future in self._saving and self.meeting.directory == directory
        self._saving.discard(future)
        try:
            future.result()
        except (OSError, ValueError) as error:
            self.app.recording_error = str(error)
            if current and not self._saving and self.meeting.lifecycle == "recording":
                self._dirty = True
        if not self.window.monitor._closed:
            self.window.monitor.refresh({directory})
        return GLib.SOURCE_REMOVE

    def flush_edits(self):
        if self._timer:
            GLib.source_remove(self._timer)
        self._save()

    def update(self, meeting):
        if self.meeting and (
            self.meeting.directory != meeting.directory or self.meeting.lifecycle != meeting.lifecycle
        ):
            self.finish(refocus=False)
            self.flush_edits()
            if self.meeting.directory != meeting.directory:
                self._saving.clear()
        self.meeting = meeting
        if self.get_visible_child_name() == "edit" or self._dirty:
            return
        title = meeting.title
        if meeting.lifecycle != "saved":
            draft = self.app.comfort.draft(meeting)
            title = draft.get("title", "" if meeting.title_is_fallback else title) or ""
        self._display(title.strip() or meeting.title)
        if self.entry.get_text() != title:
            self._updating = True
            self.entry.set_text(title)
            self._updating = False

    def close(self):
        self.finish(refocus=False)
        self.flush_edits()
        self.window._editor_focus(self.entry, False)
