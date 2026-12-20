# SPDX-License-Identifier: GPL-3.0-or-later
"""D-1662 / D-1667 single-consent setup dialog for transcription, speaker labels and saved voices."""

from gi.repository import Adw, Gtk

from .default_setup import format_transfer_size
from .strings import text
from .ux_formats import size


class DefaultSetupDialog(Adw.Dialog):
    """Presents purpose, dynamic total transfer, disk needs and expandable breakdown before one download action."""

    def __init__(self, app):
        super().__init__(title=text("models.defaultSetup.title"), content_width=520)
        self.app = app
        self.closed = False
        self._routed_to_preferences = False

        content = Gtk.Box(
            orientation=Gtk.Orientation.VERTICAL,
            spacing=16,
            margin_start=24,
            margin_end=24,
            margin_top=24,
            margin_bottom=24,
        )
        self.set_child(content)

        self.heading = Gtk.Label(
            label=text("models.defaultSetup.title"),
            xalign=0,
            wrap=True,
            css_classes=["title-2"],
        )
        content.append(self.heading)

        self.body = Gtk.Label(
            label=text("models.defaultSetup.body"),
            xalign=0,
            wrap=True,
        )
        content.append(self.body)

        self.summary_label = Gtk.Label(
            xalign=0,
            wrap=True,
            css_classes=["dim-label", "caption"],
        )
        content.append(self.summary_label)

        self.progress = Gtk.ProgressBar(visible=False)
        self.progress.update_property([Gtk.AccessibleProperty.LABEL], [text("models.defaultSetup.title")])
        content.append(self.progress)

        self.status_label = Gtk.Label(
            xalign=0,
            wrap=True,
            visible=False,
            css_classes=["dim-label", "caption"],
        )
        content.append(self.status_label)

        self.breakdown_expander = Gtk.Expander(label=text("models.defaultSetup.details"))
        self.breakdown_box = Gtk.Box(
            orientation=Gtk.Orientation.VERTICAL,
            spacing=10,
            margin_top=8,
            margin_start=8,
        )
        self.breakdown_expander.set_child(self.breakdown_box)
        content.append(self.breakdown_expander)

        self.component_rows = {}
        for comp_id in ("cohere", "diarization", "voices"):
            row = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
            title_line = Gtk.Box(spacing=8)
            name_lbl = Gtk.Label(xalign=0, hexpand=True, css_classes=["heading"])
            size_lbl = Gtk.Label(xalign=1, css_classes=["dim-label", "caption"])
            title_line.append(name_lbl)
            title_line.append(size_lbl)
            desc_lbl = Gtk.Label(xalign=0, wrap=True, css_classes=["dim-label", "caption"])
            state_lbl = Gtk.Label(xalign=0, wrap=True, css_classes=["caption"])
            row.append(title_line)
            row.append(desc_lbl)
            row.append(state_lbl)
            self.breakdown_box.append(row)
            self.component_rows[comp_id] = (row, name_lbl, size_lbl, desc_lbl, state_lbl)

        self.privacy_note = Gtk.Label(
            label=text("models.defaultSetup.privacy"),
            xalign=0,
            wrap=True,
            css_classes=["dim-label", "caption"],
        )
        content.append(self.privacy_note)

        buttons = Gtk.Box(spacing=10, halign=Gtk.Align.END)
        self.not_now = Gtk.Button(label=text("common.notNow"))
        self.not_now.connect("clicked", self._on_secondary)
        self.primary = Gtk.Button(css_classes=["suggested-action"])
        self.primary.connect("clicked", self._on_primary)
        buttons.append(self.not_now)
        buttons.append(self.primary)
        content.append(buttons)
        self.set_default_widget(self.primary)
        self.connect("closed", self._on_closed)
        self.refresh()

    def _plan(self):
        return self.app.default_setup_plan()

    def refresh(self):
        if self.closed:
            return
        plan = self._plan()
        transfer_text = format_transfer_size(plan.remaining_download_bytes)
        disk_text = size(plan.remaining_installed_bytes)
        free_text = size(plan.required_free_bytes)

        for comp in plan.components:
            row, name_lbl, size_lbl, desc_lbl, state_lbl = self.component_rows[comp.id]
            row.set_visible(comp.available and comp.included_in_default and not comp.opted_out)
            name_lbl.set_label(text(comp.name_key))
            size_lbl.set_label(
                text(
                    "models.defaultSetup.componentSizes",
                    download=format_transfer_size(comp.download_bytes),
                    disk=size(comp.installed_bytes),
                )
            )
            desc_lbl.set_label(text(comp.purpose_key))
            if comp.downloading:
                state_lbl.set_label(text("models.status.downloading", percent=comp.percent))
            elif comp.downloaded and comp.ready:
                state_lbl.set_label(text("models.status.downloaded"))
            elif comp.error:
                state_lbl.set_label(text("common.tryAgain"))
            else:
                state_lbl.set_label(text("models.defaultSetup.pending"))

        if plan.downloading:
            self.summary_label.set_label(text("models.defaultSetup.downloading", percent=plan.overall_percent))
            self.progress.set_visible(True)
            self.progress.set_fraction(plan.overall_percent / 100.0)
            self.status_label.set_visible(False)
            self.not_now.set_label(text("common.cancel"))
            self.primary.set_visible(False)
        elif plan.needs_activation:
            self.summary_label.set_label(text("models.defaultSetup.activateSummary"))
            self.progress.set_visible(False)
            self.status_label.set_visible(False)
            self.not_now.set_visible(True)
            self.not_now.set_label(text("common.notNow"))
            self.primary.set_visible(True)
            self.primary.set_label(text("models.defaultSetup.useCohere"))
            self.primary.set_sensitive(not plan.busy)
        elif plan.all_ready:
            self.summary_label.set_label(text("models.defaultSetup.ready"))
            self.progress.set_visible(False)
            self.status_label.set_visible(False)
            self.not_now.set_visible(False)
            self.primary.set_visible(True)
            self.primary.set_label(text("common.done"))
            self.primary.set_sensitive(True)
        elif not plan.needs_setup and not plan.has_error:
            # Cohere unavailable and no recognizer active (e.g. Sherpa-only build):
            # route to Preferences › Transcription to download Parakeet Ultra.
            self.summary_label.set_label(text("models.defaultSetup.parakeetFallbackSummary"))
            self.progress.set_visible(False)
            self.status_label.set_visible(False)
            self.not_now.set_visible(True)
            self.not_now.set_label(text("common.notNow"))
            self.primary.set_visible(True)
            self.primary.set_label(text("models.defaultSetup.chooseInSettings"))
            self.primary.set_sensitive(True)
        else:
            self.summary_label.set_label(
                text("models.defaultSetup.sizes", download=transfer_text, disk=disk_text, free=free_text)
            )
            self.progress.set_visible(False)
            if not plan.has_enough_space:
                self.status_label.set_visible(True)
                self.status_label.set_label(text("models.defaultSetup.lowSpace", free=free_text))
            elif plan.has_error:
                self.status_label.set_visible(True)
                self.status_label.set_label(text("models.defaultSetup.partialFailure"))
            else:
                self.status_label.set_visible(False)
            self.not_now.set_visible(True)
            self.not_now.set_label(text("common.notNow"))
            self.primary.set_visible(True)
            self.primary.set_label(
                text("models.defaultSetup.retryAction", size=transfer_text)
                if plan.has_error
                else text("models.defaultSetup.downloadAction", size=transfer_text)
            )
            self.primary.set_sensitive(not plan.busy and plan.has_enough_space)

    def _on_primary(self, *_):
        plan = self._plan()
        if plan.all_ready:
            self.close()
            return
        if not plan.needs_setup and not plan.has_error and not plan.needs_activation:
            self._routed_to_preferences = True
            open_prefs = getattr(self.app, "open_transcription_preferences", None)
            if open_prefs is not None:
                open_prefs()
            self.close()
            return
        self.app.start_default_setup()
        self.refresh()

    def _on_secondary(self, *_):
        plan = self._plan()
        if plan.downloading:
            self.app.cancel_default_setup()
            self.refresh()
            return
        dismiss = getattr(self.app, "dismiss_default_setup", None)
        if dismiss is not None:
            dismiss()
        self.close()

    def _on_closed(self, *_):
        self.closed = True
        if not self._routed_to_preferences:
            dismiss = getattr(self.app, "dismiss_default_setup", None)
            if dismiss is not None:
                dismiss()
        if getattr(self.app, "default_setup_dialog", None) is self:
            self.app.default_setup_dialog = None
