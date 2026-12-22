# Local browser companion setup (D39/D39.1)

Zirmeto prepares its reviewed browser extension in the host data directory:
`$XDG_DATA_HOME/zirmeto/browser-companion`, normally
`~/.local/share/zirmeto/browser-companion`. The Flatpak uses the existing host
bridge and the host's data directory. It adds no filesystem or D-Bus permission
and installs no host helper or Python dependency. Linux `flock` provides the
shared lock (util-linux or BusyBox; no timeout extension is needed).

The public manifest key must resolve to
`pcafdaahfhjiolfpfnlhmljfgoabbaij`. Resources are bounded regular files; symlinks,
private-key files and ambiguous transport names are refused. A same or newer
installed version keeps its files, inodes and timestamps. A newer app bundle is
staged beside the destination and published under a bounded kernel file lock with
a manifest compare-and-swap. A refresh exchanges complete directories in one
`renameat2(RENAME_EXCHANGE)` operation through GNU `mv -T --exchange --no-copy`.
The stable path stays populated even if the process is killed at publication;
failed staging or exchange retains the previous copy.
Refresh uses GNU coreutils 9.5+ or, on an older host, an already-present isolated
Python 3 as a stdlib-only adapter to the same renameat2 syscall. Modern hosts
need no host Python. If neither adapter or filesystem exchange support is
available, preparation fails with the existing copy intact; it never falls back to a two-rename gap. Initial installation and unchanged copies
do not need the exchange option. Chromium canonicalizes an unpacked folder’s
path, so swapping a folder symlink would pin the browser to an old generation.
Chrome can read the new manifest at startup while continuing to run cached
worker code. Use **Reload** as described below. Zirmeto never edits browser
preferences, policies or extension databases.

## Update an existing unpacked Chrome companion

1. Agree on an idle window with the person using the profile. Finish all calls
   and recordings, wait for the recordings to save, then quit Chrome and Zirmeto
   normally. Never force a browser restart.
2. Update Zirmeto from the same package channel and open it. For this fix the
   package must include the reviewed 0.2.53 companion or a later release.
   Zirmeto refreshes its managed folder and any existing, marked
   `$XDG_DATA_HOME/cassini/browser-companion` in place. A fresh setup creates
   only the Zirmeto copy. A custom checkout or a store install needs its own
   update channel.
3. Reopen the same Chrome profile. Go to `chrome://extensions/`, show
   **Developer mode** and click **Reload** (the circular arrow) on the existing
   companion with the ID above. Review any permission request. Keep the existing
   entry and folder. Removing the extension or using **Load unpacked** again
   can lose grants or change the folder.
4. Confirm the expected version and check **Preferences → Browser companion**
   in Zirmeto. A connected browser can still show a Reload instruction if
   Chrome is using cached code. The instruction should disappear after Reload.
   Keep the update unconfirmed if the instruction persists, the browser
   disconnects or automatic detection remains unverified. Reopen meeting tabs
   only after Reload. Use a private test call before relying on the update.

For a release check, open **Inspect views → service worker** on that same
extension card. Read `chrome.runtime.id` and `chrome.runtime.getManifest().version`
in the worker console. With the native Linux package running, the following
read-only check prints just the version, install type, file check and negotiated
`calls-v2` status from each live native connection.

```sh
PYTHONPATH=/usr/share/zirmeto python3 - <<'PY'
from zirmeto.browser_wire import request
for peer in request()["browserPeers"]:
    info = peer["diagnostics"]
    print(info.get("extensionVersion"), info.get("installType"),
          info.get("filesOk"), peer.get("callsV2"))
PY
```

In the isolated single-browser test, expect one line, `0.2.53 development True True`,
and the same worker version. A version match alone can miss cached code. If a
peer cannot be identified, defer verification. Never share raw status, profile
paths, tab details, meeting links or audio.

If the update fails, finish saving and disable the companion while idle.
Restore the last known good app package through the same trusted channel if
needed. Older apps deliberately leave newer companion files in place. Keep the
companion disabled until a reviewed higher version is available, then repeat
the reload and checks. Leave saved meetings and Chrome settings intact.

`-Dstore_listing_public=false` is the default. It selects **Add from Zirmeto**.
When the listing is public, building with `true` selects the existing store
entry point and leaves local setup as a secondary action. Copying the folder or
opening a browser never marks setup complete: Done requires the actual native
hello/status handshake. Both entry points remain hidden with an unavailable
Flatpak bridge and disabled without a supported browser.

## Explicit browser navigation

D39.1’s **Copy Address and Open {browser}** action copies the browser’s Extensions
address and opens a new `about:blank` tab in that browser. The user pastes into
the address bar and presses Enter. Chrome/Chromium use `chrome://extensions/`,
Edge uses `edge://extensions/`, and [Brave uses `brave://extensions/`](https://support.brave.app/hc/en-us/articles/360035025231-What-extensions-are-built-into-Brave).
Chromium rejects internal URLs passed on the command line; the app never types
into the browser or edits a profile/policy to bypass that restriction.

The address is copied before launch. A worker checks early process exit for up
to 0.5 seconds natively or 2 seconds through Flatpak. The host bridge reports
early nonzero exit status instead of immediately returning success from a
background command; a browser still running after the bounded probe is detached
and survives the app. A launch failure keeps the copied address available and
shows the published inline failure line with Try again. A failed stable-folder
preparation likewise shows its true failure and retry action. All copy comes
from coordinator catalog 9ebdad477452046a54284df5be1c7b4d89d7643b verbatim.

The real-browser gate activates that production button, verifies the resulting
clipboard and actual new blank tab, then uses native address-bar keys, Developer
mode, Load unpacked and the native picker’s Open mnemonic. It never installs via
an extension-loading flag, a CDP install API, a profile edit or a test-only
address-copy path. A strictly newer private synthetic bundle checks stable-folder
updates after app/browser restart and Chrome's Reload action.

## Validation

The source tests cover pinned identity, newer-only/idempotent writes, unsafe
files, partial staging, failed exchanges, SIGTERM/SIGKILL immediately before/after
publication, concurrent browser readers and versions, a busy owner, crash-released kernel lock, a host-data path, and a minimal
host PATH without Python or diffutils. The lock file remains in place so
all contenders use the same inode; there is no PID-based stale-lock cleanup.
The installed Flatpak bridge smoke also checks the real host-data copy and unchanged inode/timestamp on another launch.

The GUI test uses the existing private display harness. The fresh-browser proof
uses `tests/recording/run.sh` with a private Xvfb, D-Bus, Pulse server, XDG roots
and browser profile. It needs ImageMagick, at-spi2-core and gir1.2-atspi-2.0 in
addition to the existing recording dependencies:

```sh
ZIRMETO_TEST_BUILD="$PWD/_build" tests/recording/run.sh node tests/recording/companion-install.mjs
```

The Recording integration gate runs this proof against its exact build product.
All Chrome/Chromium executable names resolve to the private wrapper, and the
selected executable is asserted before opening anything, so a runner’s installed
browser cannot divert the test into a second profile.
The accessibility probe waits for Chromium’s named native address field to
receive focus and accept its paste before Enter; clipboard ownership is checked
before either paste; it never substitutes debug-protocol navigation
for that first installation. The folder chooser is exercised with both GTK3
and GTK4 installed: its real Open mnemonic works with either toolkit, including
the GTK3 chooser that Chromium does not expose through its browser AT-SPI tree.
Successful acceptance requires the exact worker ID and version, retained grants,
a fresh native handshake with `calls-v2` and a same-folder update. The installed
Debian smoke test also loads the copy prepared by the packaged app.

It retains the real guide screenshot, native picker/extension identity/version,
connection evidence and stderr, and fails on Gtk/Adw warnings or criticals. No
Chrome Web Store request is permitted. The user's desktop and browser profile
are never used.
