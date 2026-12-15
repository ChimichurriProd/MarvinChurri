"""Remember where the user was typing, and go back there before pasting.

Dictated text is delivered with Cmd+V, which lands in whatever has keyboard
focus at that instant. Between pressing the hotkey and the text arriving the
user can click somewhere else by accident (another window, the desktop, a
panel with no text field) and the paste then goes nowhere: the dictation is
lost. So the place is captured while the user speaks, and restored (app,
window, text field) just before the paste.

Uses the macOS Accessibility API, which the app already needs for the hotkey.
Every call is best-effort with a short timeout: a busy app (After Effects
mid-render) answers slowly or not at all, and that must never stall or break
a dictation. Any failure degrades to "paste where the focus is now".
"""

import os
import threading
import time

# Roles that take typed text. Web/Electron text boxes report AXTextArea or
# AXTextField as well; anything else is judged by a settable AXValue.
_TEXT_ROLES = {"AXTextField", "AXTextArea", "AXComboBox", "AXSearchField"}
_AX_TIMEOUT = 0.35  # seconds per Accessibility call


def _ax():
    import ApplicationServices as AX

    return AX


def _attr(AX, element, name):
    try:
        err, value = AX.AXUIElementCopyAttributeValue(element, name, None)
    except Exception:
        return None
    return value if err == 0 else None


class Target:
    """A captured typing place: app + window + focused element."""

    def __init__(self, pid, app_name, element, window, role, editable):
        self.pid = pid
        self.app_name = app_name
        self.element = element
        self.window = window
        self.role = role
        self.editable = editable
        # Marvin himself in front (after a click on him or his menu): never
        # a place to type, a paste there goes nowhere.
        self.own = pid == os.getpid()

    def __repr__(self):
        kind = self.role or "?"
        return f"{self.app_name or self.pid} / {kind}"


def capture():
    """The place that has keyboard focus right now, or None."""
    try:
        AX = _ax()
        from AppKit import NSWorkspace

        front = NSWorkspace.sharedWorkspace().frontmostApplication()
        if front is None:
            return None
        pid = int(front.processIdentifier())
        app_el = AX.AXUIElementCreateApplication(pid)
        AX.AXUIElementSetMessagingTimeout(app_el, _AX_TIMEOUT)
        element = _attr(AX, app_el, "AXFocusedUIElement")
        window = _attr(AX, app_el, "AXFocusedWindow")
        role, editable = None, False
        if element is not None:
            AX.AXUIElementSetMessagingTimeout(element, _AX_TIMEOUT)
            role = _attr(AX, element, "AXRole")
            editable = str(role) in _TEXT_ROLES
            if not editable:
                try:
                    err, settable = AX.AXUIElementIsAttributeSettable(
                        element, "AXValue", None)
                    editable = err == 0 and bool(settable)
                except Exception:
                    pass
        return Target(pid, str(front.localizedName() or ""), element, window,
                      str(role) if role else None, editable)
    except Exception as exc:
        print(f"[focus] capture failed: {exc!r}", flush=True)
        return None


def _same_element(a, b):
    if a is None or b is None:
        return False
    try:
        from CoreFoundation import CFEqual

        return bool(CFEqual(a, b))
    except Exception:
        return a == b


def restore(target, settle=0.6):
    """Put keyboard focus back on *target*. Returns:

    "same"      focus never left it
    "restored"  brought back (app, window and, where the app allows, field)
    "gone"      the app has quit or would not come forward
    """
    if target is None:
        return "gone"
    try:
        AX = _ax()
        from AppKit import NSRunningApplication, NSWorkspace

        now = capture()
        if now is not None and now.pid == target.pid and (
                target.element is None
                or _same_element(now.element, target.element)):
            return "same"
        app = NSRunningApplication.runningApplicationWithProcessIdentifier_(
            target.pid)
        if app is None or app.isTerminated():
            return "gone"
        app_el = AX.AXUIElementCreateApplication(target.pid)
        AX.AXUIElementSetMessagingTimeout(app_el, _AX_TIMEOUT)
        if now is None or now.pid != target.pid:
            # Two routes to the front: AppKit's activation, and the
            # Accessibility "frontmost" flag (which still works when macOS
            # declines a background app's activation request).
            try:
                app.activateWithOptions_(1 << 1)  # ignoring other apps
            except Exception:
                pass
            try:
                AX.AXUIElementSetAttributeValue(app_el, "AXFrontmost", True)
            except Exception:
                pass
        if target.window is not None:
            try:
                AX.AXUIElementPerformAction(target.window, "AXRaise")
                AX.AXUIElementSetAttributeValue(target.window, "AXMain", True)
            except Exception:
                pass
        if target.element is not None:
            try:
                AX.AXUIElementSetAttributeValue(target.element, "AXFocused",
                                                True)
            except Exception:
                pass
        deadline = time.monotonic() + settle
        ws = NSWorkspace.sharedWorkspace()
        while time.monotonic() < deadline:
            front = ws.frontmostApplication()
            if front is not None and int(
                    front.processIdentifier()) == target.pid:
                time.sleep(0.08)  # let the window take key status
                return "restored"
            time.sleep(0.03)
        return "gone"
    except Exception as exc:
        print(f"[focus] restore failed: {exc!r}", flush=True)
        return "gone"


# ------------------------------------------------------- the sticky place
# The last real text field the user was in, in any other app. When a take
# starts with Marvin himself in front there is no place to read, and this
# is where the words go.

_last_place = None
_watching = False


def last_place():
    """The most recent text field seen in another app, or None."""
    return _last_place


def _remember(target):
    global _last_place
    if target is not None and getattr(target, "editable", False) and not getattr(
            target, "own", False):
        _last_place = target


def watch(interval=1.0):
    """Keep last_place() current from a background thread (idempotent)."""
    global _watching
    if _watching:
        return
    _watching = True

    def loop():
        while True:
            try:
                _remember(capture())
            except Exception:
                pass
            time.sleep(interval)

    threading.Thread(target=loop, daemon=True, name="focus-watch").start()
