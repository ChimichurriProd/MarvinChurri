"""What colour is the screen behind Marvin?

Used to tint him toward his surroundings so he sits IN the desktop instead of
on top of it. Two sources, best first:

1. The real pixels below his window (CGWindowListCreateImage, "below window"),
   only when the process already has Screen Recording access — we never ask
   for it, because a permission prompt for a cosmetic effect is not worth it.
2. The desktop picture at his position, which needs no permission.

Everything returns None on any failure; the caller just skips the tint.
"""

_wallpaper = {}   # url string -> (cols, rows, bytes) small RGBA grid
_source = None    # last source that answered, logged when it changes


def _note(source):
    global _source
    if source != _source:
        _source = source
        print(f"[pill] surround colour from: {source}", flush=True)


def _average(cg_image, cols=1, rows=1):
    """Downscale a CGImage to cols x rows RGBA and return the raw bytes."""
    import Quartz

    cs = Quartz.CGColorSpaceCreateDeviceRGB()
    ctx = Quartz.CGBitmapContextCreate(
        None, cols, rows, 8, cols * 4, cs,
        Quartz.kCGImageAlphaPremultipliedLast)
    if ctx is None:
        return None
    Quartz.CGContextSetInterpolationQuality(ctx, Quartz.kCGInterpolationLow)
    Quartz.CGContextDrawImage(ctx, Quartz.CGRectMake(0, 0, cols, rows), cg_image)
    data = Quartz.CGBitmapContextGetData(ctx)
    return bytes(data.as_buffer(cols * rows * 4))


def _rgb(raw, i=0):
    return (raw[i] / 255.0, raw[i + 1] / 255.0, raw[i + 2] / 255.0)


def can_see_screen():
    try:
        import Quartz

        return bool(Quartz.CGPreflightScreenCaptureAccess())
    except Exception:
        return False


def below_window(window_number, x, y_top, w, h):
    """Average colour of what is on screen under the given window, in global
    top-left coordinates. None without Screen Recording access."""
    try:
        import Quartz

        if not Quartz.CGPreflightScreenCaptureAccess():
            return None
        img = Quartz.CGWindowListCreateImage(
            Quartz.CGRectMake(x, y_top, w, h),
            Quartz.kCGWindowListOptionOnScreenBelowWindow,
            int(window_number),
            Quartz.kCGWindowImageNominalResolution)
        if img is None or Quartz.CGImageGetWidth(img) < 1:
            return None
        raw = _average(img)
        return _rgb(raw) if raw else None
    except Exception:
        return None


def wallpaper_at(screen, fx, fy):
    """Colour of the desktop picture at fractional position (fx from left,
    fy from top) of *screen*. Cached per picture."""
    try:
        import Quartz
        from AppKit import NSWorkspace

        url = NSWorkspace.sharedWorkspace().desktopImageURLForScreen_(screen)
        if url is None:
            return None
        key = str(url)
        grid = _wallpaper.get(key)
        if grid is None:
            src = Quartz.CGImageSourceCreateWithURL(url, None)
            img = Quartz.CGImageSourceCreateImageAtIndex(src, 0, None) if src else None
            if img is None:
                return None
            cols, rows = 16, 9
            raw = _average(img, cols, rows)
            if raw is None:
                return None
            _wallpaper.clear()
            grid = _wallpaper[key] = (cols, rows, raw)
        cols, rows, raw = grid
        cx = min(cols - 1, max(0, int(fx * cols)))
        # bitmap rows are stored top-first
        cy = min(rows - 1, max(0, int(fy * rows)))
        return _rgb(raw, (cy * cols + cx) * 4)
    except Exception:
        return None


def behind(window):
    """Best available colour behind an NSWindow, or None."""
    try:
        from AppKit import NSScreen

        f = window.frame()
        screens = NSScreen.screens()
        if not screens:
            return None
        primary_h = screens[0].frame().size.height
        # sample the middle of the window, where the head is
        w, h = f.size.width * 0.4, f.size.height * 0.4
        x = f.origin.x + (f.size.width - w) / 2.0
        y = f.origin.y + (f.size.height - h) / 2.0
        got = below_window(window.windowNumber(), x, primary_h - (y + h), w, h)
        if got is not None:
            _note("the screen behind him")
            return got
        screen = window.screen() or screens[0]
        sf = screen.frame()
        fx = (x + w / 2.0 - sf.origin.x) / max(1.0, sf.size.width)
        fy = 1.0 - (y + h / 2.0 - sf.origin.y) / max(1.0, sf.size.height)
        got = wallpaper_at(screen, fx, fy)
        _note("the desktop picture (no Screen Recording access)"
              if got is not None else "nothing (tint off)")
        return got
    except Exception:
        return None
