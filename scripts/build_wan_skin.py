#!/usr/bin/env python3
"""Build a Marvin skin from HappyWan clips (the "Robot under the wool" set).

Input: a folder of 5 s, 24 fps, 1:1 MP4s on black, all generated from ONE
canonically framed keyframe (scripts/frame_marvin.py --size 1440 --head 0.66),
so every clip already shares the same head size and position:

  idle listening thinking confirm refuse spin gaze sleep curious stretch

plus keyframe_front.png / keyframe_oracle.png (the still faces).

Output: assets/marvin/_skins/<skin>/ in the layout pill.py loads —
center.png, back.png, meta.json, <clip>/frame_NNN.png (+ eyes.json), and
gaze/gaze.json (per-frame head yaw, -1 = looking screen-left .. +1 = right)
so the pill can scrub the head-turn clip to follow the cursor.

Usage: build_wan_skin.py <clips_dir> [--skin R]
"""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import (binary_closing, binary_fill_holes,
                           distance_transform_edt, gaussian_filter, label)

SIZE = 256
# clip -> (first, last) source-frame window after 2x decimation (61 frames).
# Loops are ping-ponged by the pill, so they keep only the part where the
# pose is "in" (eyes open for listening, pondering for thinking).
WINDOWS = {
    "listening": (11, 48),
    "thinking": (7, 54),
}
# Reactions cut down to the part where something happens (see active_span).
TRIMMED = ("confirm", "refuse", "curious", "stretch")
# One-shots cut from another clip: name -> (source clip, first, last).
DERIVED = {
    "wake": ("listening", 0, 11),      # the eyes opening
}


def eye_centres(rgba):
    """Normalised (x, y-from-top) centres of the two eyes: the two largest
    saturated blobs inside the head (felt ring + lens), left one first."""
    a = np.asarray(rgba).astype(np.float32)
    rgb, alpha = a[..., :3], a[..., 3]
    v = rgb.max(axis=2)
    sat = np.where(v > 1, (v - rgb.min(axis=2)) / np.maximum(v, 1), 0)
    # felt ring is green and saturated; an open lens is bright warm white
    mask = (alpha > 200) & (((sat > 0.28) & (v > 60)) | (v > 235))
    lbl, n = label(mask)
    if n < 2:
        return None
    sizes = np.bincount(lbl.ravel())
    sizes[0] = 0
    top = np.argsort(sizes)[-2:]
    if sizes[top[0]] < 0.25 * sizes[top[1]]:
        return None                       # one real eye + speckle
    pts = []
    for i in top:
        ys, xs = np.where(lbl == i)
        pts.append((float(xs.mean()) / a.shape[1], float(ys.mean()) / a.shape[0]))
    pts.sort()
    return [[round(p[0], 4), round(p[1], 4)] for p in pts]


def key_wool(img):
    """Key a wool-on-black frame to RGBA that sits cleanly on ANY background.

    The shared keyer (build_model_idles.key_frame) makes everything inside
    the outline opaque, which is right for hard metal but leaves the dark
    gaps between wool fibres as an opaque black speckle on light desktops.
    Here the rim is a luminance matte instead: a fibre is as opaque as it is
    bright (it was photographed against black, so brightness IS coverage),
    blended into a fully opaque interior a few pixels in. Rim colours are
    un-premultiplied so a half-covered fibre keeps its wool colour."""
    a = np.asarray(img.convert("RGB")).astype(np.float32)
    v = a.max(axis=2)
    dark = v < 22
    lbl, n = label(dark)
    bg = np.zeros_like(dark)
    if n:
        border = np.unique(np.concatenate(
            [lbl[0], lbl[-1], lbl[:, 0], lbl[:, -1]]))
        bg = np.isin(lbl, border[border != 0])
    lbl, n = label(~bg)
    solid = ~bg
    if n:
        sizes = np.bincount(lbl.ravel())
        sizes[0] = 0
        solid = lbl == sizes.argmax()
    solid = binary_fill_holes(binary_closing(solid, iterations=2))
    depth = distance_transform_edt(solid)            # px inside the outline
    matte = np.clip((v - 14.0) / 70.0, 0.0, 1.0)
    alpha = np.clip(np.maximum(matte, (depth - 1.5) / 6.0), 0.0, 1.0)
    alpha = np.where(solid, alpha, 0.0)
    alpha = gaussian_filter(alpha, 0.7) * (depth > 0)
    rim = (alpha > 0.01) & (alpha < 0.99)
    gain = np.clip(1.0 / np.maximum(alpha, 0.35), 1.0, 2.8)
    for c in range(3):
        a[..., c] = np.where(rim, np.clip(a[..., c] * gain, 0, 255), a[..., c])
    out = np.dstack([a, alpha * 255.0]).astype(np.uint8)
    return Image.fromarray(out, "RGBA")


def shrink(img, size=None):
    """Downscale RGBA with premultiplied alpha, so transparent black never
    bleeds a dark edge into the result."""
    size = size or SIZE
    return img.convert("RGBa").resize((size, size), Image.LANCZOS).convert("RGBA")


def _diff(a, b):
    return float(np.abs(np.asarray(a, dtype=np.int16)
                        - np.asarray(b, dtype=np.int16)).mean())


def active_span(frames, ref_start, ref_end, thresh=1.2, pad=2):
    """(first, last) frame of the part where something happens: after the
    clip leaves its opening pose and until it has settled on its closing
    one. The model often idles for a second before acting; a reaction
    ("done", "didn't hear") has to start the instant it is triggered."""
    n = len(frames)
    first = next((i for i in range(n) if _diff(frames[i], ref_start) > thresh), 0)
    last = next((i for i in range(n - 1, -1, -1)
                 if _diff(frames[i], ref_end) > thresh), n - 1)
    return max(0, first - pad), min(n - 1, last + pad)


def extract(video, step=2):
    """Every *step*-th frame of the clip, keyed to RGBA at SIZE px."""
    out = []
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(video),
                        "-fps_mode", "passthrough", f"{td}/f_%04d.png"], check=True)
        for f in sorted(Path(td).glob("f_*.png"))[::step][:1 + 120 // step]:
            out.append(shrink(key_wool(Image.open(f))))
    return out


def write_clip(dest, name, frames, eyes=True):
    d = dest / name
    d.mkdir(parents=True, exist_ok=True)
    for old in d.glob("frame_*.png"):
        old.unlink()
    for i, im in enumerate(frames):
        im.save(d / f"frame_{i:03d}.png")
    if eyes:
        seq, last = [], [[0.36, 0.52], [0.64, 0.52]]
        for im in frames:
            last = eye_centres(im) or last
            seq.append(last)
        (d / "eyes.json").write_text(json.dumps(seq))
    print(f"{name}: {len(frames)} frames")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips")
    ap.add_argument("--skin", default="R")
    args = ap.parse_args()
    src = Path(args.clips)
    dest = (Path(__file__).resolve().parent.parent / "assets" / "marvin"
            / "_skins" / args.skin)
    dest.mkdir(parents=True, exist_ok=True)

    cache = {}
    for mp4 in sorted(src.glob("*.mp4")):
        name = mp4.stem
        frames = extract(mp4, step=1 if name == "spin" else 2)
        cache[name] = frames
        lo, hi = WINDOWS.get(name, (0, len(frames) - 1))
        if name in TRIMMED:
            lo, hi = active_span(frames, frames[0], frames[-1])
        clip = frames[lo:hi + 1]
        if name == "spin":
            # The pill maps the turn onto exactly 61 frames (frame 60 = the
            # settled oracle): keep only the turn itself, at full frame rate.
            lo, hi = active_span(frames, frames[0], frames[-1], pad=1)
            idx = np.linspace(lo, hi, 61).round().astype(int)
            clip = [frames[i] for i in idx]
            cache[name] = clip
            print(f"spin: turn is source frames {lo}..{hi}")
        if name == "gaze":
            # Head yaw per frame from where the eye pair sits in the frame.
            rest = eye_centres(frames[0])
            mid0 = (rest[0][0] + rest[1][0]) / 2 if rest else 0.5
            yaw, last = [], 0.0
            for im in clip:
                e = eye_centres(im)
                if e:
                    last = ((e[0][0] + e[1][0]) / 2 - mid0) / 0.33
                yaw.append(round(float(np.clip(last, -1, 1)), 4))
            write_clip(dest, name, clip)
            (dest / name / "gaze.json").write_text(json.dumps(yaw))
            print(f"gaze: yaw range {min(yaw):+.2f} .. {max(yaw):+.2f}")
        else:
            write_clip(dest, name, clip, eyes=(name != "spin"))
    for name, (source, lo, hi) in DERIVED.items():
        if source in cache:
            write_clip(dest, name, cache[source][lo:hi + 1])

    # Still faces. The spin's last frame IS the settled oracle, so the turn
    # lands without a jump; fall back to the keyed keyframe.
    front = src / "keyframe_front.png"
    if front.exists():
        shrink(key_wool(Image.open(front))).save(dest / "center.png")
    back = None
    if "spin" in cache:
        back = cache["spin"][-1]
    elif (src / "keyframe_oracle.png").exists():
        back = shrink(key_wool(Image.open(src / "keyframe_oracle.png")))
    if back is not None:
        back.save(dest / "back.png")
        be = eye_centres(back)
        if be:
            (dest / "meta.json").write_text(json.dumps(
                {"back_eyes": be, "reactive": True, "eye_rgb": [0.88, 1.0, 0.58]}))
    print(f"skin {args.skin} -> {dest}")


if __name__ == "__main__":
    main()
