"""Builds a scrolling teleprompter video, synced beat by beat to the clip video.

Each ⏵ line of SCRIPT.md belongs to one beat, in order (26 lines, 26 beats). A line starts when its beat starts; its
sentences are spaced at about 2.5 words per second, squeezed if the beat is shorter. The current sentence sits on the
reading line in white with a bar that fills at speaking pace; the rest of the script scrolls past in grey.

Both videos start with the same lead-in (LEAD seconds), so pressing play on both together lines them up.

Run with a Python that has Pillow and numpy (workspace-bench's venv has both):
    ../workspace-bench/.venv/bin/python make_teleprompter.py --total <seconds of the joined clip video> --out <mp4>
"""

import argparse
import json
import re
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).parent
MATINEE_PY = Path.home() / ".claude/plugins/data/matinee-matinee/venv/bin/python"
RENDER = Path.home() / ".claude/plugins/cache/matinee/matinee/0.5.2/engine/render.py"

W, H, FPS = 1920, 1080, 30
LEAD = 3.0                 # seconds of countdown before clip 1 starts (the clip video holds its first frame as long)
RATE = 2.5                 # words per second
PAUSE = 0.35               # seconds between sentences of one line
SCROLL = 0.45              # seconds a scroll to the next sentence takes
READ_Y = 380               # top of the current sentence
MARGIN_X = 150
TEXT_W = W - 2 * MARGIN_X
SIZE, HEAD_SIZE, UI_SIZE = 62, 34, 30
LINE_GAP, SENT_GAP, HEAD_GAP = 1.28, 40, 70
BG, CURRENT, FUTURE, PAST, ACCENT, UI = (16, 16, 16), (245, 245, 240), (125, 125, 125), (70, 70, 70), (255, 80, 30), (150, 150, 150)

FONT = "/System/Library/Fonts/HelveticaNeue.ttc"
font = ImageFont.truetype(FONT, SIZE, index=0)
font_head = ImageFont.truetype(FONT, HEAD_SIZE, index=1)
font_ui = ImageFont.truetype(FONT, UI_SIZE, index=0)
font_big = ImageFont.truetype(FONT, 140, index=1)


def beats_of(clip):
    out = subprocess.run([str(MATINEE_PY), str(RENDER), str(clip), "--check", "--json"], capture_output=True,
                         text=True, check=True).stdout
    return json.loads(out)["beats"]


def script_lines():
    text = (HERE / "SCRIPT.md").read_text()
    sections = []
    for block in re.split(r"^## ", text, flags=re.M)[1:]:
        title, _, body = block.partition("\n")
        body = body.split("\n---", 1)[0]
        lines = [re.sub(r"\s+", " ", m).strip() for m in re.findall(r"^⏵(.*?)(?=\n\n|\Z)", body, flags=re.M | re.S)]
        sections.append((title.strip(), lines))
    return sections


def sentences(line):
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z‘'\"])", line) if s]


def wrap(text, fnt, width):
    words, rows, row = text.split(), [], ""
    for word in words:
        trial = f"{row} {word}".strip()
        if fnt.getlength(trial) <= width or not row:
            row = trial
        else:
            rows.append(row)
            row = word
    rows.append(row)
    return rows


def build_timeline(total):
    clips = sorted(p for p in HERE.iterdir() if p.is_dir() and re.match(r"\d\d-", p.name))
    sections = script_lines()
    assert len(clips) == len(sections), (len(clips), len(sections))
    items, t = [], LEAD          # items: headings and sentences, in stream order
    for clip, (title, lines) in zip(clips, sections):
        beats = beats_of(clip)
        assert len(beats) == len(lines), (clip.name, len(beats), len(lines))
        items.append({"kind": "head", "text": title})
        for beat, line in zip(beats, lines):
            sents = sentences(line)
            words = [len(s.split()) for s in sents]
            raw = sum(words) / RATE + PAUSE * (len(sents) - 1)
            squeeze = min(1.0, (beat["duration"] - 0.4) / raw)
            cursor = 0.0
            for s, w in zip(sents, words):
                items.append({"kind": "sent", "text": s, "clip": title, "start": t + cursor * squeeze,
                              "speak": w / RATE * squeeze})
                cursor += w / RATE + PAUSE
            t += beat["duration"]
    if total is not None and abs(total - t) > 0.5:
        raise SystemExit(f"clip video is {total:.2f} s but the beats add up to {t:.2f} s (with the lead-in)")
    # stream layout
    y = 0
    for it in items:
        if it["kind"] == "head":
            y += HEAD_GAP if y else 0
            it["rows"], it["y"], it["h"] = [it["text"].upper()], y, HEAD_SIZE * 1.4
            y += it["h"] + 24
        else:
            it["rows"] = wrap(it["text"], font, TEXT_W)
            it["y"], it["h"] = y, len(it["rows"]) * SIZE * LINE_GAP
            y += it["h"] + SENT_GAP
    return items, (total if total is not None else t)


def ease(u):
    u = max(0.0, min(1.0, u))
    return u * u * (3 - 2 * u)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=float, help="length of the joined clip video, lead-in included, in seconds")
    ap.add_argument("--out", default=str(HERE / "export" / "neurj-teleprompter.mp4"))
    ap.add_argument("--still", type=float, nargs="*", help="write PNG stills at these times instead of a video")
    args = ap.parse_args()
    items, total = build_timeline(args.total)
    sents = [it for it in items if it["kind"] == "sent"]

    def current_index(t):
        i = -1
        for k, s in enumerate(sents):
            if s["start"] <= t:
                i = k
        return i

    def offset(t):
        i = current_index(t)
        if i < 0:
            return sents[0]["y"]
        target = sents[i]["y"]
        prev = sents[i - 1]["y"] if i > 0 else target
        return prev + (target - prev) * ease((t - sents[i]["start"]) / SCROLL)

    cache = {}

    def base(t):
        i = current_index(t)
        scrolling = i >= 0 and t - sents[i]["start"] < SCROLL
        key = None if scrolling else i
        if key is not None and key in cache:
            return cache[key].copy()
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        off = offset(t)
        cur = sents[i] if i >= 0 else None
        for it in items:
            top = READ_Y + it["y"] - off
            if top > H or top + it["h"] < 90:
                continue
            if it["kind"] == "head":
                d.text((MARGIN_X, top), it["rows"][0], font=font_head, fill=ACCENT)
                continue
            colour = CURRENT if it is cur else (PAST if cur is not None and it["start"] < cur["start"] else FUTURE)
            for r, row in enumerate(it["rows"]):
                d.text((MARGIN_X, top + r * SIZE * LINE_GAP), row, font=font, fill=colour)
        # reading-line marker and a fade at the top and bottom
        d.polygon([(MARGIN_X - 70, READ_Y + 14), (MARGIN_X - 70, READ_Y + 54), (MARGIN_X - 36, READ_Y + 34)],
                  fill=ACCENT)
        d.rectangle([0, 0, W, 100], fill=BG)
        if key is not None:
            cache.clear()
            cache[key] = img.copy()
        return img

    def frame(t):
        img = base(t)
        d = ImageDraw.Draw(img)
        i = current_index(t)
        clip = sents[max(i, 0)]["clip"]
        d.text((MARGIN_X, 34), clip, font=font_ui, fill=UI)
        stamp = f"{int(t // 60)}:{int(t % 60):02d} / {int(total // 60)}:{int(total % 60):02d}"
        d.text((W - MARGIN_X - font_ui.getlength(stamp), 34), stamp, font=font_ui, fill=UI)
        if t < LEAD:
            n = str(int(LEAD - t) + 1)
            d.rectangle([0, H - 230, W, H], fill=BG)
            d.line([(MARGIN_X, H - 230), (W - MARGIN_X, H - 230)], fill=(60, 60, 60), width=2)
            d.text((W - MARGIN_X - font_big.getlength(n), H - 200), n, font=font_big, fill=ACCENT)
            d.text((MARGIN_X, H - 130), "start reading when the line turns white", font=font_ui, fill=UI)
        elif i >= 0:
            s = sents[i]
            bar_y = READ_Y + s["h"] + 6
            frac = max(0.0, min(1.0, (t - s["start"]) / max(s["speak"], 0.1)))
            d.rectangle([MARGIN_X, bar_y, MARGIN_X + TEXT_W, bar_y + 6], fill=(45, 45, 45))
            d.rectangle([MARGIN_X, bar_y, MARGIN_X + int(TEXT_W * frac), bar_y + 6], fill=ACCENT)
            if frac >= 1.0 and i + 1 < len(sents) and sents[i + 1]["start"] - t > 0.8:
                d.text((MARGIN_X, bar_y + 18), "pause", font=font_ui, fill=UI)
        return img

    if args.still is not None:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        for t in args.still:
            p = Path(args.out).with_name(f"prompter-t{t:07.2f}.png")
            frame(t).save(p)
            print(p)
        return
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    n = round(total * FPS)
    enc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                            f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf",
                            "20", "-pix_fmt", "yuv420p", args.out], stdin=subprocess.PIPE)
    for f in range(n):
        enc.stdin.write(frame(f / FPS).tobytes())
    enc.stdin.close()
    enc.wait()
    print(f"{args.out}: {n} frames, {total:.2f} s, {len(sents)} sentences")


if __name__ == "__main__":
    main()
