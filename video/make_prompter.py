"""Builds prompter.html from SCRIPT.md: one clip's lines at a time, in large type, for reading while recording.
Run again after any change to SCRIPT.md: python3 video/make_prompter.py"""

import json
import re
from pathlib import Path

HERE = Path(__file__).parent
script = (HERE / "SCRIPT.md").read_text()

clips = []
for block in re.split(r"^## ", script, flags=re.M)[1:]:
    title, _, body = block.partition("\n")
    lines, cur = [], None
    for raw in body.splitlines():
        s = raw.strip()
        if s.startswith("⏵"):
            cur = s[1:].strip()
            lines.append(cur)
        elif s and not s.startswith("---") and not s.startswith("_") and lines and cur is not None:
            lines[-1] = lines[-1] + " " + s
        else:
            cur = None
    clips.append({"title": title.strip(), "lines": lines})

page = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>NeurJ prompter</title>
<style>
  :root { color-scheme: light; }
  body { margin: 0; font: 34px/1.45 -apple-system, "Helvetica Neue", sans-serif; background: #f3eee4; color: #16202b; }
  nav { position: sticky; top: 0; display: flex; gap: 10px; padding: 14px 24px; background: #e6dfd1; font-size: 20px; }
  nav button { font: inherit; padding: 6px 16px; border: 2px solid #9aa0a6; border-radius: 10px; background: #fff; cursor: pointer; }
  nav button.on { border-color: #ff3d00; background: #ffd9cc; font-weight: 700; }
  nav span { margin-left: auto; align-self: center; color: #5d6670; }
  main { max-width: 1100px; padding: 18px 32px 80px; }
  h1 { font-size: 30px; margin: 10px 0 6px; color: #5d6670; font-weight: 600; }
  .how { font-size: 19px; color: #5d6670; margin-bottom: 18px; }
  ol { list-style: none; padding: 0; margin: 0; }
  li { margin: 0 0 30px; padding-left: 64px; position: relative; }
  li::before { content: "Space"; position: absolute; left: 0; top: 10px; font-size: 13px; font-weight: 700;
    letter-spacing: .05em; color: #fff; background: #2c4a63; border-radius: 6px; padding: 2px 6px; }
  .hold { color: #9a4a00; }
  .hold::after { content: "  (may change: wait for the judge result)"; font-size: 18px; color: #9a4a00; }
</style></head><body>
<nav id="nav"></nav>
<main><h1 id="title"></h1>
<div class="how">Studio: open this clip, turn on <b>Manual advance</b>, press <b>T</b> to hide the timeline, click the clip
once so Space goes to it. Start the screen recording, then: <b>Space, read</b>, for every line. Stop recording after
the last line (another Space restarts the clip).</div>
<ol id="lines"></ol></main>
<script>
const CLIPS = __CLIPS__;
function show(i) {
  document.querySelectorAll("nav button").forEach((b, j) => b.classList.toggle("on", i === j));
  document.getElementById("title").textContent = CLIPS[i].title;
  const ol = document.getElementById("lines"); ol.innerHTML = "";
  for (const line of CLIPS[i].lines) {
    const li = document.createElement("li");
    const hold = line.startsWith("✋");
    li.textContent = hold ? line.slice(1).trim() : line;
    if (hold) li.className = "hold";
    ol.appendChild(li);
  }
  location.hash = String(i + 1); scrollTo(0, 0);
}
const nav = document.getElementById("nav");
CLIPS.forEach((c, i) => { const b = document.createElement("button"); b.textContent = c.title.split("·")[0].trim();
  b.title = c.title; b.onclick = () => show(i); nav.appendChild(b); });
nav.insertAdjacentHTML("beforeend", "<span>keys 1–6 switch clip</span>");
addEventListener("keydown", e => { const n = Number(e.key); if (n >= 1 && n <= CLIPS.length) show(n - 1); });
show(Math.max(0, Math.min(CLIPS.length - 1, Number(location.hash.slice(1) || 1) - 1)));
</script></body></html>
"""
(HERE / "prompter.html").write_text(page.replace("__CLIPS__", json.dumps(clips, ensure_ascii=False)))
print(f"prompter.html: {len(clips)} clips, " + ", ".join(str(len(c["lines"])) for c in clips) + " lines")
