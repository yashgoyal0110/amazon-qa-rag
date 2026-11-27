"""Build the final presentation from M6_Final_Delivery/deck/ into:

  Presentation.html          the slide deck (open in a browser; N = speaker script, S = sidebar, F = fullscreen)
  Presentation_Script.md     the word-for-word speaker script, slide by slide
  Presentation.pdf / .pptx   (with --export) every slide as an image; the .pptx carries the script as speaker notes

    python scripts/build_deck.py            # HTML + script
    python scripts/build_deck.py --export   # also PDF + PPTX (renders each slide with headless Chrome)
"""
import base64
import html
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "M6_Final_Delivery"
SRC = OUT / "deck"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
PARTS = ["deck_head.html", "slides_1_intro_m1_m2.html", "slides_2_m3.html", "slides_3_m4.html",
         "slides_4_m5_m6.html", "deck_tail.html"]


def inline_images(text):
    def repl(m):
        path = (SRC / m.group(1)).resolve()
        mime = "image/png" if path.suffix == ".png" else "image/jpeg"
        return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"
    return re.sub(r"\{\{img:([^}]+)\}\}", repl, text)


def build_html():
    text = "".join((SRC / p).read_text() for p in PARTS if (SRC / p).exists())
    (OUT / "Presentation.html").write_text(inline_images(text))
    return text


def build_script(text):
    slides = re.findall(r'<section class="slide[^"]*"[^>]*data-section="([^"]*)"[^>]*data-title="([^"]*)"[^>]*>(.*?)</section>', text, re.S)
    lines = ["# Presentation Script (word for word)", "",
             "Read one block per slide. Approximate speaking time is shown per slide (about 140 words per minute).",
             "Press **N** in the presentation to see the same text under each slide.", ""]
    total = 0
    section = None
    for i, (sec, title, body) in enumerate(slides, 1):
        note = re.search(r'<div class="notes">(.*?)</div>', body, re.S)
        speech = html.unescape(re.sub(r"<[^>]+>", "", note.group(1))).strip() if note else ""
        words = len(speech.split()); total += words
        if sec != section:
            lines += [f"## {html.unescape(sec)}", ""]; section = sec
        lines += [f"### Slide {i}: {html.unescape(title)}  *(~{max(5, round(words / 140 * 60 / 5) * 5)} s)*", "", speech, ""]
    lines.insert(3, f"**{len(slides)} slides, about {total} words, roughly {round(total / 140)} minutes.**\n")
    (OUT / "Presentation_Script.md").write_text("\n".join(lines))
    return [(html.unescape(t), html.unescape(re.sub(r"<[^>]+>", "", n.group(1))).strip() if (n := re.search(r'<div class="notes">(.*?)</div>', b, re.S)) else "")
            for _, t, b in slides]


def export(notes):
    from PIL import Image
    from pptx import Presentation
    from pptx.util import Emu

    deck = (OUT / "Presentation.html").as_uri()
    with tempfile.TemporaryDirectory() as tmp:
        images = []
        for i in range(1, len(notes) + 1):
            png = Path(tmp) / f"slide_{i:02d}.png"
            subprocess.run([CHROME, "--headless", "--disable-gpu", "--hide-scrollbars", "--window-size=1280,720",
                            "--force-device-scale-factor=1.5", "--virtual-time-budget=1500",
                            f"--screenshot={png}", f"{deck}?export=1#{i}"], check=True, capture_output=True)
            images.append(png)
            print(f"  slide {i}/{len(notes)}", end="\r")

        pages = [Image.open(p).convert("RGB") for p in images]
        pages[0].save(OUT / "Presentation.pdf", save_all=True, append_images=pages[1:], resolution=144)

        prs = Presentation()
        prs.slide_width, prs.slide_height = Emu(12192000), Emu(6858000)       # 16:9
        for png, (title, note) in zip(images, notes):
            slide = prs.slides.add_slide(prs.slide_layouts[6])
            slide.shapes.add_picture(str(png), 0, 0, width=prs.slide_width, height=prs.slide_height)
            slide.notes_slide.notes_text_frame.text = note
        prs.save(OUT / "Presentation.pptx")
    print(f"\nexported {len(notes)} slides to Presentation.pdf and Presentation.pptx")


DEMO_URL = "http://localhost:8000/?asin=B002QKZLZ6&q=does%20this%20fit%20the%20voyager%20legend&compare=1"
# Stage directions printed in a box on specific slides of the reading script (matched by slide title).
ACTIONS = {
    "The app (live demo)": "Optional: switch to the browser tab with the app already open "
                           "(compare view of the Voyager Legend question) and point at the red S0 badge and the green S1–S3 badges. "
                           "Otherwise just talk over the screenshot.",
    "Thank you · Live demo": "LIVE DEMO (about 2 minutes):<br>"
                             "1. Switch to the browser tab: <b>" + DEMO_URL.replace("&", "&amp;") + "</b><br>"
                             "2. Point out: S0 says \"No\" with a red <i>model knowledge only</i> badge; S1–S3 say \"Yes\" with a green badge. "
                             "Click <i>Evidence</i> under S3 and show the highlighted (cited) review.<br>"
                             "3. Click any product on the left, click one of its grey example questions, press <b>Ask</b>.<br>"
                             "4. Open <b>localhost:8000/monitor</b> to show the live monitoring dashboard.<br>"
                             "5. Say: \"That is the project. Thank you, I am happy to take questions.\"",
}

SCRIPT_CSS = """
@page { size: A4; margin: 14mm 16mm; }
body { font-family: -apple-system, "Helvetica Neue", Arial, sans-serif; color: #14212b; margin: 0; }
.page { page-break-after: always; display: flex; flex-direction: column; min-height: 268mm; }
.head { display: flex; justify-content: space-between; align-items: baseline; border-bottom: 2px solid #1f6fa8; padding-bottom: 4pt; margin-bottom: 8pt; }
.head .n { font-size: 20pt; font-weight: 800; color: #1f6fa8; }
.head .t { font-size: 13pt; font-weight: 700; flex: 1; margin-left: 12pt; }
.head .time { font-size: 11pt; color: #5d6b78; }
.sec { font-size: 9.5pt; letter-spacing: .1em; text-transform: uppercase; color: #d9702a; font-weight: 700; margin-bottom: 6pt; }
img { width: 72%; display: block; margin: 0 auto 12pt; border: 1px solid #dfe5ea; border-radius: 4pt; }
.say { font-size: 17pt; line-height: 1.6; }
.action { border: 2px solid #d9702a; background: #fbeee4; border-radius: 6pt; padding: 8pt 12pt; font-size: 12.5pt; line-height: 1.55; margin-top: 12pt; }
.action b.k { color: #d9702a; }
.action b { overflow-wrap: anywhere; }
.next { margin-top: auto; padding-top: 10pt; font-size: 11pt; color: #5d6b78; border-top: 1px dashed #c9d2da; }
.cover h1 { font-size: 26pt; margin: 40mm 0 8pt; }
.cover p, .cover li { font-size: 13.5pt; line-height: 1.6; }
"""


def script_pdf(source):
    """Reading script as a PDF: one page per slide (slide image + the exact words to say + next-slide cue)."""
    slides = re.findall(r'<section class="slide[^"]*"[^>]*data-section="([^"]*)"[^>]*data-title="([^"]*)"[^>]*>(.*?)</section>', source, re.S)
    deck = (OUT / "Presentation.html").as_uri()
    total_words = 0
    pages = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, (sec, title, body) in enumerate(slides, 1):
            png = Path(tmp) / f"s{i}.png"
            subprocess.run([CHROME, "--headless", "--disable-gpu", "--hide-scrollbars", "--window-size=1280,720",
                            "--virtual-time-budget=1500", f"--screenshot={png}", f"{deck}?export=1#{i}"],
                           check=True, capture_output=True)
            note = re.search(r'<div class="notes">(.*?)</div>', body, re.S)
            speech = html.unescape(re.sub(r"<[^>]+>", "", note.group(1))).strip() if note else ""
            words = len(speech.split()); total_words += words
            seconds = max(5, round(words / 140 * 60 / 5) * 5)
            title_t, sec_t = html.unescape(title), html.unescape(sec)
            action = ACTIONS.get(title_t)
            nxt = f"Next → slide {i + 1}: {html.unescape(slides[i][1])}" if i < len(slides) else "End of presentation"
            pages.append(f"""<div class="page">
  <div class="head"><span class="n">{i}</span><span class="t">{html.escape(title_t)}</span><span class="time">~{seconds} s</span></div>
  <div class="sec">{html.escape(sec_t)}</div>
  <img src="data:image/png;base64,{base64.b64encode(png.read_bytes()).decode()}">
  <div class="say">{html.escape(speech)}</div>
  {f'<div class="action"><b class="k">DO:</b> {action}</div>' if action else ''}
  <div class="next">{html.escape(nxt)}</div>
</div>""")
            print(f"  page {i}/{len(slides)}", end="\r")
    cover = f"""<div class="page cover">
  <h1>Presentation Script</h1>
  <p><b>Answering Amazon Customer Questions with RAG</b><br>Yash Goyal · Enrollment No. 230048</p>
  <p>{len(slides)} slides · about {total_words:,} words · roughly {round(total_words / 140)} minutes at a calm pace.</p>
  <ul>
    <li>One page per slide: the slide is shown at the top, read the large text underneath word for word.</li>
    <li>Orange <b>DO</b> boxes tell you what to click during the live demo.</li>
    <li>Before you start: run <b>uvicorn app.main:app --port 8000</b> and open the demo link in a browser tab.</li>
    <li>Slides: open <b>M6_Final_Delivery/Presentation.html</b>, press <b>F</b> for fullscreen, <b>→</b> for the next slide.</li>
    <li>Short on time? Skip the dark section-divider slides (M1–M6) and slide 8 (Feasibility).</li>
  </ul>
</div>"""
    html_path = OUT / "_script_tmp.html"
    html_path.write_text(f"<!doctype html><html><head><meta charset='utf-8'><style>{SCRIPT_CSS}</style></head><body>{cover}{''.join(pages)}</body></html>")
    subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={OUT / 'Presentation_Script.pdf'}", html_path.as_uri()], check=True, capture_output=True)
    html_path.unlink()
    print(f"\nbuilt Presentation_Script.pdf ({len(slides) + 1} pages)")


if __name__ == "__main__":
    source = build_html()
    notes = build_script(source)
    print(f"built Presentation.html and Presentation_Script.md ({len(notes)} slides)")
    if "--export" in sys.argv:
        export(notes)
    if "--script-pdf" in sys.argv:
        script_pdf(source)
