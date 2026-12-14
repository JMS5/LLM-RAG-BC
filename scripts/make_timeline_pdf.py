"""Build a synthetic PDF with a graphical timeline whose labels are native text.

A test fixture for text that Docling files under a picture. Three pages:

  1. ordinary prose (control)
  2. timeline drawn with vector shapes + native text labels
  3. same timeline, but the shapes are an embedded raster image and the labels
     are native text drawn on top (typical of PowerPoint / design-tool exports)

Usage (PyMuPDF isn't a project dependency, so uv adds it for this run only):
    uv run --no-project --with pymupdf python scripts/make_timeline_pdf.py base/timeline-test.pdf
"""

import sys

import fitz  # PyMuPDF

OUT = sys.argv[1] if len(sys.argv) > 1 else "base/timeline-test.pdf"
W, H = 595, 842  # A4 points

EVENTS = [
    ("Q1", "Jan 15, 2026", "Pilot launched in two regional offices"),
    ("Q2", "Apr 02, 2026", "Throughput up 18% after queue redesign"),
    ("Q3", "Jul 21, 2026", "Error rate below 0.5% target"),
    ("Q4", "Oct 30, 2026", "National rollout completed on schedule"),
]

PROSE = (
    "This report summarises the programme's results for the year. The sections "
    "below describe the operational changes, the measured outcomes and the next "
    "steps agreed by the steering committee. Figures are preliminary and will be "
    "revised when the audited numbers are published in the first quarter."
)


def draw_shapes(page, top):
    """Band, axis, milestone circles and cards: the 'graphic' part."""
    page.draw_rect(fitz.Rect(50, top, W - 50, top + 230), color=None, fill=(0.93, 0.96, 1.0))
    y = top + 60
    page.draw_line((70, y), (W - 70, y), color=(0.15, 0.35, 0.75), width=4)
    step = (W - 140) / (len(EVENTS) - 1)
    for i in range(len(EVENTS)):
        x = 70 + i * step
        page.draw_circle((x, y), 11, color=(1, 1, 1), fill=(0.15, 0.35, 0.75), width=2)
        page.draw_rect(fitz.Rect(x - 55, y + 25, x + 55, y + 160), color=(0.6, 0.7, 0.9),
                       fill=(1, 1, 1), width=1, radius=0.08)
    return y, step


def draw_labels(page, y, step):
    for i, (q, date, desc) in enumerate(EVENTS):
        x = 70 + i * step
        page.insert_text((x - 8, y - 20), q, fontsize=13, fontname="hebo", color=(0.15, 0.35, 0.75))
        page.insert_textbox(fitz.Rect(x - 50, y + 32, x + 50, y + 50), date, fontsize=9,
                            fontname="hebo", align=fitz.TEXT_ALIGN_CENTER)
        page.insert_textbox(fitz.Rect(x - 50, y + 52, x + 50, y + 155), desc, fontsize=9,
                            fontname="helv", align=fitz.TEXT_ALIGN_CENTER)


def heading_and_prose(page, title):
    page.insert_text((50, 80), title, fontsize=18, fontname="hebo")
    page.insert_textbox(fitz.Rect(50, 95, W - 50, 190), PROSE, fontsize=11, fontname="helv")


doc = fitz.open()

p1 = doc.new_page(width=W, height=H)
heading_and_prose(p1, "Annual Programme Report")
p1.insert_textbox(fitz.Rect(50, 200, W - 50, 400), PROSE + " " + PROSE, fontsize=11, fontname="helv")

p2 = doc.new_page(width=W, height=H)
heading_and_prose(p2, "Performance Achievement Timeline")
y, step = draw_shapes(p2, 210)
draw_labels(p2, y, step)
p2.insert_textbox(fitz.Rect(50, 470, W - 50, 600), "After the timeline. " + PROSE, fontsize=11, fontname="helv")

# Page 3: rasterise the shapes on a scratch page, embed as an image, then add native text.
scratch = fitz.open()
sp = scratch.new_page(width=W, height=H)
y3, step3 = draw_shapes(sp, 210)
clip = fitz.Rect(50, 210, W - 50, 440)
png = sp.get_pixmap(clip=clip, dpi=150).tobytes("png")
p3 = doc.new_page(width=W, height=H)
heading_and_prose(p3, "Performance Achievement Timeline (raster background)")
p3.insert_image(clip, stream=png)
draw_labels(p3, y3, step3)
p3.insert_textbox(fitz.Rect(50, 470, W - 50, 600), "After the timeline. " + PROSE, fontsize=11, fontname="helv")

doc.save(OUT)
print("wrote", OUT)
for i, page in enumerate(doc, start=1):
    words = page.get_text("words")
    print(f"page {i}: {len(words)} native words; has 'Q3': {any(w[4] == 'Q3' for w in words)}")
