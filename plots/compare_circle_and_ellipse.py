"""Assemble a vector 3+2 panel comparison from the original circle and ellipse PDFs."""

from pathlib import Path

import pymupdf as fitz

root = Path(__file__).resolve().parents[1] / "report/generated"

with fitz.open(root / "capture_10kg.pdf") as circle, fitz.open(
    root / "ellipse_48kg_capture_comparison.pdf"
) as ellipse, fitz.open() as out:
    page = out.new_page(width=515.52, height=320)
    # Keep the shared legend unchanged.
    legend = fitz.Rect(78, 0, 440, 16)
    page.show_pdf_page(legend, circle, 0, clip=legend)

    def panel(source, crop, target, title):
        target = fitz.Rect(target)
        page.show_pdf_page(target, source, 0, clip=fitz.Rect(crop))
        font_size = 8.2
        label_width = fitz.get_text_length(title, fontname="tiro", fontsize=font_size)
        page.insert_text(
            ((target.x0 + target.x1 - label_width) / 2, target.y0 - 3),
            title,
            fontsize=font_size,
            fontname="tiro",
        )

    panel(circle, (59, 17, 211, 164), (1, 31, 165, 169), "(a) 10 kg circle: path")
    panel(ellipse, (0, 26, 258, 162), (168, 31, 341, 169), "(b) 48 kg ellipse: path")
    panel(
        circle,
        (264, 17, 514, 163),
        (344, 31, 515, 169),
        "(c) 10 kg circle: tracking error",
    )
    panel(
        circle, (0, 167, 259, 315), (0, 183, 258, 319), "(d) 10 kg circle: base angle"
    )
    panel(
        ellipse,
        (261, 18, 515, 164),
        (260, 183, 515, 319),
        "(e) 48 kg ellipse: tracking error",
    )
    out.save(root / "capture_circle_ellipse.pdf")
