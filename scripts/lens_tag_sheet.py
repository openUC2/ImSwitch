#!/usr/bin/env python3
"""Writes lens-tags.pdf: the stickers for the lenses of imswitch/_data/objectives.json, for A4.

    uv run --extra dev python scripts/lens_tag_sheet.py

A new lens gets a line in objectives.json with the next free number (up to 49), then this again. Print at 100 %.
The camera reads them with imswitch/imcontrol/model/lens_tags.py.
"""
import cv2
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfgen import canvas

from imswitch.imcontrol.model.lens_tags import DICTIONARY, TAG_MM
from imswitch.imcontrol.model.stage_limits import LENS_LIBRARY

WIDTH, HEIGHT = 7.0, 9.5        # of a sticker, mm: a white margin of one cell around the square, the number below
COPIES = 4                      # two for the lens, two spare ones
ROW = 13.0
HELP = [
    'Print at 100 % (no "fit to page"), matt, black on white. The line below must be exactly 50 mm long.',
    "Two stickers per lens, on its front or the slope of its barrel, on either side of the glass: not on the side of the",
    "next lens, the white margin left on. The number stands for the lens in ImSwitch: do not mix them up.",
]


def sticker(page, x, y, number):
    """The lower left corner is at (x, y), mm."""
    page.setStrokeGray(0.75)
    page.setLineWidth(0.15)
    page.rect(x * mm, y * mm, WIDTH * mm, HEIGHT * mm)
    page.setFillGray(0)
    cells = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(DICTIONARY), number, 6)
    cell, left, bottom = TAG_MM / 6, x + (WIDTH - TAG_MM) / 2, y + HEIGHT - 1 - TAG_MM
    page.rect(left * mm, bottom * mm, TAG_MM * mm, TAG_MM * mm, stroke=0, fill=1)
    page.setFillGray(1)
    for row, column in zip(*cells.nonzero()):
        page.rect((left + column * cell) * mm, (bottom + (5 - row) * cell) * mm, cell * mm, cell * mm, stroke=0, fill=1)
    page.setFillGray(0)
    page.setFont("Helvetica-Bold", 6.5)
    page.drawCentredString((x + WIDTH / 2) * mm, (y + 1) * mm, str(number))


def main(path="lens-tags.pdf"):
    top = A4[1] / mm
    page = canvas.Canvas(path, pagesize=A4)
    page.setTitle("Lens stickers")
    page.setFont("Helvetica-Bold", 13)
    page.drawString(15 * mm, (top - 16) * mm, "Lens stickers")
    page.setFont("Helvetica", 8.5)
    for line, text in enumerate(HELP):
        page.drawString(15 * mm, (top - 22 - 4.2 * line) * mm, text)
    y = top - 37
    page.setLineWidth(0.4)
    page.line(15 * mm, y * mm, 65 * mm, y * mm)
    for x in (15, 65):
        page.line(x * mm, (y - 1.5) * mm, x * mm, (y + 1.5) * mm)
    page.drawString(67 * mm, (y - 1) * mm, "50 mm")
    y -= 5
    for lens in LENS_LIBRARY:
        y -= ROW
        if y < 12:
            page.showPage()
            y = top - 15 - ROW
        for copy in range(COPIES):
            sticker(page, 15 + copy * (WIDTH + 1.5), y, lens["tag"])
        page.setFont("Helvetica", 9)
        name = lens["name"].replace("λ", "Lambda")      # not in the PDF's own fonts
        page.drawString(52 * mm, (y + 4) * mm, name)
        page.setFillGray(0.4)
        page.drawString((55 + pdfmetrics.stringWidth(name, "Helvetica", 9) / mm) * mm, (y + 4) * mm,
                        f"working distance {lens['workingDistanceMm']:g} mm")
        page.setFillGray(0)
    page.save()
    print(path)


if __name__ == "__main__":
    main()
