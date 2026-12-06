#!/usr/bin/env python3
"""Replace Figure 1's raster lettering with visible, selectable PDF/SVG text.

The source PNG is immutable. Only glyph masks are inpainted; every other
background pixel is retained exactly. PDF fonts and SVG WOFF subsets are
embedded, including the Unicode mappings for the calligraphic math letters.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
from pathlib import Path
import re
import sys
from xml.sax.saxutils import escape

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
from fontTools import subset
from fontTools.pens.boundsPen import BoundsPen
from fontTools.ttLib import TTFont as FontFile
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase import ttfonts
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas


def unicode_cmap_fix():
    original = ttfonts.makeToUnicodeCMap

    def make_map(name, values):
        cmap = original(name, values)
        return re.sub(
            r"(?m)^(<[0-9A-F]+>) <([0-9A-F]{5,6})>$",
            lambda m: m[1] + " <" + chr(int(m[2], 16)).encode("utf-16-be").hex().upper() + ">",
            cmap,
        )
    ttfonts.makeToUnicodeCMap = make_map


class Face:
    def __init__(self, name, path):
        self.name, self.path = name, Path(path)
        self.font = FontFile(self.path)
        self.cmap = self.font.getBestCmap()
        self.glyphs = self.font.getGlyphSet()
        self.units = self.font["head"].unitsPerEm
        self.bounds = {}
        self.used = set()
        pdfmetrics.registerFont(TTFont(name, str(self.path)))

    def measure(self, text):
        x = 0.0
        boxes = []
        for ch in text:
            if ord(ch) not in self.cmap:
                raise ValueError(f"Missing glyph {ch!r} in {self.path.name}")
            self.used.add(ch)
            glyph = self.cmap[ord(ch)]
            if glyph not in self.bounds:
                pen = BoundsPen(self.glyphs)
                self.glyphs[glyph].draw(pen)
                self.bounds[glyph] = pen.bounds
            b = self.bounds[glyph]
            if b:
                boxes.append((x + b[0] / self.units, b[1] / self.units,
                              x + b[2] / self.units, b[3] / self.units))
            x += self.font["hmtx"].metrics[glyph][0] / self.units
        return x, boxes

    def svg_font(self):
        font = FontFile(self.path)
        opts = subset.Options()
        opts.layout_features = []
        tool = subset.Subsetter(options=opts)
        tool.populate(text="".join(sorted(self.used)))
        tool.subset(font)
        font.flavor = "woff"
        stream = io.BytesIO()
        font.save(stream)
        payload = base64.b64encode(stream.getvalue()).decode()
        return (f"@font-face{{font-family:'{self.name}';src:url(data:font/woff;base64,"
                f"{payload}) format('woff');font-weight:normal;font-style:normal;}}")


def find_fonts():
    directory = Path(os.environ.get("CTMC_FONT_DIR", "/System/Library/Fonts/Supplemental"))
    math_candidates = [
        os.environ.get("CTMC_MATH_FONT", ""),
        "/usr/share/fonts/truetype/dejavu/DejaVuMathTeXGyre.ttf",
        str(Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies/native/"
            "libreoffice-headless/libreoffice/LibreOfficeDev.app/Contents/Resources/fonts/truetype/DejaVuMathTeXGyre.ttf"),
    ]
    math_path = next((Path(p) for p in math_candidates if p and Path(p).is_file()), None)
    if math_path is None:
        raise FileNotFoundError("Set CTMC_MATH_FONT to DejaVuMathTeXGyre.ttf")
    return {
        "Arial": Face("CTMCArial", directory / "Arial.ttf"),
        "Bold": Face("CTMCArialBold", directory / "Arial Bold.ttf"),
        "Narrow": Face("CTMCArialNarrow", directory / "Arial Narrow.ttf"),
        "NarrowBold": Face("CTMCArialNarrowBold", directory / "Arial Narrow Bold.ttf"),
        "Roman": Face("CTMCTimes", directory / "Times New Roman.ttf"),
        "Italic": Face("CTMCTimesItalic", directory / "Times New Roman Italic.ttf"),
        "Math": Face("CTMCMath", math_path),
    }


def r(text, face="Italic", size=1.0, dy=0.0):
    return {"text": text, "face": face, "size": size, "dy": dy}


def sub(text):
    return r(text, size=0.65, dy=-0.21)


def sw(suffix=None):
    result = [r("𝒲", "Math")]
    if suffix:
        result.append(sub(suffix))
    return result


def state(letter="s", suffix="t+1"):
    return [r(letter), sub(suffix)]


def runs_for(item):
    key = item["id"]
    bold = "bold" in item["font_style"]
    primary = "Bold" if bold else "Narrow"
    if key in {"ocr_19", "ocr_24", "ocr_28", "ocr_29", "ocr_31", "ocr_32",
               "ocr_33", "ocr_36", "ocr_37", "ocr_38", "ocr_44", "ocr_45",
               "ocr_47", "ocr_49", "ocr_52"}:
        primary = "NarrowBold"
    if key in {"ocr_00", "ocr_01", "ocr_02", "ocr_13", "ocr_14", "ocr_15",
               "ocr_17", "ocr_21", "ocr_25", "ocr_41", "ocr_43", "ocr_10"}:
        primary = "Bold"
    if key == "ocr_04":
        return [r("Structured memory ", "NarrowBold")] + sw("t")
    if key == "ocr_05":
        return [r("State-aware top-", "Narrow"), r("k")]
    if key == "ocr_11":
        return [r("Write transition to ", "Narrow")] + sw("t")
    if key == "ocr_16":
        return [r("Core + tail context ", "Narrow"), r("C"), sub("t")]
    if key in {"ocr_22", "ocr_26"}:
        return [r("(from ", "Narrow")] + sw("core" if key == "ocr_22" else "tail") + [r(")", "Narrow")]
    if key == "ocr_23":
        return sw() + [r(" = ", "Roman")] + sw("core") + [r(" ∪ ", "Math")] + sw("tail")
    if key == "ocr_24":
        return [r("Allocation exponent ", "NarrowBold"), r("τ")]
    if key == "ocr_27":
        return [r("ω"), sub("t"), r("(", "Roman"), r("r"), r("; ", "Roman"),
                r("τ"), r(") ", "Roman"), r("∝", "Math"), r(" r"), r("−τ", size=0.64, dy=0.45)]
    if key == "ocr_30":
        return [r("Predict ", "Narrow")] + state("ŝ")
    if key == "ocr_35":
        return [r("(", "Roman")] + state("s", "t") + [r(", ", "Roman")] + state("a", "t") + [r(", ", "Roman")] + state() + [r(")", "Roman")]
    if key == "ocr_44":
        return [r("Action ", "NarrowBold")] + state("a", "t")
    if key == "ocr_46":
        return state("o")
    if key in {"ocr_48", "ocr_51"}:
        return state()
    if key == "math_state_action":
        return state("s", "t") + [r(", ", "Roman")] + state("a", "t")
    if key in {"prediction_error_math", "logged_error_math"}:
        return [r("E"), sub("t")]
    if key.startswith("rank_"):
        return [r(item["text"], "Bold")]
    if "ellipsis" in key:
        return [r(item["text"], "Math" if item["text"] == "⋮" else "Roman")]
    return [r(item["text"], primary)]


def prepare_labels(raw, inventory):
    h, w = raw.shape[:2]
    master = np.zeros((h, w), np.uint8)
    union = np.zeros_like(master)
    prepared = []
    for item in inventory["items"]:
        x0, y0, x1, y1 = item["bbox"]
        center_y = (y0 + y1) / 2
        left, right = x0, x1
        x0, y0 = max(0, int(np.floor(x0)) - 3), max(0, int(np.floor(y0)) - 3)
        x1, y1 = min(w, int(np.ceil(x1)) + 3), min(h, int(np.ceil(y1)) + 3)
        # OCR rectangles can overlap adjacent lines. Split at their midline so
        # a descender from one line cannot stretch the next line's typography.
        for other in inventory["items"]:
            if other["id"] == item["id"]:
                continue
            a, b, c, d = other["bbox"]
            overlap = min(right, c) - max(left, a)
            other_center = (b + d) / 2
            if overlap > 0.4 * min(right - left, c - a) and 1 < abs(other_center - center_y) < 36:
                split = int(round((center_y + other_center) / 2))
                if other_center < center_y:
                    y0 = max(y0, split)
                else:
                    y1 = min(y1, split)
        if item["id"] == "ocr_04":
            x1 = 287  # keep the right outline of the structured-memory panel
            y1 = 264  # memory-cylinder artwork begins immediately below
        if item["id"] == "ocr_09":
            x1 = 271
        if item["id"] == "ocr_26":
            y1 = 365  # document icon begins at y=367 below this line
        if item["id"] == "ocr_27":
            y1 = 427  # keep the green panel border below the equation
        if item["id"] == "ocr_45":
            x1 = 1680  # environment outline starts at x=1682
        if item["id"] == "ocr_49":
            y1 = 533  # document icon starts directly below this title
        if item["id"] == "ocr_31":
            y1 = 539  # keep the red scales above their central stem
        if item["id"] == "ocr_13":
            y0 = 48  # include the white anti-aliasing halo of the main title
        roi = raw[y0:y1, x0:x1]
        lum = np.dot(roi[..., :3], [0.299, 0.587, 0.114])
        if item["id"] == "rank_1":
            ink = (roi.min(axis=2) > 210)
            color = [255, 255, 255]
        else:
            cutoff = min(165.0, float(np.percentile(lum, 85)) - 45.0)
            ink = lum < cutoff
            if not ink.any():
                raise ValueError(f"No text ink for {item['id']}")
            values = roi[ink]
            dark = values[np.dot(values, [0.299, 0.587, 0.114]) <= np.percentile(lum[ink], 35)]
            color = np.median(dark, axis=0).round().astype(int).tolist()
        ys, xs = np.where(ink)
        glyph_box = [int(xs.min() + x0), int(ys.min() + y0), int(xs.max() + x0 + 1), int(ys.max() + y0 + 1)]
        grown = cv2.dilate(ink.astype(np.uint8), np.ones((9, 9), np.uint8))
        master[y0:y1, x0:x1] |= grown * 255
        union[y0:y1, x0:x1] = 255
        prepared.append({**item, "glyph_bbox": glyph_box, "mask_bbox": [x0, y0, x1, y1],
                         "color": color, "runs": runs_for(item)})
    # Smooth, normalized interpolation preserves the pastel fills without the
    # bright speckling produced by fast-marching inpainting on anti-aliased ink.
    cleaned = raw.copy()
    for item in prepared:
        x0, y0, x1, y1 = item["mask_bbox"]
        X0, Y0 = max(0, x0 - 14), max(0, y0 - 14)
        X1, Y1 = min(w, x1 + 14), min(h, y1 + 14)
        patch = raw[Y0:Y1, X0:X1].astype(float)
        masked = master[Y0:Y1, X0:X1] > 0
        target = np.zeros(masked.shape, bool)
        target[y0-Y0:y1-Y0, x0-X0:x1-X0] = masked[y0-Y0:y1-Y0, x0-X0:x1-X0]
        L = patch @ np.array([0.299, 0.587, 0.114])
        inner_L = L[y0-Y0:y1-Y0, x0-X0:x1-X0]
        if item["id"] == "rank_1":
            background_lum = np.percentile(inner_L, 30)
            known = ~masked & (np.abs(L - background_lum) < 30)
        else:
            background_lum = np.percentile(inner_L, 85)
            known = ~masked & (L > background_lum - 28)
        weight = ndimage.gaussian_filter(known.astype(float), 5)
        values = np.stack([ndimage.gaussian_filter(patch[..., c] * known, 5)
                           for c in range(3)], axis=-1) / np.maximum(weight[..., None], 1e-9)
        safe = target & (weight > 0.005)
        result = cleaned[Y0:Y1, X0:X1]
        result[safe] = np.clip(values[safe], 0, 255).round().astype(np.uint8)
        rest = target & ~safe
        if rest.any():
            result[rest] = np.median(patch[known], axis=0).round().astype(np.uint8)
    if np.any(cleaned[master == 0] != raw[master == 0]):
        raise AssertionError("A non-mask background pixel changed")
    return cleaned, master, union, prepared


def layout(item, faces, height):
    cursor = 0.0
    boxes, positioned = [], []
    for run in item["runs"]:
        face = faces[run["face"]]
        advance, bounds = face.measure(run["text"])
        positioned.append({**run, "x": cursor})
        for a, b, c, d in bounds:
            boxes.append((cursor + a * run["size"], run["dy"] + b * run["size"],
                          cursor + c * run["size"], run["dy"] + d * run["size"]))
        cursor += advance * run["size"]
    xmin, ymin = min(b[0] for b in boxes), min(b[1] for b in boxes)
    xmax, ymax = max(b[2] for b in boxes), max(b[3] for b in boxes)
    x0, y0, x1, y1 = item["glyph_bbox"]
    sx, sy = (x1 - x0) / (xmax - xmin), (y1 - y0) / (ymax - ymin)
    tx = x0 - xmin * sx
    ty_pdf = height - y1 - ymin * sy
    return positioned, sx, sy, tx, ty_pdf


def build(source, inventory_path, output):
    unicode_cmap_fix()
    output.mkdir(parents=True, exist_ok=True)
    raw = np.asarray(Image.open(source).convert("RGB"))
    inventory = json.loads(inventory_path.read_text())
    h, w = raw.shape[:2]
    if (w, h) != (inventory["width"], inventory["height"]):
        raise ValueError("Source image dimensions do not match the label inventory")
    cleaned, mask, union, labels = prepare_labels(raw, inventory)
    background = output / "figure1_background.png"
    Image.fromarray(cleaned).save(background)
    Image.fromarray(mask).save(output / "figure1_text_mask.png")
    Image.fromarray(union).save(output / "figure1_text_regions.png")
    faces = find_fonts()
    pdf = output / "figure1_ctmc_agent_loop.pdf"
    svg = output / "figure1_ctmc_agent_loop.svg"
    page_scale = 0.25
    canvas = Canvas(str(pdf), pagesize=(w * page_scale, h * page_scale), pageCompression=1)
    canvas.setTitle("CTMC agent loop — selectable vector text")
    canvas.setAuthor("Heavy-Tailed Memory Traces in Long-Horizon Language Agents")
    canvas.scale(page_scale, page_scale)
    canvas.drawImage(str(background), 0, 0, width=w, height=h)
    svg_groups = []
    for label in sorted(labels, key=lambda item: (item["glyph_bbox"][1], item["glyph_bbox"][0])):
        positioned, sx, sy, tx, ty_pdf = layout(label, faces, h)
        color = "#" + "".join(f"{v:02x}" for v in label["color"])
        canvas.saveState()
        canvas.translate(tx, ty_pdf)
        canvas.scale(sx, sy)
        canvas.setFillColorRGB(*[v / 255 for v in label["color"]])
        spans = []
        for run in positioned:
            face = faces[run["face"]]
            canvas.setFont(face.name, run["size"])
            canvas.drawString(run["x"], run["dy"], run["text"])
            spans.append(f'<tspan x="{run["x"]:.9f}" y="{-run["dy"]:.9f}" '
                         f'font-family="{face.name}" font-size="{run["size"]}">{escape(run["text"])}</tspan>')
        canvas.restoreState()
        svg_groups.append(f'<g id="{label["id"]}" transform="translate({tx:.9f} {h-ty_pdf:.9f}) scale({sx:.9f} {sy:.9f})">'
                          f'<text fill="{color}" xml:space="preserve">{"".join(spans)}</text></g>')
    canvas.showPage()
    canvas.save()
    png_data = base64.b64encode(background.read_bytes()).decode()
    font_css = "\n".join(face.svg_font() for face in faces.values() if face.used)
    svg.write_text(f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-labelledby="title desc">
<title id="title">CTMC agent loop</title>
<desc id="desc">Original Figure 1 artwork with visible, selectable vector lettering. All non-lettering pixels are preserved.</desc>
<defs><style><![CDATA[{font_css}
text{{font-kerning:none;font-variant-ligatures:none;text-rendering:geometricPrecision;white-space:pre;}}
]]></style></defs>
<image x="0" y="0" width="{w}" height="{h}" href="data:image/png;base64,{png_data}"/>
{"\n".join(svg_groups)}
</svg>
''')
    (output / "figure1_text_layout.json").write_text(json.dumps(labels, ensure_ascii=False, indent=2))
    report = {"source_size": [w, h], "visible_text_elements": len(labels),
              "modified_background_pixels": int((mask > 0).sum()),
              "background_pixels_unchanged_outside_mask": True,
              "pdf": pdf.name, "svg": svg.name}
    (output / "build_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--labels", type=Path, default=Path(__file__).with_name("labels.json"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.source, args.labels, args.out)
