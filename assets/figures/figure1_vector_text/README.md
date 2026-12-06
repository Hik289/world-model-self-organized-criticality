# Figure 1: selectable vector text

The original artwork is retained as a lossless raster background. All 66 lettering elements, including formulas and rank numbers, are visible text with embedded fonts in the PDF and standalone SVG. The SVG contains embedded WOFF font subsets and the PDF includes Unicode mappings for mathematical characters.

The existing `figure1_ctmc_agent_loop.png` is the immutable source. The builder masks lettering and its anti-aliasing halo, interpolates the local fill only within those masks, and typesets the replacement at the original locations. Every background pixel outside the masks remains unchanged. Document-icon strokes, arrows, illustrations, and frames are artwork and remain raster.

## Rebuild

Install the packages listed in `requirements.txt`. Supply Arial, Arial Narrow, Times New Roman, and DejaVu Math TeX Gyre font files locally; full font files are not redistributed. On macOS the standard supplemental font folder is used. Set `CTMC_FONT_DIR` and `CTMC_MATH_FONT` to use another installation.

From the repository root:

```sh
python assets/figures/figure1_vector_text/build_vector_text.py \
  --source assets/figures/figure1_ctmc_agent_loop.png \
  --out /tmp/ctmc-figure1
```

The builder writes the PDF, SVG, cleaned background, glyph mask, layout metadata, and a preservation report. A source-size render has no pixel changes outside text regions and their one-pixel anti-aliasing margin.
