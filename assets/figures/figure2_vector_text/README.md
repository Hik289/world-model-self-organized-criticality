# Figure 2: selectable vector text

All 87 lettering elements are visible, selectable text in the PDF and standalone SVG, including formulas, rank numbers, and ellipses. The original diagram remains a lossless raster background. Fonts are embedded in the exported files.

This label manifest preserves this source image's original wording and formulas. The paper and repository source images already differ at the allocation title, motivation label, and allocation formula; each exported version retains its own source text.

Only lettering and its anti-aliasing halo are masked. The remaining background pixels are unchanged. Pixel checks cover 17 protected illustration/frame regions, and source-size PDF rendering has no changes outside text regions and a one-pixel anti-aliasing margin.

## Rebuild

Install `requirements.txt`. Supply Arial, Arial Narrow, Times New Roman, and DejaVu Math TeX Gyre font files locally. Standard macOS supplemental fonts are detected; use `CTMC_FONT_DIR` and `CTMC_MATH_FONT` for another installation. Full font files are not redistributed.

From the project/repository root:

```sh
python assets/figures/figure2_vector_text/build_vector_text.py \
  --source assets/figures/figure2_ctmc_memory_audit.png \
  --out /tmp/ctmc-figure2
```

The builder writes PDF, SVG, a cleaned background, glyph mask, layout metadata, and a preservation report. The original PNG is retained unchanged.
