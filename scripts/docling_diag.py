"""Docling per-page diagnostic: what did Docling see, and where did each text go?

Usage (from the repo root; in WSL on this machine, see notebooks/run_lab_wsl.sh):
    uv run --group build python scripts/docling_diag.py FILE.pdf [--pages 2,3]
        [--ocr] [--ocr-full-page] [--no-tables] [--backend docling_parse|pypdfium2]

For each requested page it prints four views, from rawest to final:
  1. text layer  - native text cells the PDF backend extracted (before layout)
  2. clusters    - layout model regions after postprocessing, with the cells
                   assigned to each and child clusters nested inside pictures/tables
  3. items       - DoclingDocument items (TextItem, SectionHeaderItem, PictureItem,
                   TableItem...), walked WITH traverse_pictures=True, flagging
                   items that only exist as children of a PictureItem
  4. markdown    - the page as Markdown with picture text "skip" (Docling's
                   default) and "include" (this project's default, see
                   docling_pictures.py)

How to read it:
  - a phrase missing from [1]         -> extraction: no text layer there (text
                                         drawn as shapes, scanned page); try --ocr
  - in [1], under a picture in [2]/[3] -> serialization: fixed by "include"
  - in [1], picture cluster has cells but no child items in [2]
                                       -> flagged below; "include" can't see it

Read-only: it does not change how the project parses documents.
"""

import argparse
import sys
import time

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import OcrMode, PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import PictureItem, TableItem, TextItem

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from docling_pictures import docling_markdown  # noqa: E402


def short(text, n=70):
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[: n - 1] + "…"


def fmt_bbox(b):
    return f"({b.l:6.1f},{b.t:6.1f},{b.r:6.1f},{b.b:6.1f})"


def build_converter(args):
    opts = PdfPipelineOptions(
        do_ocr=args.ocr or args.ocr_full_page,
        do_table_structure=not args.no_tables,
        generate_parsed_pages=True,  # keep the text layer for view 1
    )
    if args.ocr_full_page:
        opts.ocr_options.mode = OcrMode.FULL_PAGE
    fmt = {"pipeline_options": opts}
    if args.backend == "pypdfium2":
        from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend

        fmt["backend"] = PyPdfiumDocumentBackend
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(**fmt)})


def picture_descendants(doc):
    """self_ref -> picture self_ref, for every item that lives under a PictureItem."""
    owner = {}
    for item, _ in doc.iterate_items(with_groups=True, traverse_pictures=True):
        if isinstance(item, PictureItem):
            stack = list(item.children)
            while stack:
                child = stack.pop().resolve(doc)
                owner[child.self_ref] = item.self_ref
                stack.extend(getattr(child, "children", []))
    return owner


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--pages", default="")
    ap.add_argument("--ocr", action="store_true")
    ap.add_argument("--ocr-full-page", action="store_true")
    ap.add_argument("--no-tables", action="store_true")
    ap.add_argument("--backend", default="docling_parse", choices=["docling_parse", "pypdfium2"])
    ap.add_argument("--max-cells", type=int, default=12)
    args = ap.parse_args()

    t0 = time.perf_counter()
    res = build_converter(args).convert(args.pdf)
    doc = res.document
    print(f"# {args.pdf}  backend={args.backend} ocr={args.ocr} full_page_ocr={args.ocr_full_page} "
          f"tables={not args.no_tables}  ({time.perf_counter() - t0:.1f}s)")

    wanted = {int(p) for p in args.pages.split(",") if p} or {p.page_no for p in res.pages}
    in_picture = picture_descendants(doc)

    for page in res.pages:
        page_no = page.page_no  # already 1-based
        if page_no not in wanted:
            continue
        print(f"\n{'=' * 30} page {page_no} {'=' * 30}")

        # 1. text layer
        cells = []
        if page.parsed_page is not None:
            cells = [c for c in page.parsed_page.textline_cells if c.text.strip()]
        ocr_cells = [c for c in cells if getattr(c, "from_ocr", False)]
        print(f"\n[1] text layer: {len(cells)} text-line cells ({len(ocr_cells)} from OCR)")
        for c in cells[: args.max_cells]:
            print(f"    {fmt_bbox(c.rect.to_bounding_box())} {short(c.text, 60)!r}")
        if len(cells) > args.max_cells:
            print(f"    … {len(cells) - args.max_cells} more")

        # 2. layout clusters
        clusters = page.predictions.layout.clusters if page.predictions.layout else []
        print(f"\n[2] layout clusters: {len(clusters)}")
        for cl in clusters:
            print(f"    {cl.label.value:<15} conf={cl.confidence:.2f} {fmt_bbox(cl.bbox)} "
                  f"cells={len(cl.cells):<3} {short(' '.join(c.text for c in cl.cells), 50)!r}")
            for ch in cl.children:
                print(f"      └ child {ch.label.value:<12} {fmt_bbox(ch.bbox)} "
                      f"{short(' '.join(c.text for c in ch.cells), 50)!r}")
            if cl.label.value == "picture" and cl.cells:
                in_children = {c.index for ch in cl.children for c in ch.cells}
                loose = [c for c in cl.cells if c.index not in in_children and c.text.strip()]
                if loose:
                    print(f"      ! {len(loose)} text cells in this picture belong to no child item; "
                          f"they won't reach Markdown or chunks: "
                          f"{short(' '.join(c.text for c in loose), 60)!r}")

        # 3. document items
        print("\n[3] document items (traverse_pictures=True; '*' = only reachable inside a picture)")
        hidden_chars = 0
        for item, level in doc.iterate_items(page_no=page_no, traverse_pictures=True):
            prov = item.prov[0] if getattr(item, "prov", None) else None
            bbox = fmt_bbox(prov.bbox.to_top_left_origin(page.size.height)) if prov else " " * 31
            mark = "*" if item.self_ref in in_picture else " "
            kind = type(item).__name__
            if isinstance(item, TableItem):
                text = f"[table {item.data.num_rows}x{item.data.num_cols}]"
            elif isinstance(item, PictureItem):
                text = f"[picture, {len(item.children)} children]"
            else:
                text = getattr(item, "text", "")
            if mark == "*" and isinstance(item, TextItem):
                hidden_chars += len(item.text)
            print(f"  {mark} {kind:<18} {item.label.value:<15} {bbox} {short(text, 55)!r}")

        # 4. markdown
        md_skip = docling_markdown(doc, page_no, "skip")
        md_incl = docling_markdown(doc, page_no, "include")
        print(f"\n[4] markdown: skip {len(md_skip)} chars, include {len(md_incl)} chars; "
              f"text inside pictures: {hidden_chars} chars")
        print("---- skip (Docling default) ----\n" + md_skip)
        if md_incl != md_skip:
            print("---- include (this project's default) ----\n" + md_incl)


if __name__ == "__main__":
    sys.exit(main())
