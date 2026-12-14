import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="RAG lab")


@app.cell
def _():
    import json
    import sys as _sys
    import time

    import altair as alt
    import marimo as mo
    import numpy as np
    import pandas as pd

    _sys.path.insert(0, str(mo.notebook_dir()))
    import raglab as rl

    return alt, json, mo, np, pd, rl, time


@app.cell
def _(mo):
    mo.md(r"""
    # RAG lab

    A hands-on bench for every stage of a **retrieval-augmented generation** pipeline:

    **PDF → parse → chunk → embed → index → retrieve → generate**

    Change one stage at a time and watch what happens to the chunks, the retrieved
    passages, the answer and the timings. Press **Add current run to the log** at the
    bottom to keep each setup's numbers side by side.

    Slow steps only run when you press their button: **Parse**, **Embed & index**
    and **Generate**. Everything else updates as you move the controls.
    """)


@app.cell
def _(json, mo):
    RUNS_FILE = mo.notebook_dir() / "runs.jsonl"
    _saved = []
    if RUNS_FILE.exists():
        _saved = [json.loads(_line) for _line in RUNS_FILE.read_text().splitlines() if _line.strip()]

    get_metrics, set_metrics = mo.state({})
    get_log, set_log = mo.state(_saved)
    return RUNS_FILE, get_log, get_metrics, set_log, set_metrics


@app.cell
def _(mo):
    mo.md(r"""
    ## 1 · Document

    Pick a PDF from `base/`, or drop your own below (it is saved into `base/`).

    **Parsing** turns the PDF into text. A PDF stores characters at positions on a
    page, not paragraphs or tables, so this step matters more than it looks:

    - **pypdf** reads the text layer line by line. Fast, but columns can get mixed
      and tables become loose numbers.
    - **Docling** runs a layout model on each page image to find headings,
      paragraphs and tables, then puts them in reading order. Much slower on a CPU,
      but it keeps the structure, which the Docling chunkers in step 3 use.

    **Text inside pictures** (Docling only). The layout model often labels a
    timeline, diagram or infographic as a *picture*. Docling still extracts the
    text in it, as child items of the picture, but by default its Markdown and its
    chunkers skip those children and show only `<!-- image -->`. **include** emits
    that text as one plain block after the placeholder, leaving out lines that are
    only numbers, dates or axis ticks: in a chart-heavy report like the Stability
    Report those are a quarter of the picture text and mean nothing out of their
    chart. **include all** keeps every line; **skip** is Docling's default. Switching it is fast: the layout model doesn't run again.

    *Try:* parse the Stability Report with both parsers and compare page previews
    that have tables or two columns. Then parse `timeline-test.pdf` with Docling,
    page 2, once with each picture setting.
    """)


@app.cell
def _(mo):
    upload = mo.ui.file(
        filetypes=[".pdf"], multiple=True, kind="area", label="Drop PDFs here to add them to base/"
    )
    return (upload,)


@app.cell
def _(mo, upload):
    BASE_DIR = mo.notebook_dir().parent / "base"
    BASE_DIR.mkdir(exist_ok=True)
    for _f in upload.value:
        (BASE_DIR / _f.name).write_bytes(_f.contents)

    _pdfs = sorted(BASE_DIR.glob("*.pdf"))
    _names = [p.name for p in _pdfs]
    _default = next((n for n in _names if n.startswith("copom")), _names[0] if _names else None)
    pdf_select = mo.ui.dropdown(
        options={p.name: str(p) for p in _pdfs}, value=_default, label="PDF"
    )
    mo.vstack([pdf_select, upload])
    return (pdf_select,)


@app.cell
def _(mo, pdf_select):
    # The original PDF, to compare against what each parser extracts below.
    mo.stop(pdf_select.value is None)
    from pathlib import Path as _Path

    _path = _Path(pdf_select.value)
    mo.vstack(
        [
            mo.md(f"**{_path.name}** · {_path.stat().st_size / 1e6:.1f} MB"),
            mo.pdf(src=_path, width="100%", height="70vh"),
        ]
    )


@app.cell
def _(mo, pdf_select, rl):
    mo.stop(pdf_select.value is None, mo.md("Add a PDF to `base/` first."))
    n_pages_total = rl.pdf_page_count(pdf_select.value)

    parse_form = (
        mo.md("{parser}\n\n{max_pages}\n\n{do_ocr}\n\n{do_tables}\n\n{picture_mode}")
        .batch(
            parser=mo.ui.radio(
                options={label: key for key, label in rl.PARSERS.items()},
                value=rl.PARSERS["pypdf"],
                label="**Parser**",
            ),
            max_pages=mo.ui.slider(
                1, n_pages_total, value=min(10, n_pages_total), show_value=True,
                label=f"**Pages to read** (of {n_pages_total})",
            ),
            do_ocr=mo.ui.checkbox(False, label="OCR (Docling only, for scanned pages; slow)"),
            do_tables=mo.ui.checkbox(True, label="Table structure (Docling only)"),
            picture_mode=mo.ui.radio(
                options={label: key for key, label in rl.PICTURE_TEXT.items()},
                value=rl.PICTURE_TEXT[rl.DEFAULT_PICTURE_TEXT],
                label="**Text inside pictures** (Docling only)",
            ),
        )
        .form(submit_button_label="Parse", bordered=True)
    )
    parse_form
    return (parse_form,)


@app.cell
def _(mo, parse_form, pdf_select, rl, set_metrics):
    mo.stop(parse_form.value is None, mo.md("_Choose the options and press **Parse**._"))
    _o = parse_form.value
    with mo.status.spinner(
        title=f"Parsing with {_o['parser']}…",
        subtitle="Docling downloads its layout models the first time.",
    ):
        parsed = rl.parse(
            pdf_select.value, _o["parser"], _o["max_pages"], _o["do_ocr"], _o["do_tables"],
            _o["picture_mode"],
        )
    _pics = (
        rl.picture_stats(parsed.docling_doc, parsed.picture_mode)
        if parsed.docling_doc is not None else None
    )

    set_metrics(
        lambda m: rl.update_stage(
            m,
            "parse",
            dict(
                pdf=pdf_select.selected_key,
                parser=parsed.parser,
                pages=len(parsed.pages),
                ocr=_o["do_ocr"],
                tables=_o["do_tables"],
                picture_text=parsed.picture_mode if _pics else None,
                pictures=_pics["pictures"] if _pics else None,
                picture_chars=_pics["chars"] if _pics else None,
                picture_chars_kept=_pics["chars_emitted"] if _pics else None,
                seconds=round(parsed.seconds, 2),
                s_per_page=round(parsed.seconds / max(1, len(parsed.pages)), 3),
            ),
        )
    )
    mo.hstack(
        [
            mo.stat(parsed.parser, label="Parser"),
            mo.stat(len(parsed.pages), label="Pages"),
            mo.stat(f"{parsed.n_chars:,}", label="Characters"),
            mo.stat(f"{parsed.seconds:.1f} s", label="Parse time",
                    caption=f"{parsed.seconds / max(1, len(parsed.pages)):.2f} s/page"),
            *(
                [mo.stat(_pics["pictures"], label="Pictures",
                         caption=f"{_pics['chars']:,} chars of text inside, "
                                 f"{_pics['chars_emitted']:,} kept")]
                if _pics else []
            ),
        ],
        justify="start",
    )
    return (parsed,)


@app.cell
def _(mo, parsed):
    preview_page = mo.ui.slider(
        steps=parsed.page_numbers, value=parsed.page_numbers[0], show_value=True,
        label="Preview page",
    )
    preview_page
    return (preview_page,)


@app.cell
def _(mo, parsed, preview_page):
    _text = parsed.pages[parsed.page_numbers.index(preview_page.value)]
    mo.accordion(
        {
            "Rendered": mo.md(_text) if parsed.parser == "docling" else mo.plain_text(_text),
            "Raw text": mo.plain_text(_text),
        },
        multiple=True,
    )


@app.cell
def _(mo):
    mo.md(r"""
    ### Compare parsers, page by page

    Parses the same pages with **pypdf** and **Docling**, using the options above,
    and compares them word by word. A plain diff would be mostly noise, because
    Docling writes Markdown and breaks lines differently, so both sides are reduced
    to words first: Markdown removed, hyphenated line breaks joined, case ignored.

    The table shows, for each page, how much of one parser's text the other also
    found. Low numbers point to the pages worth opening:

    - words **only pypdf** found are usually running headers, footers and page
      numbers (Docling drops those on purpose), or text Docling filed under a
      picture when pictures are set to *skip*;
    - words **only Docling** found are usually OCR'd text or text in pictures.

    Neither parser is the truth: the page image is. Results are cached, so once a
    parser has read the pages, comparing again is instant.
    """)
    return


@app.cell
def _(mo):
    compare_button = mo.ui.run_button(label="Compare pypdf and Docling")
    compare_button
    return (compare_button,)


@app.cell
def _(compare_button, mo, parse_form, pdf_select, rl):
    mo.stop(not compare_button.value, mo.md("_Press **Compare** to parse with both parsers._"))
    mo.stop(parse_form.value is None, mo.md("_Choose the parse options above first._"))
    _o = parse_form.value
    with mo.status.spinner(
        title="Parsing with pypdf and Docling…",
        subtitle="Instant if both have read these pages with these options.",
    ):
        cmp_a, cmp_b = (
            rl.parse(pdf_select.value, _p, _o["max_pages"], _o["do_ocr"], _o["do_tables"],
                     _o["picture_mode"])
            for _p in ("pypdf", "docling")
        )
    cmp_rows = rl.compare_pages(cmp_a, cmp_b)
    _cov = [
        (r["page"], r["docling has of pypdf"], r["pypdf has of docling"]) for r in cmp_rows
    ]
    mo.vstack(
        [
            mo.hstack(
                [
                    mo.stat(len(cmp_rows), label="Pages compared"),
                    mo.stat(
                        f"{sum(c[1] for c in _cov) / max(1, len(_cov)):.0%}",
                        label="Docling has of pypdf", caption="average share of pypdf's words",
                    ),
                    mo.stat(
                        f"{sum(c[2] for c in _cov) / max(1, len(_cov)):.0%}",
                        label="pypdf has of Docling", caption="average share of Docling's words",
                    ),
                ],
                justify="start",
            ),
            mo.ui.table(
                cmp_rows,
                selection=None,
                format_mapping={
                    "docling has of pypdf": "{:.0%}".format,
                    "pypdf has of docling": "{:.0%}".format,
                },
                wrapped_columns=["only pypdf", "only docling"],
                page_size=10,
                label="Per page (click a header to sort)",
            ),
        ]
    )
    return cmp_a, cmp_b, cmp_rows


@app.cell
def _(cmp_rows, mo):
    # Defaults to the page where the parsers disagree most.
    _labels = {
        f"p. {r['page']} · {r['docling has of pypdf']:.0%} / {r['pypdf has of docling']:.0%}": r
        for r in cmp_rows
    }
    cmp_page = mo.ui.dropdown(
        options={k: r["page"] for k, r in _labels.items()},
        value=min(
            _labels,
            key=lambda k: min(_labels[k]["docling has of pypdf"], _labels[k]["pypdf has of docling"]),
        ),
        label="Page (Docling has of pypdf / pypdf has of Docling)",
    )
    cmp_page
    return (cmp_page,)


@app.cell
def _(cmp_a, cmp_b, cmp_page, mo, pdf_select, rl):
    _n = cmp_page.value
    _ta = cmp_a.pages[cmp_a.page_numbers.index(_n)]
    _tb = cmp_b.pages[cmp_b.page_numbers.index(_n)]
    _box = (
        "white-space: pre-wrap; font-size: 0.8rem; line-height: 1.35; "
        "max-height: 75vh; overflow: auto; padding: 0.5rem; "
        "border: 1px solid var(--gray-6, #ddd); border-radius: 6px"
    )

    def _col(title, body):
        return mo.vstack([mo.md(f"**{title}**"), body], gap=0.25)

    mo.vstack(
        [
            mo.md(
                "<mark>Highlighted</mark> words are missing from the other parser's text "
                "(as many times as they're missing). Docling's column is its Markdown source."
            ),
            mo.hstack(
                [
                    _col("Page image", mo.image(rl.render_page(pdf_select.value, _n), width="100%")),
                    _col("pypdf", mo.Html(f'<div style="{_box}">{rl.highlight_unique(_ta, _tb)}</div>')),
                    _col("Docling", mo.Html(f'<div style="{_box}">{rl.highlight_unique(_tb, _ta)}</div>')),
                ],
                widths="equal",
                align="start",
                gap=1,
            ),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 2 · Embedding model

    An **embedding model** turns a text into a vector (a list of numbers) so that
    texts with similar meaning end up close together. Search then means finding
    the chunk vectors nearest to the question's vector.

    Two numbers to watch:

    - **Dimensions**: the vector's length. More dimensions can hold more nuance,
      but use more memory and make search slower.
    - **Max tokens**: the most text the model reads. **Anything longer is silently
      cut off**, so step 3 measures chunk sizes in this model's tokens.

    The model is chosen *before* chunking because the token-based chunkers use its
    tokenizer. *Try:* the app's MiniLM (128 tokens) against `multilingual-e5-small`
    (512 tokens) on the same chunks.
    """)


@app.cell
def _(mo, rl):
    embed_choice = mo.ui.dropdown(
        options=list(rl.EMBEDDING_MODELS), value=list(rl.EMBEDDING_MODELS)[0],
        label="Embedding model",
    )
    custom_model = mo.ui.text(
        placeholder="optional: any sentence-transformers id, e.g. BAAI/bge-small-en-v1.5",
        label="Custom model id", full_width=True,
    )
    mo.vstack([embed_choice, custom_model])
    return custom_model, embed_choice


@app.cell
def _(custom_model, embed_choice, mo, rl, set_metrics):
    _cfg = (
        dict(id=custom_model.value.strip())
        if custom_model.value.strip()
        else rl.EMBEDDING_MODELS[embed_choice.value]
    )
    with mo.status.spinner(title=f"Loading {_cfg['id']}…", subtitle="Downloads on first use."):
        embedder = rl.load_embedder(
            _cfg["id"], _cfg.get("query_prefix", ""), _cfg.get("doc_prefix", "")
        )

    set_metrics(
        lambda m: rl.update_stage(
            m, "embedder", dict(model=embedder.model_id, dim=embedder.dim, max_tokens=embedder.max_tokens)
        )
    )
    mo.hstack(
        [
            mo.stat(embedder.model_id.split("/")[-1], label="Model"),
            mo.stat(embedder.dim, label="Dimensions"),
            mo.stat(embedder.max_tokens, label="Max tokens", caption="longer input is cut off"),
            mo.stat(
                f"{embedder.load_seconds:.1f} s", label="Load time",
                caption=(f"prefixes: '{embedder.query_prefix}' / '{embedder.doc_prefix}'"
                         if embedder.query_prefix else "no prefixes"),
            ),
        ],
        justify="start",
    )
    return (embedder,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 3 · Chunking

    A whole page is too long to embed and too broad to be a good search result, so
    the text is cut into **chunks**. Too small and a chunk loses its context; too
    big and it gets cut off by the model, or its meaning gets diluted.

    - **Fixed size** cuts every N characters, even mid-word. The naive baseline.
    - **Recursive** tries paragraph breaks first, then lines, then spaces.
    - **Recursive (tokens)** is the same, with sizes counted in the model's tokens.
    - **Docling** chunkers follow the document structure (needs the Docling parser).
      *Hybrid* also respects the token limit, splitting big elements and merging
      small neighbours under the same heading. *Contextualize* adds the section
      headings to each chunk's text before embedding.

    The histogram shows chunk sizes against the model's limit (dashed line). Bars to
    its right are chunks that get truncated. Sizes here include what the model adds
    itself (2 special tokens, and prefixes like E5's `passage: `), which the
    splitters don't count, so a token size set exactly at the limit still overflows
    a little. (Text chunkers never cross a page boundary here.)
    """)


@app.cell
def _(mo, parsed, rl):
    _allowed = {
        label: key
        for key, label in rl.CHUNKERS.items()
        if parsed.parser == "docling" or key not in rl.DOCLING_ONLY
    }
    chunker_select = mo.ui.dropdown(
        options=_allowed,
        value=rl.CHUNKERS["docling_hybrid" if parsed.parser == "docling" else "recursive_tokens"],
        label="Chunker",
    )
    chunker_select
    return (chunker_select,)


@app.cell
def _(chunker_select, embedder, mo):
    _kind = chunker_select.value
    _limit = embedder.max_tokens
    if _kind in ("fixed", "recursive_chars"):
        _widgets = {
            "size": mo.ui.slider(100, 4000, step=50, value=800, debounce=True, show_value=True, label="Chunk size (characters)"),
            "overlap": mo.ui.slider(0, 1000, step=25, value=100, debounce=True, show_value=True, label="Overlap (characters)"),
        }
    elif _kind == "recursive_tokens":
        _widgets = {
            "size": mo.ui.slider(16, max(1024, _limit), step=8, value=min(_limit, 512) - 16, debounce=True, show_value=True, label="Chunk size (tokens)"),
            "overlap": mo.ui.slider(0, 256, step=4, value=16, debounce=True, show_value=True, label="Overlap (tokens)"),
        }
    elif _kind == "docling_hybrid":
        _widgets = {
            "max_tokens": mo.ui.slider(16, max(1024, _limit), step=8, value=min(_limit, 512) - 16, debounce=True, show_value=True, label="Max tokens per chunk"),
            "merge_peers": mo.ui.checkbox(True, label="Merge small neighbours (merge_peers)"),
            "contextualize": mo.ui.checkbox(True, label="Prefix section headings (contextualize)"),
        }
    else:  # docling_hierarchical
        _widgets = {
            "contextualize": mo.ui.checkbox(True, label="Prefix section headings (contextualize)"),
        }
    chunk_params = mo.ui.dictionary(_widgets)
    # Show the controls themselves, not the dictionary's tree view.
    mo.hstack(list(chunk_params.values()), justify="start", wrap=True, gap=2)
    return (chunk_params,)


@app.cell
def _(
    chunk_params,
    chunker_select,
    embedder,
    mo,
    parsed,
    pd,
    rl,
    set_metrics,
    time,
):
    _kind, _p = chunker_select.value, chunk_params.value
    mo.stop(
        "overlap" in _p and _p["overlap"] >= _p["size"],
        mo.callout("Overlap must be smaller than the chunk size.", kind="warn"),
    )

    _t0 = time.perf_counter()
    with mo.status.spinner(title="Chunking…"):
        if _kind == "fixed":
            chunks = rl.chunk_fixed(parsed, _p["size"], _p["overlap"])
        elif _kind == "recursive_chars":
            chunks = rl.chunk_recursive_chars(parsed, _p["size"], _p["overlap"])
        elif _kind == "recursive_tokens":
            chunks = rl.chunk_recursive_tokens(parsed, _p["size"], _p["overlap"], embedder.tokenizer)
        elif _kind == "docling_hybrid":
            chunks = rl.chunk_docling_hybrid(
                parsed, embedder.tokenizer, _p["max_tokens"], _p["merge_peers"], _p["contextualize"]
            )
        else:
            chunks = rl.chunk_docling_hierarchical(parsed, _p["contextualize"])
        rl.count_tokens(chunks, embedder)
    chunk_seconds = time.perf_counter() - _t0
    mo.stop(not chunks, mo.callout("No chunks: the parsed text is empty.", kind="warn"))

    chunks_df = pd.DataFrame(
        [
            dict(id=_i, page=_c.page, tokens=_c.n_tokens, chars=len(_c.text),
                 headings=_c.headings, preview=_c.text[:140].replace("\n", " "))
            for _i, _c in enumerate(chunks)
        ]
    )
    n_over_limit = int((chunks_df.tokens > embedder.max_tokens).sum())

    set_metrics(
        lambda m: rl.update_stage(
            m,
            "chunk",
            dict(
                chunker=_kind,
                params=", ".join(f"{k}={v}" for k, v in _p.items()),
                n_chunks=len(chunks),
                mean_tokens=round(float(chunks_df.tokens.mean()), 1),
                max_tokens_seen=int(chunks_df.tokens.max()),
                over_limit=n_over_limit,
                seconds=round(chunk_seconds, 3),
            ),
        )
    )
    return chunks, chunks_df, n_over_limit


@app.cell
def _(alt, chunks_df, embedder, mo, n_over_limit, pd):
    _bins = alt.Bin(maxbins=40)
    _bars = (
        alt.Chart(chunks_df)
        .mark_bar(color="#257de0", cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("tokens:Q", bin=_bins, title="Tokens per chunk"),
            y=alt.Y("count():Q", title="Chunks"),
            tooltip=[
                alt.Tooltip("tokens:Q", bin=_bins, title="Tokens"),
                alt.Tooltip("count():Q", title="Chunks"),
            ],
        )
    )
    _limit = pd.DataFrame({"limit": [embedder.max_tokens]})
    _rule = alt.Chart(_limit).mark_rule(color="#666666", strokeDash=[4, 4], size=2).encode(x="limit:Q")
    _label = (
        alt.Chart(_limit)
        .mark_text(align="left", dx=6, color="#666666", text=f"model limit: {embedder.max_tokens} tokens")
        .encode(x="limit:Q", y=alt.value(10))
    )
    _chart = (_bars + _rule + _label).properties(height=220, width="container")

    _stats = mo.hstack(
        [
            mo.stat(len(chunks_df), label="Chunks"),
            mo.stat(f"{chunks_df.tokens.mean():.0f}", label="Mean tokens"),
            mo.stat(int(chunks_df.tokens.max()), label="Largest chunk", caption="tokens"),
            mo.stat(n_over_limit, label="Over the limit", caption="get truncated"),
        ],
        justify="start",
    )
    _warning = (
        mo.callout(
            mo.md(
                f"**{n_over_limit} chunk(s) are longer than {embedder.max_tokens} tokens.** "
                "The model only reads the start of each, so the rest can never be found. "
                "Lower the chunk size or pick a model with a larger limit."
            ),
            kind="warn",
        )
        if n_over_limit
        else None
    )
    mo.vstack([_stats, _warning, _chart] if _warning else [_stats, _chart])


@app.cell
def _(chunks_df, mo):
    chunks_table = mo.ui.table(
        chunks_df, selection="single", page_size=8, label="Chunks (select one to read it)"
    )
    chunks_table
    return (chunks_table,)


@app.cell
def _(chunks, chunks_table, mo):
    _sel = chunks_table.value
    mo.stop(_sel is None or len(_sel) == 0)
    _c = chunks[int(_sel.iloc[0]["id"])]
    mo.callout(
        mo.vstack(
            [
                mo.md(f"**Chunk {int(_sel.iloc[0]['id'])}** · page {_c.page} · {_c.n_tokens} tokens"
                      + (f" · _{_c.headings}_" if _c.headings else "")),
                mo.plain_text(_c.text),
            ]
        ),
        kind="neutral",
    )


@app.cell
def _(mo):
    mo.md(r"""
    ## 4 · Embed & index

    Every chunk is embedded, then the vectors go into one or more **stores**:

    - **NumPy** compares the question with every vector. Exact, and the reference
      the others are measured against.
    - **FAISS flat** is the same exact search in optimized C++.
    - **FAISS HNSW** and **Chroma** build an HNSW graph: *approximate* nearest
      neighbours that stay fast with millions of vectors, but can miss some.
      `M` is links per node (bigger: better recall, more memory, slower build).
    - **BM25** ignores embeddings and scores keyword overlap. The classic baseline
      for exact terms, numbers and names.
    - **Hybrid** runs exact embedding search and BM25, then merges the two
      rankings with *reciprocal rank fusion* (see section 5).

    Embedding is the slow part. Press the button again after changing the chunks or
    the model.
    """)


@app.cell
def _(mo, rl):
    store_select = mo.ui.multiselect(
        options={cls.name: key for key, cls in rl.STORES.items()},
        value=[cls.name for cls in rl.STORES.values()],
        label="Stores to build",
    )
    hnsw_m = mo.ui.slider(4, 64, step=4, value=16, show_value=True, label="HNSW M (FAISS)")
    batch_size = mo.ui.slider(8, 128, step=8, value=32, show_value=True, label="Embedding batch size")
    index_button = mo.ui.run_button(label="Embed chunks & build indexes", kind="success")
    mo.vstack([store_select, mo.hstack([hnsw_m, batch_size], justify="start"), index_button])
    return batch_size, hnsw_m, index_button, store_select


@app.cell
def _(
    batch_size,
    chunks,
    embedder,
    hnsw_m,
    index_button,
    mo,
    np,
    pd,
    rl,
    set_metrics,
    store_select,
    time,
):
    mo.stop(
        not index_button.value,
        mo.md("_Press **Embed chunks & build indexes** (again after changing chunks or model)._"),
    )
    mo.stop(not store_select.value, mo.callout("Pick at least one store.", kind="warn"))

    _texts = [_c.text for _c in chunks]
    _bs = batch_size.value
    _parts = []
    _t0 = time.perf_counter()
    for _start in mo.status.progress_bar(
        range(0, len(_texts), _bs), title="Embedding chunks", subtitle=embedder.model_id,
        show_eta=True, show_rate=True,
    ):
        _parts.append(embedder.embed_documents(_texts[_start : _start + _bs], batch_size=_bs))
    vectors = np.vstack(_parts)
    embed_seconds = time.perf_counter() - _t0

    stores, _rows = {}, []
    for _key in store_select.value:
        _store = rl.FaissHNSWStore(m=hnsw_m.value) if _key == "faiss_hnsw" else rl.STORES[_key]()
        _t = time.perf_counter()
        _store.build(vectors, chunks)
        stores[_key] = _store
        _rows.append(dict(store=_store.name, build_ms=round(1000 * (time.perf_counter() - _t), 1)))

    set_metrics(
        lambda m: rl.update_stage(
            m,
            "index",
            dict(
                embed_s=round(embed_seconds, 2),
                chunks_per_s=round(len(chunks) / embed_seconds, 1),
                vectors_mb=round(vectors.nbytes / 1e6, 2),
                hnsw_m=hnsw_m.value,
                build_ms={r["store"]: r["build_ms"] for r in _rows},
            ),
        )
    )
    mo.vstack(
        [
            mo.hstack(
                [
                    mo.stat(f"{embed_seconds:.1f} s", label="Embedding time"),
                    mo.stat(f"{len(chunks) / embed_seconds:.1f}", label="Chunks / second"),
                    mo.stat(f"{vectors.shape[0]} × {vectors.shape[1]}", label="Vectors"),
                    mo.stat(f"{vectors.nbytes / 1e6:.2f} MB", label="Vector memory"),
                ],
                justify="start",
            ),
            mo.ui.table(pd.DataFrame(_rows), selection=None, label="Index build time"),
        ]
    )
    return stores, vectors


@app.cell
def _(mo):
    mo.md(r"""
    ## 5 · Retrieve

    The question is embedded with the same model and every store returns its top-k
    chunks. The table compares them:

    - **latency**: median over 20 runs of the search alone (the question's embedding
      is timed separately);
    - **recall vs exact**: how many of the exact top-k an approximate store found.
      Lower `efSearch` makes HNSW faster but less exact; with a few hundred chunks
      it is usually perfect, so the gap only shows on bigger documents;
    - **BM25** often disagrees with the embedding stores. That's the point of
      the **Hybrid** store, which combines both.

    **How Hybrid merges them.** Cosine similarities (about 0 to 1) and BM25 scores
    (unbounded, different for every question) can't be added. So Hybrid uses only
    **ranks**: each method ranks its 50 best chunks, and a chunk scores
    `1/(60 + embedding rank) + w/(60 + BM25 rank)`. The 60 flattens the curve, so
    a chunk both methods rank fairly high beats one only a single method ranks
    first. **BM25 weight** `w` tilts the mix: 0 is plain embedding search, higher
    favors exact words. With Hybrid as the result source, each result shows its
    rank in both lists.
    """)


@app.cell
def _(mo, pdf_select, stores):
    _defaults = {
        "copom": "Qual foi a decisão do Copom sobre a taxa Selic?",
        "RELESTAB": "Como está a inadimplência do crédito?",
        "rag-": "Which retriever and generator does RAG use?",
        "docling": "Which model does Docling use to recognize table structure?",
    }
    _name = pdf_select.selected_key or ""
    _q = next((q for prefix, q in _defaults.items() if _name.startswith(prefix)), "")

    query = mo.ui.text_area(value=_q, label="Question", full_width=True, rows=2)
    top_k = mo.ui.slider(1, 20, value=5, show_value=True, debounce=True, label="Top k")
    ef_search = mo.ui.slider(1, 256, value=16, show_value=True, debounce=True, label="HNSW efSearch (FAISS)")
    bm25_weight = mo.ui.slider(
        0, 3, step=0.25, value=1, show_value=True, debounce=True, label="Hybrid: BM25 weight"
    )
    main_store = mo.ui.dropdown(
        options={_s.name: _k for _k, _s in stores.items()},
        value=next(iter(stores.values())).name,
        label="Show results from",
    )
    mo.vstack(
        [query, mo.hstack([top_k, ef_search, bm25_weight, main_store], justify="start", wrap=True)]
    )
    return bm25_weight, ef_search, main_store, query, top_k


@app.cell
def _(
    bm25_weight,
    chunks,
    ef_search,
    embedder,
    main_store,
    mo,
    pd,
    query,
    rl,
    set_metrics,
    stores,
    time,
    top_k,
):
    mo.stop(not query.value.strip(), mo.md("_Type a question._"))
    if "faiss_hnsw" in stores:
        stores["faiss_hnsw"].index.hnsw.efSearch = ef_search.value
    if "hybrid" in stores:
        stores["hybrid"].bm25_weight = bm25_weight.value

    _t0 = time.perf_counter()
    query_vector = embedder.embed_query(query.value)
    query_embed_ms = 1000 * (time.perf_counter() - _t0)

    _results, _latency = {}, {}
    for _key, _store in stores.items():
        _results[_key], _latency[_key] = rl.time_search(_store, query.value, query_vector, top_k.value)

    _exact_key = next((k for k in ("numpy", "faiss_flat") if k in _results), None)
    _exact = {i for i, _ in _results[_exact_key]} if _exact_key else None

    def _recall(key):
        if not _exact or not getattr(stores[key], "approximates_exact", stores[key].uses_embeddings):
            return None
        return round(len({i for i, _ in _results[key]} & _exact) / len(_exact), 2)

    compare_df = pd.DataFrame(
        [
            dict(
                store=stores[_k].name,
                latency_ms=round(_latency[_k], 3),
                recall_vs_exact=_recall(_k),
                top_ids=", ".join(str(i) for i, _ in _results[_k]),
            )
            for _k in stores
        ]
    )
    retrieved_hits = _results[main_store.value]
    retrieved = [chunks[i] for i, _ in retrieved_hits]

    set_metrics(
        lambda m: rl.update_stage(
            m,
            "retrieve",
            dict(
                question=query.value.strip(),
                store=main_store.value,
                k=top_k.value,
                ef_search=ef_search.value,
                bm25_weight=bm25_weight.value if main_store.value == "hybrid" else None,
                query_embed_ms=round(query_embed_ms, 1),
                search_ms=round(_latency[main_store.value], 3),
                recall_vs_exact=_recall(main_store.value),
            ),
        )
    )
    mo.vstack(
        [
            mo.md(f"Question embedded in **{query_embed_ms:.1f} ms**."),
            mo.ui.table(compare_df, selection=None, label="Stores compared"),
        ]
    )
    return query_vector, retrieved, retrieved_hits


@app.cell
def _(main_store, mo, retrieved, retrieved_hits, stores):
    # Hybrid remembers where each result ranked in the embedding and BM25 lists.
    _ranks = getattr(stores[main_store.value], "last_ranks", {})

    def _rank_note(i):
        if i not in _ranks:
            return ""
        e, b = _ranks[i]
        return f" · embedding rank {e or '–'} · BM25 rank {b or '–'}"

    mo.vstack(
        [mo.md(f"#### Top {len(retrieved)} from {main_store.selected_key}")]
        + [
            mo.callout(
                mo.vstack(
                    [
                        mo.md(f"**#{_r + 1}** · score {_s:.4f}{_rank_note(_i)} · chunk {_i} · page {_c.page}"
                              + (f" · _{_c.headings}_" if _c.headings else "")),
                        mo.plain_text(_c.text),
                    ]
                ),
                kind="neutral",
            )
            for _r, ((_i, _s), _c) in enumerate(zip(retrieved_hits, retrieved))
        ]
    )


@app.cell
def _(mo):
    mo.md(r"""
    ## 6 · Explore the embeddings

    Retrieval happens in a space with hundreds of dimensions. Three views of it:

    - **Map**: every chunk squeezed into 2-D, with the question placed among them.
      **PCA** is a linear projection: honest about large distances, but it keeps
      only a small share of the variance (shown under the chart), so clusters
      overlap. **UMAP** keeps each point's neighbours together and shows clusters
      well, but the distance *between* clusters means little. Either way, near in
      2-D is not always near in the real space: the grey lines join the question
      to its true top-k, wherever they land.
    - **Similarity curve**: every chunk's cosine similarity to the question, best
      first. A cliff after the top few means a clear answer. A flat curve means
      many chunks look equally relevant: the question is vague, or the answer
      isn't in the document.
    - **Parallel coordinates** (wigglystuff's HiPlot widget): one line per chunk
      across its embedding and BM25 scores and ranks. Lines that cross between
      the two scores are where keyword and semantic search disagree.
    - **Beyond two dimensions**: the same projection with 3–12 components, one
      axis each, and the question as its own line.

    The top-k here is the **exact** embedding top-k (as NumPy finds it), next to
    the BM25 top-k, so the two methods can be compared whatever store section 5
    shows.
    """)


@app.cell
def _(mo, rl):
    projection = mo.ui.radio(
        options={f"{k} ({v})": k for k, v in rl.PROJECTIONS.items()},
        value=f"PCA ({rl.PROJECTIONS['PCA']})",
        label="Projection",
    )
    color_by = mo.ui.dropdown(
        options=["Top-k (embedding vs BM25)", "Similarity to the question", "Page"],
        value="Top-k (embedding vs BM25)",
        label="Colour by",
    )
    mo.hstack([projection, color_by], justify="start", gap=2)
    return color_by, projection


@app.cell
def _(mo, project_cached, projection, query_vector, time, vectors):
    _t0 = time.perf_counter()
    try:
        with mo.status.spinner(title=f"Projecting {len(vectors)} vectors with {projection.value}…"):
            chunk_xy, question_xy, projection_info = project_cached(
                vectors, query_vector, projection.value, 2
            )
    except ImportError:
        mo.stop(True, mo.callout(mo.md("UMAP needs `umap-learn`: run `uv sync --group notebook`."), kind="warn"))
    projection_s = time.perf_counter() - _t0
    return chunk_xy, projection_info, projection_s, question_xy


@app.cell
def _(chunk_xy, chunks, query, query_vector, rl, top_k, vectors):
    scores_df = rl.score_table(vectors, query_vector, chunks, query.value, top_k.value)
    scores_df["x"], scores_df["y"] = chunk_xy[:, 0], chunk_xy[:, 1]
    return (scores_df,)


@app.cell
def _(mo, rl):
    # Projections are cached: switching PCA/UMAP or the component count back
    # and forth doesn't refit.
    project_cached = mo.cache(rl.project)

    # Colours: the first three categorical slots (the most a scatter can use and
    # stay colour-blind safe), grey for chunks in neither top-k.
    TOPK_DOMAIN = ["both", "embedding only", "BM25 only", "neither"]
    TOPK_RANGE = ["#00b894", "#257de0", "#f47230", "#c4c4c4"]
    INK = "#191919"
    # The question: a deep magenta, far from all three top-k colours (also for
    # colour-blind readers) and from the black axes, so its one line stands out.
    QUESTION = "#c4007a"
    return INK, QUESTION, TOPK_DOMAIN, TOPK_RANGE, project_cached


@app.cell
def _(
    INK,
    QUESTION,
    TOPK_DOMAIN,
    TOPK_RANGE,
    alt,
    color_by,
    mo,
    pd,
    projection,
    projection_info,
    projection_s,
    question_xy,
    scores_df,
):
    _df = scores_df.assign(
        _order=scores_df["top_k"].map({"neither": 0, "BM25 only": 1, "embedding only": 2, "both": 3})
    )
    _tooltip = [
        alt.Tooltip("chunk:Q"), alt.Tooltip("page:Q"),
        alt.Tooltip("cosine:Q", format=".3f", title="cosine similarity"),
        alt.Tooltip("cosine_rank:Q", title="embedding rank"),
        alt.Tooltip("bm25_rank:Q", title="BM25 rank"),
        alt.Tooltip("headings:N"), alt.Tooltip("preview:N", title="text"),
    ]
    if color_by.value.startswith("Top-k"):
        _color = alt.Color("top_k:N", scale=alt.Scale(domain=TOPK_DOMAIN, range=TOPK_RANGE),
                           legend=alt.Legend(title="In the top-k of", orient="top"))
    elif color_by.value.startswith("Similarity"):
        _color = alt.Color("cosine:Q", scale=alt.Scale(scheme="blues"),
                           legend=alt.Legend(title="Cosine similarity", orient="top"))
    else:
        _color = alt.Color("page:Q", scale=alt.Scale(scheme="greens"),
                           legend=alt.Legend(title="Page", orient="top"))

    _qx, _qy = float(question_xy[0]), float(question_xy[1])
    _links = pd.DataFrame(
        [dict(x=_qx, y=_qy, x2=r.x, y2=r.y) for r in _df[_df["top_k"].isin(["both", "embedding only"])].itertuples()]
    )
    _rules = alt.Chart(_links).mark_rule(color="#9c9c9c", strokeWidth=1, strokeDash=[3, 3]).encode(
        x=alt.X("x:Q", axis=None), y=alt.Y("y:Q", axis=None), x2="x2:Q", y2="y2:Q"
    )
    # A layered chart gets no automatic selection: add a box selection to the points.
    _brush = alt.selection_interval(name="brush", encodings=["x", "y"])
    _points = (
        alt.Chart(_df)
        .mark_circle(size=90, opacity=0.9, stroke="white", strokeWidth=1.5)
        .encode(x=alt.X("x:Q", axis=None), y=alt.Y("y:Q", axis=None), color=_color,
                order="_order:Q", tooltip=_tooltip)
        .add_params(_brush)
    )
    _question = pd.DataFrame([dict(x=_qx, y=_qy, label="question")])
    _qmark = alt.Chart(_question).mark_point(shape="cross", size=260, filled=True, color=QUESTION).encode(x="x:Q", y="y:Q")
    _qlabel = alt.Chart(_question).mark_text(dx=10, dy=-10, align="left", color=INK, fontWeight="bold").encode(
        x="x:Q", y="y:Q", text="label:N"
    )
    _note = (
        f"PCA keeps {projection_info['explained'].sum():.0%} of the variance in these 2 axes."
        if "explained" in projection_info else "UMAP axes have no units: read clusters, not distances."
    )
    embedding_map = mo.ui.altair_chart(
        (_rules + _points + _qmark + _qlabel).properties(width="container", height=420),
        chart_selection=False, legend_selection=False,
    )
    mo.vstack([
        embedding_map,
        mo.md(f"_{_note} Projected in {projection_s:.1f} s. Drag a box to list those chunks below._"),
    ])
    return (embedding_map,)


@app.cell
def _(embedding_map, mo, scores_df):
    # Layered chart: its .value has no data, so filter the table by the selection.
    _sel = embedding_map.apply_selection(scores_df) if embedding_map.selections else scores_df.iloc[:0]
    mo.stop(len(_sel) == 0)
    mo.ui.table(
        _sel[["chunk", "page", "top_k", "cosine", "cosine_rank", "bm25_rank", "preview"]]
        .sort_values("cosine_rank").reset_index(drop=True),
        selection=None, label=f"{len(_sel)} chunks selected on the map",
    )


@app.cell
def _(TOPK_DOMAIN, TOPK_RANGE, alt, mo, pd, scores_df, top_k):
    _df = scores_df.sort_values("cosine_rank")
    _k = top_k.value
    _cos = _df["cosine"].to_numpy()
    _gap = _cos[_k - 1] - _cos[_k] if len(_cos) > _k else None
    _line = alt.Chart(_df).mark_line(color="#9c9c9c", strokeWidth=2).encode(
        x=alt.X("cosine_rank:Q", title="Rank (1 = most similar)", scale=alt.Scale(domainMin=1)),
        y=alt.Y("cosine:Q", title="Cosine similarity to the question", scale=alt.Scale(zero=False)),
    )
    _dots = alt.Chart(_df).mark_circle(size=70, opacity=1, stroke="white", strokeWidth=1.5).encode(
        x="cosine_rank:Q", y="cosine:Q",
        color=alt.Color("top_k:N", scale=alt.Scale(domain=TOPK_DOMAIN, range=TOPK_RANGE),
                        legend=alt.Legend(title="In the top-k of", orient="top")),
        tooltip=[alt.Tooltip("cosine_rank:Q", title="rank"), alt.Tooltip("cosine:Q", format=".3f"),
                 alt.Tooltip("bm25_rank:Q", title="BM25 rank"), alt.Tooltip("page:Q"),
                 alt.Tooltip("preview:N", title="text")],
    )
    _cut = pd.DataFrame([dict(x=_k + 0.5, label=f"top-{_k} cut-off")])
    _rule = alt.Chart(_cut).mark_rule(color="#666666", strokeDash=[4, 4]).encode(x="x:Q")
    _rule_label = alt.Chart(_cut).mark_text(align="left", dx=4, dy=8, color="#666666").encode(
        x="x:Q", y=alt.value(0), text="label:N"
    )
    mo.vstack([
        mo.md("#### How sure is the retrieval?"),
        mo.hstack([
            mo.stat(f"{_cos[0]:.3f}", label="Best match"),
            mo.stat(f"{_cos[_k - 1]:.3f}" if len(_cos) >= _k else "–", label=f"#{_k}, the last one kept"),
            mo.stat(f"{_gap:.3f}" if _gap is not None else "–", label="Gap at the cut-off",
                    caption="big: a clear edge · near 0: #k+1 was as good"),
            mo.stat(f"{float(pd.Series(_cos).median()):.3f}", label="Median chunk"),
        ], justify="start"),
        alt.layer(_line, _dots, _rule, _rule_label).properties(width="container", height=280),
    ])


@app.cell
def _(TOPK_DOMAIN, TOPK_RANGE, mo, scores_df):
    from wigglystuff import ParallelCoordinates

    _cols = {
        "cosine": "cosine", "bm25": "BM25", "cosine_rank": "embedding rank",
        "bm25_rank": "BM25 rank", "tokens": "tokens", "page": "page", "top_k": "top-k",
    }
    score_coords = mo.ui.anywidget(ParallelCoordinates(
        # HiPlot draws the columns right to left: reverse them to read left to right.
        scores_df[list(_cols)[::-1]].rename(columns=_cols),
        color_by="top-k", color_map=dict(zip(TOPK_DOMAIN, TOPK_RANGE)), height=380,
    ))
    mo.vstack([
        mo.md("#### Where embeddings and BM25 disagree"),
        mo.md(
            "_One line per chunk; rank 1 is the best match and `uid` is the chunk "
            "number. Drag along an axis to brush (drag again to add another axis), "
            "drag an axis title to reorder, **Keep** or **Exclude** to filter. "
            "The brushed chunks are listed below._"
        ),
        score_coords,
    ])
    return ParallelCoordinates, score_coords


@app.cell
def _(mo):
    def filtered_table(widget, df, what):
        """The chunks a ParallelCoordinates widget shows: the brushed lines, or
        else the ones Keep/Exclude left. Nothing when every chunk is in."""
        _w = widget.widget
        _idx = [i for i in (_w.selected_indices or _w.filtered_indices) if i < len(df)]
        mo.stop(not _idx or len(_idx) == len(df))
        return mo.ui.table(
            df.iloc[_idx][["chunk", "page", "top_k", "cosine", "cosine_rank", "bm25_rank", "preview"]]
            .sort_values("cosine_rank").reset_index(drop=True),
            selection=None, label=f"{len(_idx)} {what} brushed or kept",
        )

    return (filtered_table,)


@app.cell
def _(filtered_table, score_coords, scores_df):
    filtered_table(score_coords, scores_df, "chunks")


@app.cell
def _(mo):
    mo.md(r"""
    #### Beyond two dimensions

    The map above keeps two components. Here the same projection keeps more, one
    axis each, with the question drawn as a magenta line. Chunks whose lines follow
    the question's on every axis are close to it in the reduced space. With
    **PCA** each axis shows its share of the variance: the first few carry the
    most, and the rest add detail the 2-D map drops. **UMAP** axes have no order
    or meaning of their own; only the grouping matters. Brush an axis to list its
    chunks.
    """)


@app.cell
def _(mo):
    n_components = mo.ui.slider(3, 12, value=6, label="Components", show_value=True)
    n_components
    return (n_components,)


@app.cell
def _(mo, n_components, project_cached, projection, query_vector, vectors):
    with mo.status.spinner(
        title=f"Projecting to {n_components.value} components with {projection.value}…"
    ):
        components, question_components, components_info = project_cached(
            vectors, query_vector, projection.value, n_components.value
        )
    return components, components_info, question_components


@app.cell
def _(
    ParallelCoordinates,
    QUESTION,
    TOPK_DOMAIN,
    TOPK_RANGE,
    components,
    components_info,
    mo,
    pd,
    projection,
    question_components,
    scores_df,
):
    _prefix = "PC" if projection.value == "PCA" else "UMAP "
    _explained = components_info.get("explained")
    _names = [
        f"{_prefix}{i + 1}" + (f" ({_explained[i]:.0%})" if _explained is not None else "")
        for i in range(components.shape[1])
    ]
    _df = pd.DataFrame(components, columns=_names)
    _df["top-k"] = scores_df["top_k"].values
    _q = pd.DataFrame([question_components], columns=_names)
    _q["top-k"] = "question"
    component_coords = mo.ui.anywidget(ParallelCoordinates(
        # The question is the last row (its uid is the chunk count). HiPlot draws
        # columns right to left: reverse them to read left to right.
        pd.concat([_df, _q], ignore_index=True).iloc[:, ::-1],
        color_by="top-k",
        color_map={**dict(zip(TOPK_DOMAIN, TOPK_RANGE)), "question": QUESTION},
        height=380,
    ))
    _note = (
        f"These {len(_names)} components keep {_explained.sum():.0%} of the variance."
        if _explained is not None else "UMAP axes are unordered; compare shapes, not values."
    )
    mo.vstack([component_coords, mo.md(f"_{_note}_")])
    return (component_coords,)


@app.cell
def _(component_coords, filtered_table, scores_df):
    filtered_table(component_coords, scores_df, "chunks")


@app.cell
def _(mo):
    mo.md(r"""
    ## 7 · Generate

    The retrieved chunks are pasted into a prompt and a **local LLM** writes the
    answer. Watch:

    - **time to first token**: mostly reading the prompt, so it grows with k and
      chunk size;
    - **tokens / second**: generation speed, slower for bigger models.

    **Precision** is a real trade-off on this laptop's CPU, which has no native
    bfloat16. Measured with Qwen2.5-0.5B and a 925-token prompt: `float32` gave the
    first token in 4.4 s against 24.9 s for `bfloat16`, but generated a bit slower
    after that (7 vs 10 tokens/s). `float32` uses twice the memory, though: a 1.5B
    model needs about 6 GB, close to WSL's ~7 GB, so use `bfloat16` for the bigger ones.

    Backends:

    - **transformers** runs small models inside this notebook. They download on
      first use (0.5B ≈ 1 GB).
    - **Ollama** talks to an Ollama server. From WSL, an Ollama running on Windows
      is reachable only if it listens beyond localhost (`OLLAMA_HOST=0.0.0.0`, then
      use the Windows IP) or if WSL uses mirrored networking. With Ollama installed
      inside WSL, `run_lab_wsl.sh` starts it for you on `localhost:11434`.
    - **OpenAI-compatible** talks to any server with OpenAI's chat API: LM Studio
      (start its server, default `localhost:1234/v1`), llama.cpp's `llama-server`,
      vLLM, or Ollama's own `/v1`. Some servers load a model on its first request,
      so run twice and compare the second. Models that *think* first (Qwen3…) show
      their reasoning apart, and the timings split thinking from answering. Thinking
      uses up **Max new tokens** too: give these models 1024 or more, or the answer
      may never start.

    Edit the prompt to see how instructions change the answer. Keep `{context}`
    and `{question}` in it.
    """)


@app.cell
def _(mo):
    BACKEND_URLS = {
        "transformers (in this process)": None,
        "Ollama": "http://localhost:11434",
        "OpenAI-compatible": "http://localhost:1234/v1",
    }
    backend = mo.ui.radio(
        options=list(BACKEND_URLS), value="transformers (in this process)",
        label="Backend", inline=True,
    )
    return BACKEND_URLS, backend


@app.cell
def _(BACKEND_URLS, backend, mo):
    # Recreated when the backend changes, so it starts from that backend's default.
    server_url = mo.ui.text(
        value=BACKEND_URLS[backend.value] or "", label="Server URL",
        disabled=BACKEND_URLS[backend.value] is None,
    )
    mo.hstack([backend, server_url], justify="start")
    return (server_url,)


@app.cell
def _(backend, mo, rl, server_url):
    _note = None
    if backend.value == "Ollama":
        _models = rl.ollama_models(server_url.value)
        llm_select = mo.ui.dropdown(
            options=_models, value=_models[0] if _models else None, label="Ollama model"
        )
        if not _models:
            _note = mo.callout(
                mo.md(
                    f"No Ollama server answered at `{server_url.value}`, or it has no models. "
                    "Install Ollama, run `ollama pull qwen2.5:1.5b`, then change the URL "
                    "or re-select the backend to refresh."
                ),
                kind="warn",
            )
    elif backend.value == "OpenAI-compatible":
        _models = rl.openai_models(server_url.value)
        llm_select = mo.ui.dropdown(
            options=_models, value=_models[0] if _models else None, label="Server model"
        )
        if not _models:
            _note = mo.callout(
                mo.md(
                    f"No server answered at `{server_url.value}/models`. Start your app's "
                    "local server (in LM Studio: the Developer tab, or `lms server start`), "
                    "check the URL ends in `/v1`, then re-select the backend to refresh."
                ),
                kind="warn",
            )
    else:
        llm_select = mo.ui.dropdown(
            options=rl.HF_LLMS, value=list(rl.HF_LLMS)[0], label="Model (downloads on first use)"
        )
    precision = mo.ui.radio(
        options=["float32", "bfloat16"], value="float32", inline=True,
        label="Precision (transformers)",
    )
    # Thinking models spend part of this budget thinking: give them 1024 or more.
    max_new_tokens = mo.ui.slider(
        steps=[16, 32, 64, 128, 256, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192],
        value=256, show_value=True, debounce=True, label="Max new tokens",
    )
    temperature = mo.ui.slider(0.0, 1.5, step=0.1, value=0.0, show_value=True, debounce=True, label="Temperature")
    prompt_template = mo.ui.text_area(value=rl.DEFAULT_PROMPT, rows=9, full_width=True, label="Prompt template")
    generate_button = mo.ui.run_button(label="Generate answer", kind="success")
    mo.vstack(
        [x for x in (
            _note,
            mo.hstack([llm_select, precision], justify="start"),
            mo.hstack([max_new_tokens, temperature], justify="start"),
            prompt_template,
            generate_button,
        ) if x is not None]
    )
    return (
        generate_button,
        llm_select,
        max_new_tokens,
        precision,
        prompt_template,
        temperature,
    )


@app.cell
def _(
    backend,
    generate_button,
    llm_select,
    max_new_tokens,
    mo,
    precision,
    prompt_template,
    query,
    retrieved,
    rl,
    server_url,
    set_metrics,
    temperature,
):
    mo.stop(not generate_button.value, mo.md("_Press **Generate answer**._"))
    mo.stop(llm_select.value is None, mo.callout("Pick a model first.", kind="warn"))
    try:
        prompt = rl.build_prompt(prompt_template.value, query.value, retrieved)
    except (KeyError, IndexError, ValueError) as _e:
        mo.stop(True, mo.callout(f"The prompt template has a problem: {_e!r}. Keep `{{context}}` and `{{question}}`.", kind="danger"))

    _load_s = None
    _in_process = backend.value.startswith("transformers")
    if backend.value == "Ollama":
        _gen = rl.OllamaGenerator(server_url.value, llm_select.value)
    elif backend.value == "OpenAI-compatible":
        _gen = rl.OpenAICompatGenerator(server_url.value, llm_select.value)
    else:
        with mo.status.spinner(title=f"Loading {llm_select.value}…", subtitle="Downloads on first use."):
            _gen = rl.load_hf_generator(llm_select.value, precision.value)
        _load_s = round(_gen.load_seconds, 1)

    mo.output.replace(mo.md("_Thinking…_"))
    try:
        _result = _gen.generate(
            prompt, max_new_tokens.value, temperature.value,
            on_text=lambda t: mo.output.replace(mo.callout(mo.md(t), kind="info")),
        )
    except Exception as _e:
        if _in_process:
            raise
        mo.stop(True, mo.callout(f"The server at `{server_url.value}` failed: {_e}", kind="danger"))

    set_metrics(
        lambda m: rl.update_stage(
            m,
            "generate",
            dict(
                backend={"Ollama": "ollama", "OpenAI-compatible": "openai-compatible"}.get(
                    backend.value, "transformers"
                ),
                server=None if _in_process else server_url.value,
                model=llm_select.value,
                precision=precision.value if _in_process else None,
                temperature=temperature.value,
                model_load_s=_load_s,
            )
            # Ollama reports its own model_load_s, which replaces the None above.
            | _result.stats,
        )
    )
    _s = _result.stats
    _cut_off = None
    if _s.get("hit_token_limit"):
        if not _result.text and _result.reasoning:
            _why = (f"The model used all {max_new_tokens.value} tokens thinking and was stopped "
                    "before it started the answer.")
        elif not _result.text:
            _why = f"The model was stopped at {max_new_tokens.value} tokens before writing an answer."
        else:
            _why = f"The model was stopped at {max_new_tokens.value} tokens, so the answer is cut off."
        _cut_off = mo.callout(
            mo.md(f"**Out of tokens.** {_why} Raise **Max new tokens**"
                  + (", or turn thinking off for this model in your server's settings." if _result.reasoning else ".")),
            kind="warn",
        )
    _stats = [
        mo.stat(f"{_s['time_to_first_token_s']} s" if _result.text else "–", label="Time to first token",
                caption=f"{_s['thinking_s']} s of it thinking" if _result.text and "thinking_s" in _s
                else None if _result.text else "no answer text"),
        mo.stat(_s["tokens_per_s"] or "–", label="Tokens / second",
                caption="thinking included" if _result.reasoning else None),
        mo.stat(_s["prompt_tokens"] or "–", label="Prompt tokens"),
        mo.stat(f"{_s['total_s']} s", label="Total"),
    ]
    _details = {"Prompt sent to the model": mo.plain_text(prompt)}
    if _result.reasoning:
        _details = {"The model's thinking": mo.plain_text(_result.reasoning)} | _details
    mo.vstack(
        [x for x in (
            _cut_off,
            mo.callout(mo.md(_result.text or "_(empty answer)_"), kind="info"),
            mo.hstack(_stats, justify="start"),
            mo.accordion(_details),
        ) if x is not None]
    )


@app.cell
def _(mo):
    mo.md(r"""
    ## 8 · Experiment log

    The current run's settings and timings, collected from every stage above.
    A stage you changed but didn't re-run is left out, so a logged row never mixes
    old and new numbers. Logged runs are also saved to `notebooks/runs.jsonl`, so
    they survive a restart.
    """)


@app.cell
def _(RUNS_FILE, get_metrics, json, mo, rl, set_log, time):
    _current = rl.flatten(get_metrics())

    def _add(_):
        _row = {"logged_at": time.strftime("%Y-%m-%d %H:%M:%S"), **_current}
        with RUNS_FILE.open("a") as _fh:
            _fh.write(json.dumps(_row, default=str) + "\n")
        set_log(lambda rows: rows + [_row])

    log_button = mo.ui.button(
        label="Add current run to the log", kind="success", on_click=_add,
        disabled=not _current,
    )
    mo.vstack(
        [
            mo.ui.table(
                [{"setting": k, "value": str(v)} for k, v in _current.items()],
                selection=None, page_size=12, label="Current run",
            )
            if _current
            else mo.md("_Run some stages first._"),
            log_button,
        ]
    )


@app.cell
def _(RUNS_FILE, get_log, mo, pd, set_log):
    _rows = get_log()

    def _clear(_):
        RUNS_FILE.unlink(missing_ok=True)
        set_log([])

    _clear_button = mo.ui.button(label="Clear log", kind="danger", on_click=_clear)
    if _rows:
        _df = pd.DataFrame(_rows)
        _out = mo.vstack(
            [
                mo.ui.table(_df, selection=None, label=f"{len(_rows)} logged run(s)"),
                mo.hstack(
                    [
                        mo.download(_df.to_csv(index=False).encode(), filename="rag_lab_runs.csv",
                                    label="Download CSV"),
                        _clear_button,
                    ],
                    justify="start",
                ),
            ]
        )
    else:
        _out = mo.md("_No runs logged yet._")
    _out


if __name__ == "__main__":
    app.run()
