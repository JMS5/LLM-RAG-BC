"""Text inside Docling pictures: include it in Markdown and chunks, or skip it.

Docling's layout model often labels timelines, diagrams and infographics as a
picture. Their text is still extracted: it becomes child items of the
PictureItem. But Docling's serializers skip picture children by default
(traverse_pictures=False), so Markdown shows only "<!-- image -->" and the
chunkers (HierarchicalChunker, HybridChunker, langchain_docling) never see it.

    "include": after the picture placeholder, emit the text of its child items
        as one plain block, minus the lines that are only numbers, dates or
        axis ticks (see is_tick_line). Plain text only: a date the layout model labelled
        as a section header inside the picture must not become the heading of
        the chunks that follow.
    "include_all": the same, keeping every line.
    "skip": Docling's default behavior, kept to compare against.

Why filter: in chart-heavy reports most pictures are vector charts, and their
axis ticks and data labels ("1.333", "Dez", "2021", "0,5%") become text items
too. Out of their chart they carry no meaning, but they fill chunks and can
crowd out real passages in retrieval. Titles, legends, sources, notes and
labels with words in them are kept.

The children are emitted by the picture's own serializer and never walked
separately, so no text appears twice.

Used by criar_db_doclin.py and notebooks/raglab.py.
"""

from __future__ import annotations

import re

PICTURE_TEXT = {
    "include": "include: text inside pictures, minus number-only lines (axis ticks)",
    "include_all": "include all: every line of text inside pictures",
    "skip": "skip: Docling's default, pictures become a placeholder only",
}
DEFAULT_PICTURE_TEXT = "include"

_MONTHS = "jan|fev|feb|mar|abr|apr|mai|may|jun|jul|ago|aug|set|sep|out|oct|nov|dez|dec"
_TICK_TOKEN = re.compile(
    r"[-+−–]?[\d.,]+%?"         # 1.333  0,5%  -2,5  2021
    r"|%|p\.?p\.?|R\$|US\$|bi|mi|mil|tri"  # bare units
    rf"|(?:{_MONTHS})[a-z]*\.?(?:[-/]\d{{2,4}})?",  # Dez  jun-25  set/24
    re.IGNORECASE,
)


def is_tick_line(line: str) -> bool:
    """True for a line made only of numbers, units and month/year ticks.

    A month followed by a day, as in "Jan 15, 2026", is a date worth keeping,
    so a line that has a month plus a number that isn't a year is kept.
    """
    tokens = line.replace("(", " ").replace(")", " ").split()
    if not tokens or not all(_TICK_TOKEN.fullmatch(t) for t in tokens):
        return False
    has_month = any(re.match(_MONTHS, t, re.IGNORECASE) for t in tokens)
    has_day = any(re.fullmatch(r"\d{1,2},?", t) for t in tokens)
    return not (has_month and has_day)


def picture_text(picture, doc, drop_ticks: bool = False) -> str:
    """Text of every text item nested under a PictureItem, in document order.

    With drop_ticks, lines that are only numbers, dates or axis ticks are left out.
    """
    from docling_core.types.doc import TextItem

    lines: list[str] = []
    stack = list(reversed(picture.children))
    while stack:
        node = stack.pop().resolve(doc)
        if isinstance(node, TextItem) and node.text.strip():
            line = " ".join(node.text.split())
            if not (drop_ticks and is_tick_line(line)):
                lines.append(line)
        stack.extend(reversed(getattr(node, "children", [])))
    return "\n".join(lines)


def picture_stats(doc, picture_mode: str = DEFAULT_PICTURE_TEXT) -> dict:
    """How many pictures the document has, how much text sits inside them, and
    how much of it `picture_mode` emits."""
    from docling_core.types.doc import PictureItem

    pictures = [it for it, _ in doc.iterate_items() if isinstance(it, PictureItem)]
    return {
        "pictures": len(pictures),
        "chars": sum(len(picture_text(p, doc)) for p in pictures),
        "chars_emitted": 0 if picture_mode == "skip" else sum(
            len(picture_text(p, doc, drop_ticks=picture_mode == "include")) for p in pictures
        ),
    }


def _picture_serializer(drop_ticks: bool):
    from docling_core.transforms.serializer.common import create_ser_result
    from docling_core.transforms.serializer.markdown import MarkdownPictureSerializer

    class PictureTextSerializer(MarkdownPictureSerializer):
        """Markdown picture serializer that also emits the picture's inner text."""

        def serialize(self, *, item, doc_serializer, doc, **kwargs):
            res = super().serialize(item=item, doc_serializer=doc_serializer, doc=doc, **kwargs)
            # Pictures outside the requested pages/range are excluded, not skipped:
            # the serializer is still called for them. Respect that.
            if item.self_ref in doc_serializer.get_excluded_refs(**kwargs):
                return res
            inner = picture_text(item, doc, drop_ticks=drop_ticks)
            if not inner:
                return res
            text = "\n\n".join(t for t in (res.text, inner) if t)
            return create_ser_result(text=text, span_source=item)

    return PictureTextSerializer()


def docling_markdown(doc, page_no: int | None = None, picture_mode: str = DEFAULT_PICTURE_TEXT) -> str:
    """Markdown of the whole document or one page, honoring `picture_mode`."""
    if picture_mode not in PICTURE_TEXT:
        raise ValueError(f"picture_mode must be one of {list(PICTURE_TEXT)}, got {picture_mode!r}")
    if picture_mode == "skip":
        return doc.export_to_markdown(page_no=page_no)
    from docling_core.transforms.serializer.markdown import MarkdownDocSerializer, MarkdownParams

    params = MarkdownParams(pages={page_no} if page_no is not None else None)
    ser = MarkdownDocSerializer(
        doc=doc, params=params, picture_serializer=_picture_serializer(picture_mode == "include")
    )
    return ser.serialize().text


def chunking_serializer_provider(picture_mode: str = DEFAULT_PICTURE_TEXT):
    """Serializer provider for Docling's HierarchicalChunker / HybridChunker."""
    from docling_core.transforms.chunker.hierarchical_chunker import (
        ChunkingDocSerializer,
        ChunkingSerializerProvider,
    )

    if picture_mode not in PICTURE_TEXT:
        raise ValueError(f"picture_mode must be one of {list(PICTURE_TEXT)}, got {picture_mode!r}")
    if picture_mode == "skip":
        return ChunkingSerializerProvider()

    class PictureTextProvider(ChunkingSerializerProvider):
        def get_serializer(self, doc):
            return ChunkingDocSerializer(
                doc=doc, picture_serializer=_picture_serializer(picture_mode == "include")
            )

    return PictureTextProvider()
