"""Text inside Docling pictures: include it in Markdown and chunks, or skip it.

Docling's layout model often labels timelines, diagrams and infographics as a
picture. Their text is still extracted: it becomes child items of the
PictureItem. But Docling's serializers skip picture children by default
(traverse_pictures=False), so Markdown shows only "<!-- image -->" and the
chunkers (HierarchicalChunker, HybridChunker, langchain_docling) never see it.

    "include": after the picture placeholder, emit the text of its child items
        as one plain block. Plain text only: a date the layout model labelled
        as a section header inside the picture must not become the heading of
        the chunks that follow.
    "skip": Docling's default behavior, kept to compare against.

The children are emitted by the picture's own serializer and never walked
separately, so no text appears twice.

Used by criar_db_doclin.py and notebooks/raglab.py.
"""

from __future__ import annotations

PICTURE_TEXT = {
    "include": "include: emit text found inside pictures (diagrams, timelines)",
    "skip": "skip: Docling's default, pictures become a placeholder only",
}
DEFAULT_PICTURE_TEXT = "include"


def picture_text(picture, doc) -> str:
    """Text of every text item nested under a PictureItem, in document order."""
    from docling_core.types.doc import TextItem

    lines: list[str] = []
    stack = list(reversed(picture.children))
    while stack:
        node = stack.pop().resolve(doc)
        if isinstance(node, TextItem) and node.text.strip():
            lines.append(" ".join(node.text.split()))
        stack.extend(reversed(getattr(node, "children", [])))
    return "\n".join(lines)


def picture_stats(doc) -> dict:
    """How many pictures the document has and how much text sits inside them."""
    from docling_core.types.doc import PictureItem

    pictures = [it for it, _ in doc.iterate_items() if isinstance(it, PictureItem)]
    return {
        "pictures": len(pictures),
        "chars": sum(len(picture_text(p, doc)) for p in pictures),
    }


def _picture_serializer():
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
            inner = picture_text(item, doc)
            if not inner:
                return res
            text = "\n\n".join(t for t in (res.text, inner) if t)
            return create_ser_result(text=text, span_source=item)

    return PictureTextSerializer()


def docling_markdown(doc, page_no: int | None = None, picture_mode: str = DEFAULT_PICTURE_TEXT) -> str:
    """Markdown of the whole document or one page, honoring `picture_mode`."""
    if picture_mode == "skip":
        return doc.export_to_markdown(page_no=page_no)
    from docling_core.transforms.serializer.markdown import MarkdownDocSerializer, MarkdownParams

    params = MarkdownParams(pages={page_no} if page_no is not None else None)
    ser = MarkdownDocSerializer(doc=doc, params=params, picture_serializer=_picture_serializer())
    return ser.serialize().text


def chunking_serializer_provider(picture_mode: str = DEFAULT_PICTURE_TEXT):
    """Serializer provider for Docling's HierarchicalChunker / HybridChunker."""
    from docling_core.transforms.chunker.hierarchical_chunker import (
        ChunkingDocSerializer,
        ChunkingSerializerProvider,
    )

    if picture_mode == "skip":
        return ChunkingSerializerProvider()

    class PictureTextProvider(ChunkingSerializerProvider):
        def get_serializer(self, doc):
            return ChunkingDocSerializer(doc=doc, picture_serializer=_picture_serializer())

    return PictureTextProvider()
