"""Text extraction utils, in particular from RST files."""

from typing import Iterator, Iterable

import io
import sys
from pathlib import Path

from docutils import nodes
from docutils.core import publish_doctree

from ..config import RstSettings


def find_rst_files(docs_dir: Path) -> Iterator[Path]:
    """Yield .rst paths under docs_dir without collecting the full list."""
    yield from docs_dir.rglob("*.rst")


def _parse_rst(path: Path, warnings: io.StringIO | None = None) -> nodes.document:
    """
    Parses RST source into a docutils doctree.

    Args:
        path (Path): A path to a parsed file.
        warnings (io.StringIO | None): An I/O stream of `docutils` warnings. 
        Defaults to `None`.

    Returns:
        docutils.nodes.document: A tree of the parsed document.
    """
    source = path.read_text(encoding="utf-8")
    return publish_doctree(
        source,
        settings_overrides={
            "report_level": 5,
            "halt_level": 6,
            "warning_stream": warnings if warnings is not None else io.StringIO(),
        },
    )


def exctract_text(file_path: Path) -> str:
    """
    Extracts text from document file.

    Args:
        file_path (Path): A path to a document file from which to extract text.

    Returns:
        str: An extracted text.
    """
    return _parse_rst(file_path).astext().strip()


class RstBlockExtractor: # pylint: disable=too-few-public-methods
    """Extracts labelled, section-aware text blocks from RST files."""

    def __init__(self, settings: RstSettings):
        self.settings = settings

    def extract(self, path: Path) -> list[str]:
        """Extracts text devided by blocks from a document file.

        Args:
            path (Path): A path to a document file from which to extract text.

        Returns:
            list[str]: Blocks of extracted text.
        """
        warnings = io.StringIO()
        doctree = _parse_rst(path, warnings)

        if warnings.getvalue().strip():
            print(
                f"RST warnings in {path}:\n{warnings.getvalue()}",
                file=sys.stderr,
            )

        blocks: list[str] = []
        self._walk(doctree, [], path, blocks)
        return blocks

    def _walk(
        self,
        node: nodes.Node,
        headings: list[str],
        path: Path,
        blocks: list[str],
    ) -> None:
        if isinstance(node, self.settings.excluded_nodes):
            return

        if isinstance(node, nodes.section):
            self._walk_section(node, headings, path, blocks)
        elif isinstance(node, nodes.row):
            self._add_table_row(node, headings, path, blocks)
        elif isinstance(node, nodes.field):
            self._add_field(node, headings, path, blocks)
        elif isinstance(node, nodes.title):
            self._add_text(node.astext(), headings, path, blocks, label="Title")
        elif isinstance(node, (nodes.paragraph, nodes.term, nodes.caption)):
            self._add_text(node.astext(), headings, path, blocks)
        else:
            for child in getattr(node, "children", []):
                self._walk(child, headings, path, blocks)

    def _walk_section(self, node, headings, path, blocks) -> None:
        title_node = next(
            (c for c in node.children if isinstance(c, nodes.title)),
            None,
        )
        section_headings = headings
        if title_node is not None:
            title = title_node.astext().strip()
            if title:
                section_headings = [*headings, title]

        for child in node.children:
            if child is not title_node:
                self._walk(child, section_headings, path, blocks)

    def _add_table_row(self, node, headings, path, blocks) -> None:
        # Keep each row together so its label and value stay paired.
        cells = [
            entry.astext().strip()
            for entry in node.findall(nodes.entry)
            if entry.astext().strip()
        ]
        if cells:
            self._add_text(" | ".join(cells), headings, path, blocks, label="Table row")

    def _add_field(self, node, headings, path, blocks) -> None:
        name_node = next(
            (c for c in node.children if isinstance(c, nodes.field_name)),
            None,
        )
        body_node = next(
            (c for c in node.children if isinstance(c, nodes.field_body)),
            None,
        )
        name = name_node.astext().strip() if name_node else ""
        body = body_node.astext().strip() if body_node else ""
        self._add_text(
            f"{name}: {body}".strip(": "), headings, path, blocks, label="Field"
        )

    @staticmethod
    def _add_text(
        text: str,
        headings: list[str],
        path: Path,
        blocks: list[str],
        label: str = "Text",
    ) -> None:
        text = text.strip()
        if not text:
            return
        section = " > ".join(headings) if headings else path.stem
        blocks.append(f"Section: {section}\n{label}: {text}")


def chunk_text(blocks: Iterable[str], limit: int = 12_000) -> list[str]:
    """
    Groups blocks into bounded chunks without splitting blocks unnecessarily.

    Args:
        blocks (Iterable[str]): An iterable of text blocks.
        limit (int): Maximum character limit for each chunk.

    Returns:
        list[str]: A list of bounded text chunks.
    """
    if limit <= 0:
        raise ValueError("Chunk limit must be a positive integer.")

    chunks: list[str] = []
    current = ""

    for block in blocks:
        # Split blocks that are individually larger than the limit
        pieces = (
            [block[i : i + limit] for i in range(0, len(block), limit)]
            if len(block) > limit
            else [block]
        )

        for piece in pieces:
            candidate = f"{current}\n\n{piece}".strip()
            if current and len(candidate) > limit:
                chunks.append(current)
                current = piece
            else:
                current = candidate

    if current:
        chunks.append(current)
    return chunks
