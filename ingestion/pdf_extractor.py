"""
PDF text extraction using PyMuPDF.

Extracts text from PDF files on a page-by-page basis, preserving page
numbers and source metadata for downstream chunking.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pymupdf

from models import PageContent

logger = logging.getLogger(__name__)


class PDFExtractor:
    """Extracts text content from PDF files using PyMuPDF."""

    # ------------------------------------------------------------------ #
    #  Public API                                                         #
    # ------------------------------------------------------------------ #

    def extract_pages(self, pdf_path: str | Path) -> list[PageContent]:
        """Extract text from every page of a single PDF.

        Args:
            pdf_path: Path to the PDF file.

        Returns:
            A list of ``PageContent`` objects, one per non-empty page.

        Raises:
            FileNotFoundError: If *pdf_path* does not exist.
            RuntimeError: If PyMuPDF fails to open / read the file.
        """
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        logger.info("Extracting pages from '%s'", pdf_path.name)

        pages: list[PageContent] = []
        try:
            doc = pymupdf.open(str(pdf_path))
        except Exception as exc:
            raise RuntimeError(
                f"Failed to open PDF '{pdf_path.name}': {exc}"
            ) from exc

        try:
            total_pages = len(doc)
            for page_num in range(total_pages):
                page = doc[page_num]
                raw_text = page.get_text("text")
                cleaned = self._clean_text(raw_text)

                if not cleaned:
                    logger.debug(
                        "Skipping empty page %d in '%s'",
                        page_num + 1,
                        pdf_path.name,
                    )
                    continue

                pages.append(
                    PageContent(
                        page_number=page_num + 1,
                        text=cleaned,
                        metadata={
                            "source_file": pdf_path.name,
                            "total_pages": total_pages,
                        },
                    )
                )
        finally:
            doc.close()

        logger.info(
            "Extracted %d non-empty pages from '%s' (%d total pages)",
            len(pages),
            pdf_path.name,
            total_pages,
        )
        return pages

    def extract_directory(
        self,
        dir_path: str | Path,
    ) -> dict[str, list[PageContent]]:
        """Extract pages from every PDF in *dir_path*.

        Args:
            dir_path: Directory to scan for ``*.pdf`` files.

        Returns:
            Mapping of ``{filename: [PageContent, ...]}``.
        """
        dir_path = Path(dir_path)
        if not dir_path.is_dir():
            raise NotADirectoryError(f"Not a directory: {dir_path}")

        pdf_files = sorted(dir_path.glob("*.pdf"))
        if not pdf_files:
            logger.warning("No PDF files found in '%s'", dir_path)
            return {}

        logger.info("Found %d PDF(s) in '%s'", len(pdf_files), dir_path)

        results: dict[str, list[PageContent]] = {}
        for pdf_file in pdf_files:
            try:
                results[pdf_file.name] = self.extract_pages(pdf_file)
            except Exception:
                logger.exception("Error extracting '%s' — skipping", pdf_file.name)

        return results

    # ------------------------------------------------------------------ #
    #  Helpers                                                            #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _clean_text(text: str) -> str:
        """Normalise whitespace and strip leading / trailing blanks."""
        text = re.sub(r"[ \t]+", " ", text)       # collapse horizontal ws
        text = re.sub(r"\n{3,}", "\n\n", text)    # max two consecutive newlines
        return text.strip()
