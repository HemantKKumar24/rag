import os
from typing import Dict, Any

class DocumentParser:
    def __init__(self):
        self.docling_available = False
        try:
            # Attempt to import IBM Docling converter
            from docling.document_converter import DocumentConverter
            self._converter = DocumentConverter()
            self.docling_available = True
            print("Docling layout parser successfully initialized.")
        except Exception as e:
            print(f"[Warning] Docling failed to initialize: {e}. Falling back to PyMuPDF.")

    def extract_text_docling(self, file_path: str) -> str:
        """Extracts rich structured layout text using Docling, exported as Markdown."""
        result = self._converter.convert(file_path)
        return result.document.export_to_markdown()

    def extract_text_pymupdf(self, file_path: str) -> str:
        """Extracts text using PyMuPDF (fitz) fallback."""
        import fitz
        doc = fitz.open(file_path)
        text_content = []
        for page in doc:
            text = page.get_text()
            if text:
                text_content.append(text)
        return "\n\n--- Page Break ---\n\n".join(text_content)

    def parse_file(self, file_path: str) -> Dict[str, Any]:
        """
        Parses text content from files.
        Routes PDFs to Docling with a fallback to PyMuPDF.
        """
        ext = os.path.splitext(file_path)[1].lower()
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        if ext == ".pdf":
            if self.docling_available:
                try:
                    content = self.extract_text_docling(file_path)
                except Exception as e:
                    print(f"Docling conversion failed: {e}. Falling back to PyMuPDF.")
                    content = self.extract_text_pymupdf(file_path)
            else:
                content = self.extract_text_pymupdf(file_path)
        elif ext in [".txt", ".md", ".json", ".csv"]:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
        else:
            raise ValueError(f"Unsupported file extension: {ext}")

        return {
            "filename": os.path.basename(file_path),
            "filepath": file_path,
            "file_type": ext,
            "content": content
        }
