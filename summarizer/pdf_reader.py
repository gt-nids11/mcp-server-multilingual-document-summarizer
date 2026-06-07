import os
import pypdf
from typing import Optional

def extract_text(pdf_path: str) -> str:
    """
    Extracts text page-by-page from a PDF document.

    Args:
        pdf_path (str): The path to the PDF file.

    Returns:
        str: The extracted text.

    Raises:
        FileNotFoundError: If the PDF file does not exist.
        ValueError: If the PDF file is empty or text extraction yields no content.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found at: {pdf_path}")

    extracted_text = []

    try:
        reader = pypdf.PdfReader(pdf_path)
        total_pages = len(reader.pages)

        if total_pages == 0:
            raise ValueError("The PDF document contains no pages.")

        for page_num in range(total_pages):
            page = reader.pages[page_num]
            page_text = page.extract_text()
            if page_text:
                extracted_text.append(page_text)

    except Exception as e:
        if isinstance(e, ValueError) or isinstance(e, FileNotFoundError):
            raise e
        raise RuntimeError(f"Failed to read PDF: {str(e)}")

    full_text = "\n".join(extracted_text).strip()

    if not full_text:
        raise ValueError("Could not extract any text from the PDF. It may be empty or contain only scanned images without OCR.")

    return full_text
