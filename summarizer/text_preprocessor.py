import re
import unicodedata

def preprocess_text(text: str) -> str:
    """
    Cleans and preprocesses the input text for summarization.

    - Normalizes Unicode text (NFKC)
    - Reconstructs hyphenated word breaks (e.g., 'sum-\nmarize' -> 'summarize')
    - Replaces broken line breaks and duplicate/excessive whitespaces with single spaces
    - Strips leading and trailing whitespaces

    Args:
        text (str): The raw extracted text.

    Returns:
        str: The cleaned and normalized text.
    """
    if not text:
        return ""

    # Normalize Unicode characters (standardize accents, composite characters, etc.)
    text = unicodedata.normalize("NFKC", text)

    # Reconstruct hyphenated words split across line breaks
    # Example: "comput-\n\ner" -> "computer"
    text = re.sub(r"(\w+)-\s*\n\s*(\w+)", r"\1\2", text)

    # Replace newlines, carriage returns, and tabs with spaces
    text = re.sub(r"[\r\n\t]+", " ", text)

    # Replace multiple consecutive spaces with a single space
    text = re.sub(r"\s+", " ", text)

    # Strip leading and trailing spaces
    return text.strip()
