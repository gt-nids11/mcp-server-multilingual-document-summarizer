from langdetect import detect
from langdetect.lang_detect_exception import LangDetectException

# Mapping of ISO 639-1 language codes to human-readable language names
LANG_MAP = {
    "en": "English",
    "hi": "Hindi",
    "mr": "Marathi",
    "ta": "Tamil",
    "te": "Telugu",
    "bn": "Bengali",
    "gu": "Gujarati",
    "kn": "Kannada",
    "ml": "Malayalam",
    "pa": "Punjabi"
}

def detect_language(text: str) -> tuple[str, str]:
    """
    Detects the language of the provided text.

    Args:
        text (str): The text content to analyze.

    Returns:
        tuple[str, str]: A tuple containing:
            - str: The detected language code (e.g., 'hi', 'en').
            - str: The human-readable name of the language (e.g., 'Hindi', 'English').
    """
    if not text or not text.strip():
        return "en", "English"

    try:
        # Detect language code using langdetect
        lang_code = detect(text)
        
        # Get human-readable language name from map, default to "Unknown" if not mapped
        lang_name = LANG_MAP.get(lang_code, f"Unknown ({lang_code})")
        
        return lang_code, lang_name

    except LangDetectException:
        # Fallback to English in case detection fails (e.g., numbers/symbols only)
        return "en", "English"
