import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import time
from datetime import datetime
from mcp.server.fastmcp import FastMCP

# Core imports from summarizer packages
from summarizer.pdf_reader import extract_text
from summarizer.language_detector import detect_language
from summarizer.text_preprocessor import preprocess_text
from summarizer.summarizer_service import generate_summary

# Create FastMCP server
mcp = FastMCP("Multilingual Document Summarizer")

# Ensure required folders exist at startup
os.makedirs("uploads", exist_ok=True)
os.makedirs("summaries", exist_ok=True)
os.makedirs("models", exist_ok=True)

@mcp.tool()
def summarize_pdf(pdf_path: str, summary_length: str = "Medium") -> dict:
    """
    Summarize a PDF document written in English or Indian languages using the mT5 model.

    Args:
        pdf_path (str): The path to the PDF file (absolute or relative).
        summary_length (str): The length of the summary ('Short', 'Medium', 'Long'). Defaults to 'Medium'.

    Returns:
        dict: A structured summary and metadata.
    """
    # Resolve the absolute path
    abs_pdf_path = os.path.abspath(pdf_path)
    if not os.path.exists(abs_pdf_path):
        return {
            "status": "error",
            "message": f"File not found at: {abs_pdf_path}"
        }

    try:
        start_time = time.time()

        # Step 1: Extract Text
        raw_text = extract_text(abs_pdf_path)
        
        # Step 2: Language Detection
        lang_code, lang_name = detect_language(raw_text)
        
        # Step 3: Preprocess Text
        cleaned_text = preprocess_text(raw_text)
        
        # Step 4: Generate Summary
        summary_result = generate_summary(cleaned_text, summary_length=summary_length)
        
        processing_time = time.time() - start_time
        original_words = summary_result["original_word_count"]
        summary_words = summary_result["summary_word_count"]
        
        # Calculate compression
        compression_ratio = 0.0
        if original_words > 0:
            compression_ratio = ((original_words - summary_words) / original_words) * 100

        return {
            "status": "success",
            "pdf_path": abs_pdf_path,
            "detected_language": lang_name,
            "language_code": lang_code,
            "original_word_count": original_words,
            "summary_word_count": summary_words,
            "compression_ratio": f"{round(compression_ratio, 1)}% reduction",
            "processing_time_seconds": round(processing_time, 2),
            "summary": summary_result["summary"]
        }

    except Exception as e:
        return {
            "status": "error",
            "message": f"Error summarizing PDF: {str(e)}"
        }

@mcp.tool()
def detect_pdf_language(pdf_path: str) -> dict:
    """
    Detect the written language of a PDF document.

    Args:
        pdf_path (str): The path to the PDF file (absolute or relative).

    Returns:
        dict: The detected language information.
    """
    abs_pdf_path = os.path.abspath(pdf_path)
    if not os.path.exists(abs_pdf_path):
        return {
            "status": "error",
            "message": f"File not found at: {abs_pdf_path}"
        }

    try:
        raw_text = extract_text(abs_pdf_path)
        lang_code, lang_name = detect_language(raw_text)
        
        return {
            "status": "success",
            "pdf_path": abs_pdf_path,
            "language_code": lang_code,
            "language_name": lang_name
        }
    except Exception as e:
        return {
            "status": "error",
            "message": f"Error detecting language: {str(e)}"
        }

@mcp.tool()
def save_summary(pdf_path: str, summary_length: str = "Medium") -> dict:
    """
    Summarize a PDF document and save the summary as a text file in the 'summaries/' directory.

    Args:
        pdf_path (str): The path to the PDF file (absolute or relative).
        summary_length (str): The length of the summary ('Short', 'Medium', 'Long'). Defaults to 'Medium'.

    Returns:
        dict: Details about the saved summary file path and status.
    """
    abs_pdf_path = os.path.abspath(pdf_path)
    if not os.path.exists(abs_pdf_path):
        return {
            "status": "error",
            "message": f"File not found at: {abs_pdf_path}"
        }

    try:
        # Generate the summary first
        result = summarize_pdf(abs_pdf_path, summary_length=summary_length)
        if result["status"] == "error":
            return result

        # Determine target file name and path
        pdf_basename = os.path.basename(abs_pdf_path)
        pdf_name_wo_ext = os.path.splitext(pdf_basename)[0]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        summary_filename = f"summary_{pdf_name_wo_ext}_{timestamp}.txt"
        summary_dir = os.path.abspath("summaries")
        os.makedirs(summary_dir, exist_ok=True)
        summary_save_path = os.path.join(summary_dir, summary_filename)

        # Write summary text
        with open(summary_save_path, "w", encoding="utf-8") as f:
            f.write(result["summary"])

        return {
            "status": "success",
            "message": "Summary saved successfully",
            "original_pdf": abs_pdf_path,
            "saved_summary_path": summary_save_path,
            "summary_snippet": result["summary"][:200] + "..." if len(result["summary"]) > 200 else result["summary"]
        }

    except Exception as e:
        return {
            "status": "error",
            "message": f"Error saving summary: {str(e)}"
        }

if __name__ == "__main__":
    # Start the FastMCP server on stdio transport (stdin/stdout) for integration with Cursor
    mcp.run()
