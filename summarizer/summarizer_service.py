import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import re
import torch
from summarizer.mt5_model import load_model
from typing import Dict, Any, List

def chunk_text_by_tokens(text: str, tokenizer: Any, max_tokens: int = 768) -> List[str]:
    """
    Splits the text into chunks of at most max_tokens based on the tokenizer.
    This prevents sequence truncation errors in mT5.

    Args:
        text (str): The clean preprocessed text.
        tokenizer (Any): The mT5 tokenizer.
        max_tokens (int): Maximum tokens per chunk.

    Returns:
        List[str]: List of text chunks.
    """
    # Tokenize the entire text without truncating
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False)
    input_ids = inputs["input_ids"][0]
    total_tokens = len(input_ids)

    if total_tokens <= max_tokens:
        return [text]

    chunks = []
    # Step through tokens in strides of max_tokens
    for i in range(0, total_tokens, max_tokens):
        chunk_ids = input_ids[i : i + max_tokens]
        # Decode token IDs back to a text string
        chunk_text = tokenizer.decode(chunk_ids, skip_special_tokens=True)
        if chunk_text.strip():
            chunks.append(chunk_text)

    return chunks

def generate_summary(text: str, summary_length: str = "Medium") -> Dict[str, Any]:
    """
    Generates a summary for the given text using the cached mT5 model.
    If the text exceeds model token limits, it is chunked, summarized in parts,
    and then refined in a second pass.

    Args:
        text (str): The clean preprocessed text to summarize.
        summary_length (str): The desired summary length ('Short', 'Medium', or 'Long').

    Returns:
        Dict[str, Any]: A dictionary containing:
            - "summary": The generated summary text.
            - "original_word_count": Number of words in the input text.
            - "summary_word_count": Number of words in the generated summary.
    """
    # Return empty response if text is empty
    if not text or not text.strip():
        return {
            "summary": "",
            "original_word_count": 0,
            "summary_word_count": 0
        }

    # Load shared tokenizer and model
    tokenizer, model = load_model()
    device = model.device

    # Count original words
    original_words = len(text.split())

    # Map length configuration to model parameters
    # Note: mT5-small output max_length and min_length
    length_configs = {
        "Short": {
            "max_length": 60,
            "min_length": 15,
            "num_beams": 4,
            "early_stopping": True,
        },
        "Medium": {
            "max_length": 120,
            "min_length": 40,
            "num_beams": 4,
            "early_stopping": True,
        },
        "Long": {
            "max_length": 250,
            "min_length": 80,
            "num_beams": 4,
            "early_stopping": True,
        }
    }

    config = length_configs.get(summary_length, length_configs["Medium"])

    # Chunk text to fit within model context window (mT5 standard max input is ~1024, let's use 768 for safety)
    chunks = chunk_text_by_tokens(text, tokenizer, max_tokens=768)
    
    chunk_summaries = []
    
    for chunk in chunks:
        # T5 standard prefix for summarization
        input_text = "summarize: " + chunk
        
        # Tokenize with truncation to match model input limit
        inputs = tokenizer(
            input_text, 
            return_tensors="pt", 
            truncation=True, 
            max_length=1024
        )
        
        # Move tensor to model device (CPU/CUDA)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            summary_ids = model.generate(
                inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"),
                max_length=config["max_length"],
                min_length=config["min_length"],
                num_beams=config["num_beams"],
                early_stopping=config["early_stopping"],
                no_repeat_ngram_size=2,
                length_penalty=1.0
            )

        chunk_summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
        chunk_summaries.append(chunk_summary)

    # Combine chunk summaries
    if len(chunk_summaries) == 1:
        final_summary = chunk_summaries[0]
    else:
        # If we have multiple chunks, concatenate their summaries and summarize the combination
        combined_summaries_text = " ".join(chunk_summaries)
        combined_words = len(combined_summaries_text.split())

        # If combined summary is still very long, run a refinement summarization pass
        if combined_words > config["max_length"]:
            refine_input = "summarize: " + combined_summaries_text
            inputs = tokenizer(
                refine_input, 
                return_tensors="pt", 
                truncation=True, 
                max_length=1024
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.no_grad():
                summary_ids = model.generate(
                    inputs["input_ids"],
                    attention_mask=inputs.get("attention_mask"),
                    max_length=config["max_length"],
                    min_length=config["min_length"],
                    num_beams=config["num_beams"],
                    early_stopping=config["early_stopping"],
                    no_repeat_ngram_size=2,
                    length_penalty=1.0
                )
            final_summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
        else:
            final_summary = combined_summaries_text

    # Post-process to clean up pre-trained mT5 artifacts:
    # 1. Remove special span tokens like <extra_id_0>, <extra_id_1>, etc.
    final_summary = re.sub(r"<extra_id_\d+>", "", final_summary)
    # 2. Remove model-generated prompt prefixes (e.g., 'summarize: '), tolerating leading whitespace
    final_summary = re.sub(r"^\s*(summarize|translate|summary|text)\s*:\s*", "", final_summary, flags=re.IGNORECASE)
    # 3. Clean up any extra/double whitespaces
    final_summary = re.sub(r"\s+", " ", final_summary).strip()

    summary_words = len(final_summary.split())

    return {
        "summary": final_summary,
        "original_word_count": original_words,
        "summary_word_count": summary_words
    }
