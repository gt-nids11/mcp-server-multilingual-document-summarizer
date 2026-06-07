import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import time
import streamlit as st
from datetime import datetime

# Import summarizer modules
from summarizer.pdf_reader import extract_text
from summarizer.language_detector import detect_language
from summarizer.text_preprocessor import preprocess_text
from summarizer.summarizer_service import generate_summary
from summarizer.mt5_model import MODELS_DIR

# Set Page Config
st.set_page_config(
    page_title="AI Multilingual Summarizer",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject Modern CSS for Styling and Aesthetics
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=Inter:wght@300;400;500;600;700&display=swap');

    /* Global Typography overrides */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Outfit', sans-serif !important;
        font-weight: 600 !important;
        letter-spacing: -0.02em;
    }

    /* Main Title Styling */
    .title-gradient {
        background: linear-gradient(135deg, #4f46e5, #ec4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.8rem;
        font-weight: 800;
        margin-bottom: 0.2rem;
    }
    
    .subtitle {
        color: #6b7280;
        font-size: 1.15rem;
        margin-bottom: 2rem;
        font-weight: 400;
    }

    /* Premium Container Cards */
    .custom-card {
        background-color: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(8px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 4px 20px -2px rgba(0, 0, 0, 0.05);
    }
    
    /* Statistics Cards Grid */
    .stats-container {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 16px;
        margin-top: 15px;
        margin-bottom: 25px;
    }
    
    .stat-card {
        background: linear-gradient(135deg, rgba(79, 70, 229, 0.06), rgba(236, 72, 153, 0.06));
        border: 1px solid rgba(79, 70, 229, 0.15);
        border-radius: 12px;
        padding: 18px;
        text-align: center;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    
    .stat-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 12px 20px -5px rgba(79, 70, 229, 0.15);
        border-color: rgba(79, 70, 229, 0.3);
    }
    
    .stat-val {
        font-family: 'Outfit', sans-serif;
        font-size: 2.1rem;
        font-weight: 700;
        color: #4f46e5;
        line-height: 1.2;
    }
    
    .stat-lbl {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #6b7280;
        margin-top: 6px;
        font-weight: 600;
    }
    
    /* Styled Language Badges */
    .badge-container {
        display: inline-flex;
        align-items: center;
        background: linear-gradient(135deg, #10b981, #059669);
        color: white;
        padding: 6px 16px;
        border-radius: 50px;
        font-weight: 600;
        font-size: 0.9rem;
        box-shadow: 0 4px 10px rgba(16, 185, 129, 0.2);
        margin-bottom: 15px;
    }
    
    .badge-code {
        background-color: rgba(255, 255, 255, 0.25);
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 0.75rem;
        margin-right: 8px;
        font-family: monospace;
    }

    /* Sidebar Model Info styling */
    .sidebar-info {
        background-color: rgba(79, 70, 229, 0.05);
        border: 1px solid rgba(79, 70, 229, 0.1);
        border-radius: 8px;
        padding: 12px;
        margin-top: 15px;
        font-size: 0.85rem;
    }
    </style>
""", unsafe_allow_html=True)

# Directories Initialization
os.makedirs("uploads", exist_ok=True)
os.makedirs("summaries", exist_ok=True)

# Initialize Session State
if "summary_data" not in st.session_state:
    st.session_state.summary_data = None

# Sidebar Configuration
with st.sidebar:
    st.image("https://img.icons8.com/color/144/document-delivery.png", width=70)
    st.markdown("## Configuration")
    
    # 1. Summary Length Option
    summary_length = st.selectbox(
        "Summary Target Length",
        options=["Short", "Medium", "Long"],
        index=1,
        help="Short: ~30-60 words. Medium: ~80-120 words. Long: ~150-250 words."
    )
    
    st.markdown("---")
    
    # 2. Model Information Card
    st.markdown("### 🤖 Transformer Model")
    is_cached = os.path.exists(MODELS_DIR) and len(os.listdir(MODELS_DIR)) > 0
    status_color = "green" if is_cached else "orange"
    status_text = "Local Cache Detected" if is_cached else "Will download on first run (~1.2 GB)"
    
    st.markdown(f"""
        <div class="sidebar-info">
            <b>Model:</b> <code>google/mt5-small</code><br>
            <b>Parameters:</b> 300 Million<br>
            <b>Type:</b> Encoder-Decoder (Seq2Seq)<br>
            <b>Status:</b> <span style="color:{status_color};font-weight:600;">{status_text}</span>
        </div>
    """, unsafe_allow_html=True)
    
    # 3. Supported Languages Card
    st.markdown("### 🌐 Supported Languages")
    st.markdown("""
        Supports automatic detection & summarization for:
        - **English** (en)
        - **Hindi** (hi)
        - **Marathi** (mr)
        - **Tamil** (ta)
        - **Telugu** (te)
        - **Bengali** (bn)
        - **Gujarati** (gu)
        - **Kannada** (kn)
        - **Malayalam** (ml)
        - **Punjabi** (pa)
    """)
    
    st.markdown("---")
    st.caption(f"© {datetime.now().year} Antigravity AI Summarizer")

# Main Page Header
st.markdown('<div class="title-gradient">Multilingual Document Summarizer</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Upload English and Indian language PDF documents to generate concise summaries using the mT5 Transformer model. Exposes an MCP server for integration with Cursor.</div>', unsafe_allow_html=True)

# Main UI Structure
col_left, col_right = st.columns([1, 1.2], gap="large")

with col_left:
    st.subheader("📂 Upload Document")
    uploaded_file = st.file_uploader(
        "Choose a PDF file to summarize...",
        type=["pdf"],
        help="Upload a PDF file. Scanned images are not supported unless OCR was applied."
    )
    
    # Reset session state if file is removed
    if uploaded_file is None:
        st.session_state.summary_data = None
        
    if uploaded_file is not None:
        # Save temp file
        temp_pdf_path = os.path.join("uploads", uploaded_file.name)
        with open(temp_pdf_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
            
        st.success(f"File '{uploaded_file.name}' successfully uploaded!")
        
        # Action trigger button
        generate_btn = st.button(
            "⚡ Generate Summary", 
            type="primary", 
            use_container_width=True
        )
        
        if generate_btn:
            try:
                # Setup Streamlit status indicators
                with st.status("Processing document summarization...", expanded=True) as status:
                    
                    # Step 1: Text extraction
                    status.write("1. Reading PDF pages...")
                    raw_text = extract_text(temp_pdf_path)
                    
                    # Step 2: Language detection
                    status.write("2. Analyzing document language...")
                    lang_code, lang_name = detect_language(raw_text)
                    
                    # Step 3: Text preprocessing
                    status.write("3. Preprocessing and cleaning text...")
                    cleaned_text = preprocess_text(raw_text)
                    
                    # Step 4: Summarization Model loading & generation
                    status.write("4. Initializing mT5 Model (Downloading files if not cached)...")
                    start_time = time.time()
                    
                    # Invoke Summarizer
                    summary_result = generate_summary(cleaned_text, summary_length=summary_length)
                    processing_time = time.time() - start_time
                    
                    status.update(label="Summarization completed successfully!", state="complete", expanded=False)
                
                # Compute compression statistics
                original_words = summary_result["original_word_count"]
                summary_words = summary_result["summary_word_count"]
                compression_ratio = 0.0
                if original_words > 0:
                    compression_ratio = ((original_words - summary_words) / original_words) * 100

                # Cache data to Session State
                st.session_state.summary_data = {
                    "summary": summary_result["summary"],
                    "lang_code": lang_code,
                    "lang_name": lang_name,
                    "original_words": original_words,
                    "summary_words": summary_words,
                    "compression_ratio": round(compression_ratio, 1),
                    "processing_time": round(processing_time, 2),
                    "filename": uploaded_file.name
                }
                
            except Exception as e:
                st.error(f"❌ Error processing PDF: {str(e)}")

# Right Side: Display Summary & Statistics
with col_right:
    st.subheader("📝 Summary & Analysis Dashboard")
    
    if st.session_state.summary_data is not None:
        data = st.session_state.summary_data
        
        # Display Language Badge
        st.markdown(f"""
            <div class="badge-container">
                <span class="badge-code">{data['lang_code'].upper()}</span>
                <span>Language: {data['lang_name']}</span>
            </div>
        """, unsafe_allow_html=True)
        
        # Display Statistics Grid
        st.markdown(f"""
            <div class="stats-container">
                <div class="stat-card">
                    <div class="stat-val">{data['original_words']}</div>
                    <div class="stat-lbl">Original Words</div>
                </div>
                <div class="stat-card">
                    <div class="stat-val">{data['summary_words']}</div>
                    <div class="stat-lbl">Summary Words</div>
                </div>
                <div class="stat-card">
                    <div class="stat-val">{data['compression_ratio']}%</div>
                    <div class="stat-lbl">Reduction</div>
                </div>
                <div class="stat-card">
                    <div class="stat-val">{data['processing_time']}s</div>
                    <div class="stat-lbl">Time Taken</div>
                </div>
            </div>
        """, unsafe_allow_html=True)
        
        # Display Summary Output Card
        st.markdown("### Generated Summary")
        st.info(data["summary"])
        
        # Download summary button
        # Save summary inside summaries/ as requested, and offer download link
        summary_filename = f"summary_{os.path.splitext(data['filename'])[0]}.txt"
        summary_save_path = os.path.join("summaries", summary_filename)
        
        # Save file to disk
        with open(summary_save_path, "w", encoding="utf-8") as f:
            f.write(data["summary"])
            
        st.download_button(
            label="💾 Download Summary",
            data=data["summary"],
            file_name=summary_filename,
            mime="text/plain",
            use_container_width=True
        )
        
        st.caption(f"Saved locally to: `{summary_save_path}`")
    else:
        # Placeholder info card when nothing has been summarized yet
        st.info("Upload a PDF document and click 'Generate Summary' to see the summary output and analysis metrics.")
