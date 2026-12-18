# Technical Bid Scrutiny — V1.0

AI-assisted technical compliance assessment for one bidder at a time.

## Features
- Upload employer requirements and bidder proposal separately.
- Supports PDF, DOCX, XLSX and image uploads.
- Extracts selectable PDF text, Word paragraphs/tables and Excel rows.
- Attempts OCR for image-only PDF pages and image files.
- Uses Groq's OpenAI-compatible chat-completions API to extract requirements and assess bidder evidence.
- Exports a detailed Excel compliance matrix and CSV.

## Quick start

### 1. Install Python
Use Python 3.10 or newer.

### 2. Create and activate a virtual environment

Windows:
```powershell
py -m venv .venv
.venv\Scripts\activate
```

macOS/Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure OCR (for scanned pages)
Install Tesseract OCR separately and ensure the `tesseract` executable is available on your PATH.
The app still works for text-based PDFs without Tesseract.

### 5. Run
```bash
streamlit run app.py
```

### 6. Add your Groq API key
Enter it in the sidebar at runtime. The key is not saved by this app.
You can also set `GROQ_API_KEY` and `GROQ_MODEL` environment variables.

## Important notes
- The default model ID is a configurable example. Select a model currently available to your Groq account.
- DOCX page numbers are not reliably available from the document structure. The app reports paragraph/table locations rather than inventing pages.
- Excel references use sheet names and row numbers.
- OCR quality depends on scan resolution, language packs and Tesseract installation.
- This MVP uses lexical retrieval to select likely bidder passages. It is not yet a full vector-search/RAG pipeline.
- AI assessments are preliminary. Review all evidence, mandatory deviations, alternative-equivalence decisions and responsibility allocations before using the report in a formal tender evaluation.
- Do not upload confidential procurement documents to an external API unless your organization authorizes that data processing.

## Planned V1.1 improvements
1. Better clause hierarchy and table-aware extraction.
2. Explicit source evidence IDs and clickable page references.
3. More robust matching using embeddings/vector retrieval.
4. User-editable compliance status and reviewer sign-off.
5. Document comparison viewer and OCR quality warnings.
6. Batch processing, retry handling and token/cost controls.
