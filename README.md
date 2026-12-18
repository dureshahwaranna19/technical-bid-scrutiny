# Technical Bid Scrutiny V1.2

A Streamlit application for preliminary AI-assisted comparison of employer technical requirements and bidder technical proposals.

## Files
- `app.py`: application
- `requirements.txt`: Python dependencies
- `packages.txt`: system package for OCR on Streamlit Community Cloud
- `.gitignore`: excludes local secrets

## Streamlit Secrets
In Streamlit Community Cloud → App → Settings → Secrets, add:

```toml
GROQ_API_KEY = "your_actual_groq_api_key"
GROQ_MODEL = "openai/gpt-oss-120b"
```

The app reads the key/model from Streamlit Secrets. They are not displayed in the UI.

## Deploy
Repository: your GitHub repository  
Branch: `main`  
Main file path: `app.py`

Commit all files in the repository root.

## Supported uploads
PDF, DOCX, XLSX, PNG, JPG/JPEG, TIFF, BMP. Legacy DOC/XLS need conversion.

## Important limitations
- DOCX page numbers are not reliably extracted.
- OCR quality depends on scan clarity and language; current OCR language is English.
- Bidder evidence matching uses lexical retrieval, not a full semantic vector database.
- AI findings must be reviewed by a qualified human evaluator.
- Do not upload confidential tender material to external AI services without organisational approval.


## V1.2 interface update

The main page now uses a modern engineering-dashboard layout, a custom shield-check brand mark, clearer upload cards, improved spacing, and a more prominent Generate Compliance Matrix action. The document-analysis workflow and existing Streamlit Secrets configuration are unchanged.
