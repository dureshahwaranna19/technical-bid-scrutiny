import io
import os
import re
import json
import time
from typing import Any, Dict, List, Optional

import streamlit as st
import pandas as pd
import requests
import fitz
from docx import Document
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter
from PIL import Image

st.set_page_config(
    page_title="Technical Bid Scrutiny",
    page_icon="📐",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Configuration: keep credentials in Streamlit Secrets, never in the UI/code.
# ---------------------------------------------------------------------------

def get_setting(name: str, default: str = "") -> str:
    try:
        value = st.secrets.get(name, default)
        if value:
            return str(value)
    except Exception:
        pass
    return os.getenv(name, default)

GROQ_API_KEY = get_setting("GROQ_API_KEY")
GROQ_MODEL = get_setting("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

# ---------------------------------------------------------------------------
# Document extraction
# ---------------------------------------------------------------------------

def make_record(text: str, filename: str, location: str, kind: str):
    text = re.sub(r"\s+", " ", (text or "")).strip()
    if not text:
        return None
    return {
        "text": text,
        "filename": filename,
        "location": location,
        "kind": kind,
    }


def ocr_image(image: Image.Image) -> str:
    import pytesseract
    return pytesseract.image_to_string(image, lang="eng")


def extract_pdf(data: bytes, filename: str) -> List[Dict[str, str]]:
    records = []
    with fitz.open(stream=data, filetype="pdf") as doc:
        for page_index, page in enumerate(doc):
            page_number = page_index + 1
            text = page.get_text("text") or ""
            # OCR pages that are image-only or contain very little selectable text.
            if len(text.strip()) < 30:
                try:
                    pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                    image = Image.open(io.BytesIO(pix.tobytes("png")))
                    ocr_text = ocr_image(image)
                    if len(ocr_text.strip()) > len(text.strip()):
                        text = ocr_text
                        kind = "OCR"
                    else:
                        kind = "PDF text"
                except Exception as exc:
                    kind = "OCR unavailable"
                    text = text or f"[OCR could not read this page: {exc}]"
            else:
                kind = "PDF text"

            record = make_record(text, filename, f"PDF page {page_number}", kind)
            if record:
                records.append(record)
    return records


def extract_docx(data: bytes, filename: str) -> List[Dict[str, str]]:
    doc = Document(io.BytesIO(data))
    records = []

    for index, paragraph in enumerate(doc.paragraphs, start=1):
        record = make_record(
            paragraph.text,
            filename,
            f"Word paragraph {index} (page number not reliably available)",
            "Word paragraph",
        )
        if record:
            records.append(record)

    for table_index, table in enumerate(doc.tables, start=1):
        for row_index, row in enumerate(table.rows, start=1):
            values = [cell.text.strip().replace("\n", " / ") for cell in row.cells]
            record = make_record(
                " | ".join(values),
                filename,
                f"Word table {table_index}, row {row_index} (page number not reliably available)",
                "Word table",
            )
            if record:
                records.append(record)
    return records


def extract_xlsx(data: bytes, filename: str) -> List[Dict[str, str]]:
    workbook = load_workbook(io.BytesIO(data), data_only=True, read_only=True)
    records = []
    for worksheet in workbook.worksheets:
        for row in worksheet.iter_rows():
            values = [
                f"{cell.coordinate}={cell.value}"
                for cell in row
                if cell.value is not None
            ]
            if values:
                record = make_record(
                    " | ".join(values),
                    filename,
                    f"Excel sheet '{worksheet.title}', row {row[0].row}",
                    "Excel row",
                )
                if record:
                    records.append(record)
    return records


def extract_image(data: bytes, filename: str) -> List[Dict[str, str]]:
    try:
        image = Image.open(io.BytesIO(data))
        text = ocr_image(image)
        record = make_record(
            text,
            filename,
            "Image (OCR; page not applicable)",
            "OCR",
        )
        return [record] if record else []
    except Exception as exc:
        return [{
            "text": f"[OCR unavailable: {exc}]",
            "filename": filename,
            "location": "Image",
            "kind": "OCR unavailable",
        }]


def extract_file(upload) -> List[Dict[str, str]]:
    data = upload.getvalue()
    filename = upload.name
    extension = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""

    if extension == "pdf":
        return extract_pdf(data, filename)
    if extension == "docx":
        return extract_docx(data, filename)
    if extension == "xlsx":
        return extract_xlsx(data, filename)
    if extension in {"png", "jpg", "jpeg", "tif", "tiff", "bmp"}:
        return extract_image(data, filename)
    if extension == "doc":
        return [{
            "text": "[Legacy .doc is unsupported. Save as .docx and upload again.]",
            "filename": filename,
            "location": "Document",
            "kind": "Unsupported format",
        }]
    if extension == "xls":
        return [{
            "text": "[Legacy .xls is unsupported. Save as .xlsx and upload again.]",
            "filename": filename,
            "location": "Workbook",
            "kind": "Unsupported format",
        }]
    return []


# ---------------------------------------------------------------------------
# AI request and resilient JSON parsing
# ---------------------------------------------------------------------------

def groq_chat(system_prompt: str, user_prompt: str, temperature: float = 0.0) -> str:
    if not GROQ_API_KEY:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Add it under Streamlit app Settings → Secrets."
        )

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": GROQ_MODEL,
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "response_format": {"type": "json_object"},
    }

    response = requests.post(GROQ_URL, headers=headers, json=payload, timeout=180)
    if response.status_code >= 400:
        detail = response.text[:1500]
        raise RuntimeError(
            f"Groq API returned HTTP {response.status_code}. "
            f"Check the model ID and API access. Details: {detail}"
        )

    result = response.json()
    try:
        content = result["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise RuntimeError("Groq returned an unexpected response format.")

    if not content:
        raise RuntimeError("Groq returned an empty response.")
    return content


def parse_json_response(raw_text: str) -> Any:
    """Parse the first complete JSON object/array, ignoring surrounding text."""
    text = (raw_text or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)

    decoder = json.JSONDecoder()
    for index, character in enumerate(text):
        if character not in "[{":
            continue
        try:
            parsed, _end = decoder.raw_decode(text[index:])
            return parsed
        except json.JSONDecodeError:
            continue

    raise ValueError(
        "The AI response did not contain valid JSON. "
        "Please retry; if it repeats, check the selected Groq model."
    )


def split_text(text: str, max_chars: int = 6500) -> List[str]:
    text = (text or "").strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            cut = text.rfind(". ", start, end)
            if cut > start + int(max_chars * 0.55):
                end = cut + 1
        chunks.append(text[start:end])
        start = end
    return chunks


def lexical_score(query: str, candidate: str) -> float:
    stop_words = {
        "the", "and", "for", "with", "from", "that", "this", "shall",
        "must", "should", "are", "is", "of", "to", "in", "a", "an", "or",
    }
    query_words = {
        word for word in re.findall(r"[a-zA-Z0-9]+", query.lower())
        if len(word) > 2 and word not in stop_words
    }
    candidate_words = {
        word for word in re.findall(r"[a-zA-Z0-9]+", candidate.lower())
        if len(word) > 2 and word not in stop_words
    }
    return len(query_words & candidate_words) / max(1, len(query_words))


def extract_requirements(records: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    system_prompt = """
You are a careful technical tender document analyst.
Extract explicit technical requirements from the EMPLOYER documents only.
Return a JSON object with a single key "requirements", whose value is an array.
Each array item must contain:
equipment_or_system, requirement_text, parameter, required_value, unit,
clause_reference, section_reference, mandatory_or_preferred,
source_filename, source_location, evidence_quote.
Do not invent clauses, pages, values, units, or requirements.
Use "Not stated" when information is absent.
Split compound clauses into independently assessable requirements where practical.
Evidence quotes must be short and verbatim.
Do not create requirements from headings unless they impose an actual obligation.
"""
    all_requirements = []

    for record in records:
        for chunk in split_text(record["text"]):
            user_prompt = (
                f"Source filename: {record['filename']}\n"
                f"Source location: {record['location']}\n"
                f"Source passage:\n{chunk}\n\n"
                "Extract the requirements from this passage. Return valid JSON."
            )
            parsed = parse_json_response(groq_chat(system_prompt, user_prompt))
            items = parsed.get("requirements", []) if isinstance(parsed, dict) else parsed
            if not isinstance(items, list):
                continue

            for item in items:
                if not isinstance(item, dict):
                    continue
                item.setdefault("source_filename", record["filename"])
                item.setdefault("source_location", record["location"])
                all_requirements.append(item)

    # Remove obvious duplicate requirements while preserving first occurrence.
    unique = []
    seen = set()
    for item in all_requirements:
        key = re.sub(
            r"\W+",
            " ",
            str(item.get("requirement_text", "")).lower()
        ).strip()
        if key and key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def analyse_requirement(requirement: Dict[str, Any],
                        bidder_records: List[Dict[str, str]]) -> Dict[str, Any]:
    query = " ".join(
        str(requirement.get(key, ""))
        for key in (
            "equipment_or_system", "requirement_text",
            "parameter", "required_value", "unit",
        )
    )

    ranked = sorted(
        bidder_records,
        key=lambda record: lexical_score(query, record["text"]),
        reverse=True,
    )[:5]

    evidence_parts = []
    for record in ranked:
        if record["text"].strip():
            evidence_parts.append(
                f"[BIDDER SOURCE: {record['filename']} | "
                f"{record['location']} | {record['kind']}]\n"
                f"{record['text'][:4500]}"
            )

    evidence = "\n\n".join(evidence_parts) or "[No bidder evidence located.]"

    system_prompt = """
You are an independent technical bid scrutiny assistant.
Compare the employer requirement with the supplied bidder evidence only.
Return one JSON object with these keys:
bidder_response, bidder_document, bidder_location, bidder_section_clause,
evidence_quote, compliance_status, alternative_assessment,
technical_comparison, deviation, advantages, disadvantages_or_risks,
responsibility_party, responsibility_basis, evaluator_comment,
clarification_question, confidence.

Allowed compliance_status values:
Compliant, Partially Compliant, Non-Compliant, Alternative Proposed,
Not Addressed, Clarification Required.

Rules:
- Use only supplied bidder evidence. Do not invent page numbers, clauses,
  line numbers, specifications, standards, commitments or responsible parties.
- Preserve the supplied source location. Word page numbers are not reliably
  available; do not estimate them.
- If no matching evidence exists, use Not Addressed.
- A higher or lower numeric value is not automatically better.
- An alternative is not automatically compliant; explain whether equivalence
  is demonstrated or whether engineering verification is required.
- Assign responsibility only where explicit scope/commitment evidence exists.
  Otherwise use "Unassigned / not established".
- Do not make final contractual acceptability decisions.
- confidence must be High, Medium, or Low.
- Keep comments concise and technically meaningful.
"""
    user_prompt = (
        "EMPLOYER REQUIREMENT:\n"
        + json.dumps(requirement, ensure_ascii=False)
        + "\n\nBIDDER EVIDENCE PASSAGES:\n"
        + evidence
        + "\n\nAssess this requirement and return valid JSON."
    )

    parsed = parse_json_response(groq_chat(system_prompt, user_prompt))
    if isinstance(parsed, list) and parsed:
        parsed = parsed[0]
    if not isinstance(parsed, dict):
        raise ValueError("AI returned an unexpected assessment format.")
    return parsed


# ---------------------------------------------------------------------------
# Excel export
# ---------------------------------------------------------------------------

def build_workbook(rows: List[Dict[str, Any]], project_name: str) -> bytes:
    dataframe = pd.DataFrame(rows)
    status_series = dataframe.get(
        "Compliance Status", pd.Series(dtype=str)
    )

    summary_rows = [
        ["Project / tender", project_name],
        ["Total assessed requirements", len(dataframe)],
        ["Compliant", int((status_series == "Compliant").sum())],
        ["Partially compliant", int((status_series == "Partially Compliant").sum())],
        ["Non-compliant", int((status_series == "Non-Compliant").sum())],
        ["Alternative proposed", int((status_series == "Alternative Proposed").sum())],
        ["Not addressed", int((status_series == "Not Addressed").sum())],
        ["Clarification required", int((status_series == "Clarification Required").sum())],
        [
            "Important note",
            "AI-assisted preliminary assessment. Human technical and contractual review is mandatory.",
        ],
    ]
    summary = pd.DataFrame(summary_rows, columns=["Metric", "Value"])

    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        summary.to_excel(writer, index=False, sheet_name="Summary")
        dataframe.to_excel(writer, index=False, sheet_name="Compliance Matrix")

        matrix_sheet = writer.book["Compliance Matrix"]
        matrix_sheet.freeze_panes = "A2"
        matrix_sheet.auto_filter.ref = matrix_sheet.dimensions

        for cell in matrix_sheet[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="1F4E78")
            cell.alignment = Alignment(wrap_text=True, vertical="top")

        for column in matrix_sheet.columns:
            letter = get_column_letter(column[0].column)
            max_length = min(
                48,
                max(12, max(len(str(cell.value or "")) for cell in column[:80]) + 2),
            )
            matrix_sheet.column_dimensions[letter].width = max_length

        for row in matrix_sheet.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")

        summary_sheet = writer.book["Summary"]
        summary_sheet.column_dimensions["A"].width = 34
        summary_sheet.column_dimensions["B"].width = 100
        for cell in summary_sheet[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="1F4E78")

    output.seek(0)
    return output.getvalue()


# ---------------------------------------------------------------------------
# User interface: refreshed, friendly engineering dashboard.
# ---------------------------------------------------------------------------

st.markdown("""
<style>
    :root {
        --ink: #292D27;
        --muted: #646B60;
        --forest: #35483B;
        --leaf: #607A5B;
        --terracotta: #9C432B;
        --terracotta-hover: #823722;
        --canvas: #F4F1E8;
        --surface: #FFFEFA;
        --sage: #EEF1E8;
        --line: #DEDCCF;
        --gold: #C69A4A;
    }
    .stApp {
        background: radial-gradient(ellipse at 8% 0%, #E8EDE3 0%, transparent 34%),
                    linear-gradient(180deg, #F4F1E8 0%, #F8F6F0 52%, #F1EEE5 100%);
        color: var(--ink);
        font-family: 'DM Sans', 'Inter', sans-serif;
    }
    [data-testid="stHeader"] { background: rgba(244,241,232,.88); }
    .block-container { max-width: 1420px; padding-top: 2.15rem; padding-bottom: 3rem; }
    .brand-row { display:flex; align-items:center; gap:18px; margin:0 0 7px 0; }
    .brand-mark {
        width:66px; height:66px; flex:0 0 66px; display:grid; place-items:center;
        border-radius:20px; background:linear-gradient(145deg,#35483B,#607A5B);
        box-shadow:0 10px 24px rgba(53,72,59,.20); border:1px solid rgba(255,255,255,.35);
    }
    .brand-title { color:#292D27; font-size:clamp(2rem,4vw,2.85rem); font-weight:780;
        letter-spacing:-1.45px; line-height:1.1; margin:0; }
    .brand-subtitle { color:#646B60; font-size:1.02rem; margin:8px 0 0 0; }
    .hero-note {
        background:linear-gradient(110deg,#E9EEE5 0%,#F5EEE3 100%);
        border:1px solid #D9DFD2; border-left:5px solid #607A5B; border-radius:15px;
        padding:18px 21px; margin:24px 0 25px 0; color:#35483B;
        font-size:1rem; line-height:1.65;
    }
    .section-kicker { color:#8E4B32; font-size:.74rem; font-weight:800;
        letter-spacing:.13em; text-transform:uppercase; margin-bottom:6px; }
    .section-title { color:#35483B; font-size:1.3rem; font-weight:760;
        letter-spacing:-.3px; margin:0 0 5px 0; }
    .section-help { color:#646B60; font-size:.92rem; margin:0 0 14px 0; }
    [data-testid="stVerticalBlockBorderWrapper"] {
        background:rgba(255,254,250,.96); border:1px solid #DEDCCF;
        border-radius:18px; box-shadow:0 8px 24px rgba(50,58,45,.055);
        padding:3px;
    }
    [data-testid="stFileUploader"] {
        background:#F7F8F3; border:1.5px dashed #AEB9A8;
        border-radius:13px; padding:11px 11px 6px 11px;
    }
    [data-testid="stFileUploader"] section { border:0; }
    [data-testid="stFileUploader"] button {
        border-radius:9px; border:1px solid #AEB9A8; color:#35483B !important;
        background:#FFFEFA; font-weight:700;
    }
    [data-testid="stFileUploader"] button:hover { border-color:#607A5B; background:#EEF1E8; }
    [data-testid="stTextInput"] input {
        border-radius:11px; border:1px solid #D5D7CB; background:#FFFEFA;
        color:#292D27; min-height:49px;
    }
    [data-testid="stTextInput"] input:focus {
        border-color:#607A5B; box-shadow:0 0 0 3px rgba(96,122,91,.15);
    }
    [data-testid="stButton"] button[kind="primary"] {
        min-height:3.65rem; border-radius:12px;
        background:#9C432B !important; border:1px solid #823722 !important;
        color:#FFFFFF !important; font-size:1.08rem !important;
        font-weight:800 !important; letter-spacing:.15px;
        box-shadow:0 8px 18px rgba(156,67,43,.22);
        text-shadow:none !important;
    }
    [data-testid="stButton"] button[kind="primary"] p {
        color:#FFFFFF !important; font-size:1.08rem !important; font-weight:800 !important;
    }
    [data-testid="stButton"] button[kind="primary"]:hover {
        background:#823722 !important; border-color:#71301F !important;
        color:#FFFFFF !important; box-shadow:0 10px 22px rgba(130,55,34,.27);
    }
    [data-testid="stButton"] button[kind="primary"]:disabled {
        background:#C9BDB4 !important; border-color:#C9BDB4 !important;
        color:#FFFFFF !important; opacity:1;
    }
    [data-testid="stDownloadButton"] button {
        border-radius:11px; font-weight:700; min-height:2.9rem;
        background:#35483B; color:#FFFFFF; border:1px solid #35483B;
    }
    [data-testid="stDownloadButton"] button:hover { background:#26382D; color:#FFFFFF; }
    [data-testid="stAlert"] { border-radius:11px; }
    .tiny-note { color:#646B60; font-size:.83rem; line-height:1.55; }
    .step-chip { display:inline-block; background:#EEF1E8; color:#35483B;
        border:1px solid #D9DFD2; border-radius:999px; padding:5px 11px;
        font-size:.75rem; font-weight:800; letter-spacing:.045em; margin-bottom:12px; }
    hr { border-color:#DEDCCF; }
    @media (max-width:700px) {
        .block-container { padding-top:1.1rem; }
        .brand-mark { width:54px; height:54px; flex-basis:54px; border-radius:16px; }
        .brand-title { letter-spacing:-.8px; }
    }
</style>

<div class="brand-row">
  <div class="brand-mark" aria-label="Technical Bid Scrutiny mark">
    <svg width="40" height="40" viewBox="0 0 48 48" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
      <circle cx="24" cy="24" r="17.2" stroke="#FFFFFF" stroke-width="1.8" opacity=".92"/>
      <circle cx="24" cy="24" r="3.1" fill="#D9B56B" stroke="#FFFFFF" stroke-width="1.2"/>
      <path d="M24 6.8V15M24 33V41.2M6.8 24H15M33 24H41.2" stroke="#FFFFFF" stroke-width="1.8" stroke-linecap="round"/>
      <path d="M24 12.8L29.4 24L24 35.2L18.6 24L24 12.8Z" stroke="#FFFFFF" stroke-width="1.8" stroke-linejoin="round"/>
      <path d="M27.4 20.5L31.1 16.8" stroke="#D9B56B" stroke-width="2" stroke-linecap="round"/>
    </svg>
  </div>
  <div>
    <h1 class="brand-title">Technical Bid Scrutiny</h1>
    <p class="brand-subtitle">A clearer way to review technical compliance, evidence and deviations.</p>
  </div>
</div>
<div class="hero-note">
  <strong>Your technical review workspace.</strong><br>
  Upload the employer's requirements and the bidder's proposal. The system will identify requirements,
  locate supporting evidence and prepare an Excel compliance matrix for your technical review.
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="section-kicker">Project details</div>', unsafe_allow_html=True)
project_name = st.text_input(
    "Project / tender name",
    placeholder="e.g. Supply and installation of fire protection system — Tender No. 24/2026",
    label_visibility="collapsed",
)
st.markdown('<div class="tiny-note">Add a project name or tender reference so it appears in your exported report.</div>', unsafe_allow_html=True)
st.write("")

left_column, right_column = st.columns(2, gap="large")

with left_column:
    with st.container(border=True):
        st.markdown('<span class="step-chip">STEP 01 · EMPLOYER</span>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Required technical specifications</div>', unsafe_allow_html=True)
        st.markdown('<p class="section-help">What does the employer require?</p>', unsafe_allow_html=True)
        employer_files = st.file_uploader(
            "Add employer documents",
            type=["pdf", "docx", "xlsx", "png", "jpg", "jpeg", "tif", "tiff", "bmp"],
            accept_multiple_files=True,
            key="employer_uploads",
            help="Upload technical specifications, scope of work, schedules and employer requirements.",
        )
        st.markdown('<p class="tiny-note">Examples: technical specifications · scope of work · equipment schedules</p>', unsafe_allow_html=True)
        if employer_files:
            st.success(f"{len(employer_files)} employer file(s) ready")
        else:
            st.caption("No employer documents added yet.")

with right_column:
    with st.container(border=True):
        st.markdown('<span class="step-chip">STEP 02 · BIDDER</span>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Bidder technical proposal</div>', unsafe_allow_html=True)
        st.markdown('<p class="section-help">What has the bidder offered?</p>', unsafe_allow_html=True)
        bidder_files = st.file_uploader(
            "Add bidder documents",
            type=["pdf", "docx", "xlsx", "png", "jpg", "jpeg", "tif", "tiff", "bmp"],
            accept_multiple_files=True,
            key="bidder_uploads",
            help="Upload the proposal, compliance statement, datasheets and responsibility matrix.",
        )
        st.markdown('<p class="tiny-note">Examples: technical proposal · datasheets · compliance statement</p>', unsafe_allow_html=True)
        if bidder_files:
            st.success(f"{len(bidder_files)} bidder file(s) ready")
        else:
            st.caption("No bidder documents added yet.")

st.write("")
st.markdown('<div class="section-kicker">Ready to review?</div>', unsafe_allow_html=True)
st.markdown('<div class="tiny-note">Once both document sets are uploaded, generate a preliminary compliance matrix for human verification.</div>', unsafe_allow_html=True)
run_button = st.button(
    "Generate compliance matrix  →",
    type="primary",
    use_container_width=True,
    disabled=not (employer_files and bidder_files),
)

if run_button:
    if not GROQ_API_KEY:
        st.error(
            "The application cannot find GROQ_API_KEY. Open your Streamlit app "
            "Settings → Secrets and add the key. Do not paste it into this page."
        )
    else:
        try:
            st.session_state.pop("scrutiny_rows", None)

            with st.status("Preparing technical bid scrutiny...", expanded=True) as status:
                st.write("Extracting employer documents...")
                employer_records = []
                for uploaded_file in employer_files:
                    employer_records.extend(extract_file(uploaded_file))
                st.write(
                    f"Extracted {len(employer_records)} employer source passage(s)."
                )

                st.write("Extracting bidder documents...")
                bidder_records = []
                for uploaded_file in bidder_files:
                    bidder_records.extend(extract_file(uploaded_file))
                st.write(
                    f"Extracted {len(bidder_records)} bidder source passage(s)."
                )

                if not employer_records:
                    raise ValueError(
                        "No readable content was extracted from the employer documents."
                    )
                if not bidder_records:
                    raise ValueError(
                        "No readable content was extracted from the bidder documents."
                    )

                ocr_warnings = [
                    record for record in employer_records + bidder_records
                    if "unavailable" in record["kind"].lower()
                    or "could not read" in record["text"].lower()
                ]
                if ocr_warnings:
                    st.warning(
                        f"{len(ocr_warnings)} page(s) could not be OCR-read. "
                        "Check scan quality or upload a text-searchable PDF."
                    )

                st.write("Extracting employer requirements with AI...")
                requirements = extract_requirements(employer_records)
                if not requirements:
                    raise ValueError(
                        "No technical requirements were extracted. "
                        "Check the employer document content and try again."
                    )
                st.write(f"Identified {len(requirements)} requirement(s).")

                st.write("Matching bidder evidence and assessing compliance...")
                output_rows = []

                progress = st.progress(0)
                progress_text = st.empty()

                for index, requirement in enumerate(requirements, start=1):
                    result = analyse_requirement(requirement, bidder_records)

                    row = {
                        "Sr. No.": index,
                        "Equipment / System": requirement.get("equipment_or_system", "Not stated"),
                        "Parameter": requirement.get("parameter", "Not stated"),
                        "Employer document": requirement.get("source_filename", "Not stated"),
                        "Employer page / location": requirement.get("source_location", "Not stated"),
                        "Employer section": requirement.get("section_reference", "Not stated"),
                        "Employer clause": requirement.get("clause_reference", "Not stated"),
                        "Employer requirement": requirement.get("requirement_text", "Not stated"),
                        "Required value": requirement.get("required_value", "Not stated"),
                        "Unit": requirement.get("unit", "Not stated"),
                        "Employer evidence quote": requirement.get("evidence_quote", "Not stated"),
                        "Bidder document": result.get("bidder_document", "Not established"),
                        "Bidder page / location": result.get("bidder_location", "Not established"),
                        "Bidder section / clause": result.get("bidder_section_clause", "Not established"),
                        "Bidder response": result.get("bidder_response", "Not established"),
                        "Bidder evidence quote": result.get("evidence_quote", "Not established"),
                        "Compliance Status": result.get("compliance_status", "Clarification Required"),
                        "Technical comparison": result.get("technical_comparison", ""),
                        "Alternative assessment": result.get("alternative_assessment", ""),
                        "Deviation": result.get("deviation", ""),
                        "Advantages": result.get("advantages", ""),
                        "Disadvantages / risks": result.get("disadvantages_or_risks", ""),
                        "Responsible party": result.get("responsibility_party", "Unassigned / not established"),
                        "Responsibility evidence / basis": result.get("responsibility_basis", ""),
                        "AI evaluator comments": result.get("evaluator_comment", ""),
                        "Clarification required": result.get("clarification_question", ""),
                        "AI confidence": result.get("confidence", "Low"),
                        "Human reviewer decision": "Pending",
                        "Human reviewer comments": "",
                    }
                    output_rows.append(row)

                    progress.progress(index / len(requirements))
                    progress_text.write(
                        f"Assessed {index} of {len(requirements)} — "
                        f"{row['Equipment / System']}: {row['Compliance Status']}"
                    )
                    time.sleep(0.05)

                st.session_state["scrutiny_rows"] = output_rows
                st.session_state["project_name"] = project_name or "Unnamed tender"
                status.update(
                    label="Technical scrutiny completed.",
                    state="complete",
                    expanded=False,
                )

        except Exception as error:
            st.error(f"Analysis failed: {error}")
            st.caption(
                "If the error mentions the Groq model, verify that GROQ_MODEL "
                "is available in your Groq account. If it mentions JSON, retry "
                "once; persistent errors should be investigated before relying "
                "on the assessment."
            )

if "scrutiny_rows" in st.session_state:
    rows = st.session_state["scrutiny_rows"]
    st.divider()
    st.header("03 · Compliance matrix results")
    st.success(f"Assessment completed: {len(rows)} requirement(s).")

    dataframe = pd.DataFrame(rows)
    overview_columns = [
        "Sr. No.",
        "Equipment / System",
        "Parameter",
        "Compliance Status",
        "AI confidence",
        "Responsible party",
    ]
    st.dataframe(
        dataframe[overview_columns],
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        "Download detailed Excel compliance matrix",
        data=build_workbook(
            rows,
            st.session_state.get("project_name", "Unnamed tender"),
        ),
        file_name="technical_bid_scrutiny_report.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )

    with st.expander("View full assessment details"):
        st.dataframe(dataframe, use_container_width=True, hide_index=True)

st.divider()
st.caption(
    "Important: This is an AI-assisted preliminary assessment. Verify all "
    "requirements, quotations, references, deviations and responsibility "
    "allocations manually before using the matrix for procurement decisions. "
    "Do not upload confidential tender documents to an external AI service "
    "unless your organisation has approved that use."
)
