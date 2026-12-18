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

st.set_page_config(page_title="Technical Bid Scrutiny", page_icon="🧾", layout="wide")

# ---------------------------- Document extraction ----------------------------

def make_record(text: str, filename: str, location: str, kind: str) -> Optional[Dict[str, str]]:
    text = re.sub(r"\s+", " ", (text or "")).strip()
    if not text:
        return None
    return {"text": text, "filename": filename, "location": location, "kind": kind}

def extract_pdf(data: bytes, filename: str) -> List[Dict[str, str]]:
    records = []
    doc = fitz.open(stream=data, filetype="pdf")
    for i, page in enumerate(doc):
        txt = page.get_text("text")
        if txt.strip():
            rec = make_record(txt, filename, f"PDF page {i+1}", "PDF text")
            if rec: records.append(rec)
        else:
            # OCR only when a page has no extractable text.
            try:
                import pytesseract
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                img = Image.open(io.BytesIO(pix.tobytes("png")))
                ocr = pytesseract.image_to_string(img)
                rec = make_record(ocr, filename, f"PDF page {i+1} (OCR)", "OCR")
                if rec: records.append(rec)
            except Exception:
                records.append({
                    "text": "[No selectable text found. OCR unavailable or failed.]",
                    "filename": filename, "location": f"PDF page {i+1}", "kind": "OCR needed"
                })
    return records

def extract_docx(data: bytes, filename: str) -> List[Dict[str, str]]:
    doc = Document(io.BytesIO(data))
    records = []
    for i, p in enumerate(doc.paragraphs, start=1):
        rec = make_record(p.text, filename, f"Word paragraph {i} (page not reliably available)", "Word paragraph")
        if rec: records.append(rec)
    for ti, table in enumerate(doc.tables, start=1):
        for ri, row in enumerate(table.rows, start=1):
            vals = [c.text.strip().replace("\n", " / ") for c in row.cells]
            rec = make_record(" | ".join(vals), filename,
                              f"Word table {ti}, row {ri} (page not reliably available)", "Word table")
            if rec: records.append(rec)
    return records

def extract_xlsx(data: bytes, filename: str) -> List[Dict[str, str]]:
    wb = load_workbook(io.BytesIO(data), data_only=True, read_only=True)
    records = []
    for ws in wb.worksheets:
        for row in ws.iter_rows():
            vals = []
            for cell in row:
                if cell.value is not None:
                    vals.append(f"{cell.coordinate}={cell.value}")
            if vals:
                rec = make_record(" | ".join(vals), filename,
                                  f"Excel sheet '{ws.title}', row {row[0].row}", "Excel row")
                if rec: records.append(rec)
    return records

def extract_image(data: bytes, filename: str) -> List[Dict[str, str]]:
    try:
        import pytesseract
        img = Image.open(io.BytesIO(data))
        txt = pytesseract.image_to_string(img)
        rec = make_record(txt, filename, "Image (OCR; page not applicable)", "OCR")
        return [rec] if rec else []
    except Exception as e:
        return [{"text": f"[OCR unavailable: {e}]", "filename": filename,
                 "location": "Image", "kind": "OCR needed"}]

def extract_file(upload) -> List[Dict[str, str]]:
    data = upload.getvalue()
    name = upload.name
    ext = name.lower().rsplit(".", 1)[-1] if "." in name else ""
    if ext == "pdf": return extract_pdf(data, name)
    if ext == "docx": return extract_docx(data, name)
    if ext == "xlsx": return extract_xlsx(data, name)
    if ext in ("png", "jpg", "jpeg", "tif", "tiff", "bmp"): return extract_image(data, name)
    if ext == "doc":
        return [{"text": "[Legacy .doc is not supported in this version. Save as .docx and upload again.]",
                 "filename": name, "location": "Document", "kind": "Unsupported format"}]
    if ext == "xls":
        return [{"text": "[Legacy .xls is not supported in this version. Save as .xlsx and upload again.]",
                 "filename": name, "location": "Workbook", "kind": "Unsupported format"}]
    return []

def split_text(text: str, max_chars: int = 9000) -> List[str]:
    text = text.strip()
    if len(text) <= max_chars: return [text]
    parts, start = [], 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            cut = text.rfind(". ", start, end)
            if cut > start + max_chars * 0.55: end = cut + 1
        parts.append(text[start:end])
        start = end
    return parts

# ---------------------------- AI client ----------------------------

def groq_chat(api_key: str, model: str, system: str, user: str, temperature: float = 0.1) -> str:
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "temperature": temperature,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}]
    }
    response = requests.post(url, headers=headers, json=payload, timeout=180)
    if response.status_code >= 400:
        raise RuntimeError(f"Groq API error {response.status_code}: {response.text[:1200]}")
    return response.json()["choices"][0]["message"]["content"]

def parse_json(text: str) -> Any:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"(\[[\s\S]*\]|\{[\s\S]*\})", cleaned)
        if match:
            return json.loads(match.group(1))
        raise ValueError("The AI response was not valid JSON. Try again or use a different model.")

def records_to_text(records: List[Dict[str, str]]) -> str:
    return "\n\n".join(
        f"[SOURCE: {r['filename']} | {r['location']} | {r['kind']}]\n{r['text']}"
        for r in records
    )

def lexical_score(query: str, candidate: str) -> float:
    stop = {"the","and","for","with","from","that","this","shall","must","should","are","is","of","to","in","a","an","or"}
    q = {w for w in re.findall(r"[a-zA-Z0-9]+", query.lower()) if len(w) > 2 and w not in stop}
    c = {w for w in re.findall(r"[a-zA-Z0-9]+", candidate.lower()) if len(w) > 2 and w not in stop}
    return len(q & c) / max(1, len(q))

def extract_requirements(api_key: str, model: str, records: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    system = """You are a careful technical tender document analyst. Extract explicit employer technical requirements only.
Return a JSON array. Each item must have: equipment_or_system, requirement_text, parameter, required_value, unit,
clause_reference, section_reference, mandatory_or_preferred, source_filename, source_location, evidence_quote.
Do not invent clause numbers, page numbers, values, units, or requirements. If unavailable use 'Not stated'.
Split compound clauses into independently assessable requirements where practical. Keep evidence_quote short and verbatim.
Do not treat bidder content as employer requirements."""
    results = []
    for rec in records:
        for chunk in split_text(rec["text"]):
            user = f"Extract requirements from this source passage.\nSOURCE FILE: {rec['filename']}\nSOURCE LOCATION: {rec['location']}\nPASSAGE:\n{chunk}"
            parsed = parse_json(groq_chat(api_key, model, system, user))
            if isinstance(parsed, dict): parsed = parsed.get("requirements", [])
            if isinstance(parsed, list):
                for item in parsed:
                    if isinstance(item, dict):
                        item.setdefault("source_filename", rec["filename"])
                        item.setdefault("source_location", rec["location"])
                        results.append(item)
    return results

def analyse_requirement(api_key: str, model: str, requirement: Dict[str, Any],
                        bidder_records: List[Dict[str, str]]) -> Dict[str, Any]:
    query = " ".join(str(requirement.get(k, "")) for k in
                     ["equipment_or_system","requirement_text","parameter","required_value","unit"])
    ranked = sorted(bidder_records,
                    key=lambda r: lexical_score(query, r["text"]), reverse=True)[:6]
    evidence = "\n\n".join(
        f"[BIDDER SOURCE: {r['filename']} | {r['location']} | {r['kind']}]\n{r['text'][:6500]}"
        for r in ranked if r["text"].strip()
    )
    if not evidence:
        evidence = "[No bidder evidence extracted.]"
    system = """You are an independent technical bid scrutiny assistant. Compare the employer requirement with bidder evidence.
Return exactly one JSON object with these keys:
bidder_response, bidder_document, bidder_location, bidder_section_clause, evidence_quote,
compliance_status, alternative_assessment, technical_comparison, deviation, advantages,
disadvantages_or_risks, responsibility_party, responsibility_basis, evaluator_comment,
clarification_question, confidence.
Allowed compliance_status: Compliant, Partially Compliant, Non-Compliant, Alternative Proposed,
Not Addressed, Clarification Required.
Rules:
- Use only evidence in the supplied bidder passages. Never invent page numbers, clauses, line numbers, specifications, standards, commitments or responsible parties.
- If the source location is Word paragraph/table, preserve that location and say page not reliably available.
- If no matching evidence exists, use Not Addressed and state no evidence located.
- A higher/lower numeric value is not automatically better. Assess functional suitability only when the documents provide enough context; otherwise say engineering verification required.
- An alternative is not automatically compliant. Identify what differs and whether equivalence is demonstrated.
- Responsibility must be extracted from explicit scope/commitment language. If unclear, use 'Unassigned / not established'.
- Do not make final contractual acceptability decisions. Flag mandatory deviations for human review.
- confidence must be High, Medium, or Low.
- Keep comments concise but technically meaningful."""
    user = (
        "EMPLOYER REQUIREMENT:\n" + json.dumps(requirement, ensure_ascii=False) +
        "\n\nBIDDER SOURCE PASSAGES:\n" + evidence +
        "\n\nReturn one JSON object only."
    )
    parsed = parse_json(groq_chat(api_key, model, system, user))
    if isinstance(parsed, list) and parsed: parsed = parsed[0]
    if not isinstance(parsed, dict): raise ValueError("AI returned an unexpected response.")
    return parsed

# ---------------------------- Excel output ----------------------------

def build_workbook(rows: List[Dict[str, Any]], project_name: str) -> bytes:
    df = pd.DataFrame(rows)
    summary = pd.DataFrame([
        ["Project", project_name],
        ["Total assessed requirements", len(df)],
        ["Compliant", int((df.get("Compliance Status", pd.Series(dtype=str)) == "Compliant").sum())],
        ["Partially compliant", int((df.get("Compliance Status", pd.Series(dtype=str)) == "Partially Compliant").sum())],
        ["Non-compliant", int((df.get("Compliance Status", pd.Series(dtype=str)) == "Non-Compliant").sum())],
        ["Alternative proposed", int((df.get("Compliance Status", pd.Series(dtype=str)) == "Alternative Proposed").sum())],
        ["Not addressed", int((df.get("Compliance Status", pd.Series(dtype=str)) == "Not Addressed").sum())],
        ["Clarification required", int((df.get("Compliance Status", pd.Series(dtype=str)) == "Clarification Required").sum())],
        ["Important note", "AI-assisted preliminary assessment. Human technical and contractual review is mandatory."]
    ], columns=["Metric", "Value"])
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        summary.to_excel(writer, index=False, sheet_name="Summary")
        df.to_excel(writer, index=False, sheet_name="Compliance Matrix")
        ws = writer.book["Compliance Matrix"]
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        for cell in ws[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="1F4E78")
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        for col in ws.columns:
            letter = get_column_letter(col[0].column)
            max_len = min(48, max(12, max(len(str(c.value or "")) for c in col[:80]) + 2))
            ws.column_dimensions[letter].width = max_len
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        ws2 = writer.book["Summary"]
        ws2.column_dimensions["A"].width = 34
        ws2.column_dimensions["B"].width = 100
        for cell in ws2[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="1F4E78")
    output.seek(0)
    return output.getvalue()

# ---------------------------- UI ----------------------------

st.title("🧾 Technical Bid Scrutiny")
st.caption("AI-assisted, evidence-traceable technical compliance assessment — Version 1.0")

with st.sidebar:
    st.header("AI configuration")
    api_key = st.text_input("Groq API key", type="password", value=os.getenv("GROQ_API_KEY", ""))
    model = st.text_input("Groq model ID", value=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
                          help="Use a model currently available in your Groq account.")
    st.divider()
    st.caption("Your API key is used for requests during this session. Do not share it or commit it to source control.")
    st.caption("For confidential tenders, obtain organizational approval before sending documents to an external AI provider.")

project_name = st.text_input("Project / tender name", placeholder="Enter project or tender reference")

tab1, tab2, tab3 = st.tabs(["1 · Employer requirements", "2 · Bidder proposal", "3 · Scrutiny & export"])

with tab1:
    st.subheader("Upload employer's technical requirements")
    req_files = st.file_uploader("Select requirement documents", type=["pdf","docx","xlsx","png","jpg","jpeg","tif","tiff","bmp"],
                                 accept_multiple_files=True, key="requirements")
    st.info("Upload technical specifications, employer requirements, equipment schedules and scope documents.")
with tab2:
    st.subheader("Upload bidder's technical proposal")
    bid_files = st.file_uploader("Select bidder documents", type=["pdf","docx","xlsx","png","jpg","jpeg","tif","tiff","bmp"],
                                 accept_multiple_files=True, key="bidder")
    st.info("Upload technical proposal, compliance statements, datasheets, equipment schedules and responsibility matrices.")

with tab3:
    st.subheader("Run technical scrutiny")
    st.warning("Version 1.0 is a preliminary assessment tool. It does not replace the appointed technical evaluation committee or contractual interpretation.")
    if st.button("🔎 Extract, compare and assess", type="primary", use_container_width=True):
        if not api_key:
            st.error("Enter your Groq API key in the sidebar.")
        elif not req_files or not bid_files:
            st.error("Upload at least one employer requirement document and one bidder proposal document.")
        else:
            try:
                with st.status("Extracting employer documents...", expanded=True) as status:
                    req_records = []
                    for f in req_files:
                        req_records.extend(extract_file(f))
                    st.write(f"Extracted {len(req_records)} source passages from employer documents.")
                    st.write("Extracting bidder documents...")
                    bid_records = []
                    for f in bid_files:
                        bid_records.extend(extract_file(f))
                    st.write(f"Extracted {len(bid_records)} source passages from bidder documents.")
                    if not req_records or not bid_records:
                        raise ValueError("No usable text was extracted. Check the files and OCR setup.")
                    if any("OCR unavailable" in r["text"] or "OCR needed" in r["kind"] for r in req_records + bid_records):
                        st.warning("Some scanned pages could not be read. Install Tesseract OCR and ensure it is on the system PATH, then rerun.")
                    st.write("Extracting employer requirements with AI...")
                    requirements = extract_requirements(api_key, model, req_records)
                    if not requirements:
                        raise ValueError("No requirements were extracted. Check document quality or try another model.")
                    st.write(f"Extracted {len(requirements)} assessable requirement(s).")
                    st.write("Matching bidder evidence and assessing each requirement...")
                    output_rows = []
                    for idx, req in enumerate(requirements, start=1):
                        result = analyse_requirement(api_key, model, req, bid_records)
                        row = {
                            "Sr. No.": idx,
                            "Equipment / System": req.get("equipment_or_system", "Not stated"),
                            "Parameter": req.get("parameter", "Not stated"),
                            "Employer document": req.get("source_filename", "Not stated"),
                            "Employer page / location": req.get("source_location", "Not stated"),
                            "Employer section": req.get("section_reference", "Not stated"),
                            "Employer clause": req.get("clause_reference", "Not stated"),
                            "Employer requirement": req.get("requirement_text", "Not stated"),
                            "Required value": req.get("required_value", "Not stated"),
                            "Unit": req.get("unit", "Not stated"),
                            "Employer evidence quote": req.get("evidence_quote", "Not stated"),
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
                            "Human reviewer comments": ""
                        }
                        output_rows.append(row)
                        st.write(f"Assessed {idx} of {len(requirements)}: {row['Equipment / System']} — {row['Compliance Status']}")
                    st.session_state["scrutiny_rows"] = output_rows
                    st.session_state["req_count"] = len(requirements)
                    status.update(label="Technical scrutiny completed.", state="complete", expanded=False)
            except Exception as e:
                st.error(f"Analysis failed: {e}")

    if "scrutiny_rows" in st.session_state:
        rows = st.session_state["scrutiny_rows"]
        st.success(f"Assessment available: {len(rows)} requirement(s).")
        df = pd.DataFrame(rows)
        st.dataframe(df[["Sr. No.","Equipment / System","Parameter","Compliance Status","AI confidence","Responsible party"]],
                     use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Download detailed Excel compliance matrix",
            data=build_workbook(rows, project_name or "Unnamed tender"),
            file_name="technical_bid_scrutiny_report.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True
        )
        st.download_button(
            "⬇️ Download extracted assessment as CSV",
            data=df.to_csv(index=False).encode("utf-8-sig"),
            file_name="technical_bid_scrutiny_report.csv",
            mime="text/csv",
            use_container_width=True
        )

st.divider()
st.caption("V1.0 limitations: DOCX pagination is not reliably recoverable; OCR requires Tesseract installed locally; line-level citations are not guaranteed; all AI findings require human verification.")
