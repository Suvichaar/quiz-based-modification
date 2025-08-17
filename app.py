# app.py
# Streamlit app: OCR (Azure Document Intelligence) → GPT structuring → placeholders → merge into AMP HTML → S3
# New: subject/quality knobs, background images (subject-aware), web+YouTube refs via Perplexity/Bing, "analytical sense" pass.
#
# Required secrets in .streamlit/secrets.toml:
#   # --- Azure (existing) ---
#   AZURE_DI_ENDPOINT="https://<your-di>.cognitiveservices.azure.com/"
#   AZURE_API_KEY="<cog services key>"
#   AZURE_OPENAI_ENDPOINT="https://<your-openai>.openai.azure.com/"
#   AZURE_OPENAI_API_VERSION="2024-08-01-preview"
#   AZURE_OPENAI_API_KEY="<azure openai key>"
#   GPT_DEPLOYMENT="gpt-4"   # your Azure OpenAI deployment name
#
#   # --- S3 / CDN (existing) ---
#   AWS_ACCESS_KEY=""
#   AWS_SECRET_KEY=""
#   AWS_REGION="ap-south-1"
#   AWS_BUCKET="suvichaarapp"
#   HTML_S3_PREFIX="webstory-html"
#   CDN_HTML_BASE="https://cdn.suvichaar.org/"
#
#   # --- (NEW) Search & references (optional) ---
#   PERPLEXITY_API_KEY=""      # preferred, if present uses Perplexity "sonar" online model for citations
#   BING_SEARCH_KEY=""         # fallback web search if Perplexity key absent
#   YOUTUBE_API_KEY=""         # YouTube search for explainer links
#
#   # --- (NEW) Images / background (optional) ---
#   UNSPLASH_ACCESS_KEY=""     # to auto-fetch cover/results/slide backgrounds; if empty uses DEFAULT_* fallbacks
#   DEFAULT_COVER_IMAGE="https://media.suvichaar.org/placeholders/portrait_cover.jpg"
#   DEFAULT_RESULTS_BG_IMAGE="https://media.suvichaar.org/placeholders/results_bg.jpg"
#   CLOUDFRONT_IMG_BASE="https://stories.suvichaar.org/"  # optional: will produce resized URLs if provided
#
#   # --- (NEW) Default knobs (optional) ---
#   DEFAULT_LANGUAGE="hi"              # "hi" or "en"
#   DEFAULT_SUBJECT="सामान्य ज्ञान"
#   DEFAULT_DIFFICULTY="मध्यम"        # आसान | मध्यम | कठिन
#   DEFAULT_EXAM_PROFILE="UPSC"        # UPSC/SSC/CBSE-10/etc.

import io
import json
import re
import base64
import urllib.parse
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import requests
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image
from azure.core.credentials import AzureKeyCredential
from azure.ai.documentintelligence import DocumentIntelligenceClient
from openai import AzureOpenAI
import boto3

# ---------------------------
# Streamlit page config
# ---------------------------
st.set_page_config(
    page_title="OCR → GPT Structuring (Quiz JSON) + Refs + BG Images",
    page_icon="🧠",
    layout="centered"
)
st.title("🧠 OCR → GPT Structuring → Refs → AMP Web Story")
st.caption("Upload an image (OCR) or structured JSON + AMP HTML template → subject/quality knobs → refined explanations with sources → background images → upload to S3.")

# ---------------------------
# Secrets / Config (from st.secrets)
# ---------------------------
try:
    # Azure
    AZURE_DI_ENDPOINT = st.secrets["AZURE_DI_ENDPOINT"]
    AZURE_API_KEY = st.secrets["AZURE_API_KEY"]

    AZURE_OPENAI_ENDPOINT = st.secrets["AZURE_OPENAI_ENDPOINT"]
    AZURE_OPENAI_API_VERSION = st.secrets.get("AZURE_OPENAI_API_VERSION", "2024-08-01-preview")
    AZURE_OPENAI_API_KEY = st.secrets.get("AZURE_OPENAI_API_KEY", AZURE_API_KEY)
    GPT_DEPLOYMENT = st.secrets.get("GPT_DEPLOYMENT", "gpt-4")

    # S3/CDN
    AWS_ACCESS_KEY = st.secrets.get("AWS_ACCESS_KEY")
    AWS_SECRET_KEY = st.secrets.get("AWS_SECRET_KEY")
    AWS_SESSION_TOKEN = st.secrets.get("AWS_SESSION_TOKEN")  # optional
    AWS_REGION = st.secrets.get("AWS_REGION", "ap-south-1")
    AWS_BUCKET = st.secrets.get("AWS_BUCKET", "suvichaarapp")
    HTML_S3_PREFIX = st.secrets.get("HTML_S3_PREFIX", "webstory-html")
    CDN_HTML_BASE = st.secrets.get("CDN_HTML_BASE", "https://cdn.suvichaar.org/")

    # Search & refs
    PERPLEXITY_API_KEY = st.secrets.get("PERPLEXITY_API_KEY", "")
    BING_SEARCH_KEY = st.secrets.get("BING_SEARCH_KEY", "")
    YOUTUBE_API_KEY = st.secrets.get("YOUTUBE_API_KEY", "")

    # Images
    UNSPLASH_ACCESS_KEY = st.secrets.get("UNSPLASH_ACCESS_KEY", "")
    DEFAULT_COVER_IMAGE = st.secrets.get("DEFAULT_COVER_IMAGE", "")
    DEFAULT_RESULTS_BG_IMAGE = st.secrets.get("DEFAULT_RESULTS_BG_IMAGE", "")
    CLOUDFRONT_IMG_BASE = st.secrets.get("CLOUDFRONT_IMG_BASE", "")

    # Defaults
    DEFAULT_LANGUAGE = st.secrets.get("DEFAULT_LANGUAGE", "hi")
    DEFAULT_SUBJECT = st.secrets.get("DEFAULT_SUBJECT", "सामान्य ज्ञान")
    DEFAULT_DIFFICULTY = st.secrets.get("DEFAULT_DIFFICULTY", "मध्यम")
    DEFAULT_EXAM_PROFILE = st.secrets.get("DEFAULT_EXAM_PROFILE", "UPSC")
except Exception:
    st.error("Missing secrets. Please set Azure/S3 config in .streamlit/secrets.toml")
    st.stop()

# ---------------------------
# Clients
# ---------------------------
di_client = DocumentIntelligenceClient(
    endpoint=AZURE_DI_ENDPOINT,
    credential=AzureKeyCredential(AZURE_API_KEY)
)
gpt_client = AzureOpenAI(
    api_key=AZURE_OPENAI_API_KEY,
    api_version=AZURE_OPENAI_API_VERSION,
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
)

@st.cache_resource(show_spinner=False)
def s3_client():
    kwargs = dict(
        aws_access_key_id=AWS_ACCESS_KEY,
        aws_secret_access_key=AWS_SECRET_KEY,
        region_name=AWS_REGION,
    )
    if AWS_SESSION_TOKEN:
        kwargs["aws_session_token"] = AWS_SESSION_TOKEN
    return boto3.client("s3", **kwargs)

def s3_put_text_file(bucket: str, key: str, body: bytes, content_type: str,
                     cache_control: str = "public, max-age=31536000, immutable"):
    s3 = s3_client()
    try:
        s3.put_object(
            Bucket=bucket,
            Key=key,
            Body=body,
            ContentType=content_type,
            CacheControl=cache_control,
        )
    except Exception as e:
        return {"ok": False, "etag": None, "key": key, "len": len(body), "error": f"put_object failed: {e}"}
    try:
        head = s3.head_object(Bucket=bucket, Key=key)
        etag = head.get("ETag", "").strip('"')
        cl = int(head.get("ContentLength", 0))
        ok = cl == len(body)
        return {"ok": ok, "etag": etag, "key": key, "len": cl, "error": None if ok else f"size mismatch {cl}!={len(body)}"}
    except Exception as e:
        return {"ok": False, "etag": None, "key": key, "len": 0, "error": f"head_object failed: {e}"}

# ---------------------------
# Prompts (refined)
# ---------------------------
SYSTEM_PROMPT_OCR_TO_QA = """
You receive Hindi (or Hinglish) quiz text. Each question typically shows four options (A–D),
a marked correct answer (e.g., "उत्तर: (B)" or "व्याख्या (B)"), and sometimes an explanation (व्याख्या).
Return STRICT JSON with:
{
  "questions": [
    {
      "question": "<string>",
      "options": {"A": "<string>", "B": "<string>", "C": "<string>", "D": "<string>"},
      "correct_option": "A|B|C|D",
      "explanation": "<string (may be empty if absent)>"
    },
    ...
  ]
}
- Preserve math/names/years.
- If any field is missing in OCR, infer minimally and keep it short. Do not invent facts.
"""

SYSTEM_PROMPT_QA_TO_PLACEHOLDERS = """
You are given:
- subject (e.g., इतिहास/विज्ञान/भूगोल/राजव्यवस्था/कम्प्यूटर/जीके/मैथ)
- difficulty (आसान/मध्यम/कठिन)
- exam_profile (UPSC/SSC/CBSE-10/etc.)
- language ("hi" or "en")
- A JSON with key "questions": list[{question, options:{A..D}, correct_option, explanation}]

Produce a SINGLE flat JSON with EXACTLY these keys (strings only):
pagetitle, storytitle, typeofquiz, potraitcoverurl,
s1title1, s1text1,

s2questionHeading, s2question1, s2option1, s2option1attr, s2option2, s2option2attr, s2option3, s2option3attr, s2option4, s2option4attr, s2attachment1,

s3questionHeading, s3question1, s3option1, s3option1attr, s3option2, s3option2attr, s3option3, s3option3attr, s3option4, s3option4attr, s3attachment1,

s4questionHeading, s4question1, s4option1, s4option1attr, s4option2, s4option2attr, s4option3, s4option3attr, s4option4, s4option4attr, s4attachment1,

s5questionHeading, s5question1, s5option1, s5option1attr, s5option2, s5option2attr, s5option3, s5option3attr, s5option4, s5option4attr, s5attachment1,

s6questionHeading, s6question1, s6option1, s6option1attr, s6option2, s6option2attr, s6option3, s6option3attr, s6option4, s6option4attr, s6attachment1,

results_bg_image, results_prompt_text, results1_text, results2_text, results3_text

Mapping:
- sNquestion1 ← questions[N-2].question (N=2..6); if fewer questions, leave remaining empty strings.
- sNoption1..4 ← options A..D text (empty if missing).
- Correct option's attr = "correct", others "".
- sNattachment1 ← original explanation (can be empty here, will be refined later).
- sNquestionHeading ← "प्रश्न {N-1}" in Hindi if language="hi" else "Question {N-1}".
- pagetitle/storytitle reflect subject + exam_profile; concise; language-aware.
- typeofquiz: e.g., "शैक्षिक क्विज़" or "Educational Quiz".
- s1: short intro (title 2–5 words; text 1–2 lines); language-aware.
- results_*: friendly strings; results_bg_image leave empty (will be filled later).
Return ONLY JSON.
""".strip()

SYSTEM_PROMPT_ANALYTICAL_SENSE = """
Tighten and clarify a short educational explanation for a multiple-choice correct answer.
Rules:
- Keep it concise (2–4 sentences), factual, and exam-oriented.
- Avoid chain-of-thought style; no step-by-step internal reasoning.
- If terms/dates appear, define briefly.
- Language must match the requested language code ("hi" Hindi or "en" English).
Return ONLY the improved explanation text.
"""

SYSTEM_PROMPT_COMPOSE_EXPLANATION_WITH_SOURCES = """
You will be given:
- language code ("hi" or "en")
- subject, difficulty, and exam profile
- the question, correct option text, and optional initial explanation
- a small set of source URLs (web + YouTube)

Task:
Write a short (2–4 sentence) explanation that:
1) directly answers why the correct option is correct,
2) is accurate and exam-ready,
3) uses very compact phrasing,
4) ends with a "Sources:" line listing 2–4 short domain+path links (no markdown, keep plain text).
Language must match the provided language code.
Avoid chain-of-thought and avoid any speculative claims. If sources conflict, choose the mainstream one.
Return ONLY the final explanation text.
"""

# ---------------------------
# Helpers
# ---------------------------
def clean_model_json(txt: str) -> str:
    fenced = re.findall(r"```(?:json)?\s*(.*?)```", txt, flags=re.DOTALL)
    if fenced:
        return fenced[0].strip()
    return txt.strip()

def ocr_extract(image_bytes: bytes) -> str:
    poller = di_client.begin_analyze_document(model_id="prebuilt-read", body=image_bytes)
    result = poller.result()
    if getattr(result, "paragraphs", None):
        return "\n".join([p.content for p in result.paragraphs]).strip()
    if getattr(result, "content", None):
        return result.content.strip()
    lines = []
    for page in getattr(result, "pages", []) or []:
        for line in getattr(page, "lines", []) or []:
            if getattr(line, "content", None):
                lines.append(line.content)
    return "\n".join(lines).strip()

def gpt_ocr_text_to_questions(raw_text: str) -> dict:
    resp = gpt_client.chat.completions.create(
        model=GPT_DEPLOYMENT, temperature=0,
        messages=[{"role":"system","content":SYSTEM_PROMPT_OCR_TO_QA},
                  {"role":"user","content":raw_text}]
    )
    content = clean_model_json(resp.choices[0].message.content)
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", content, flags=re.DOTALL)
        if not m:
            raise
        return json.loads(m.group(0))

def gpt_questions_to_placeholders(questions_data: dict,
                                  subject: str, difficulty: str,
                                  exam_profile: str, language_code: str) -> dict:
    user_payload = {
        "subject": subject,
        "difficulty": difficulty,
        "exam_profile": exam_profile,
        "language": language_code,
        "questions": questions_data.get("questions", [])
    }
    resp = gpt_client.chat.completions.create(
        model=GPT_DEPLOYMENT, temperature=0,
        messages=[
            {"role":"system","content":SYSTEM_PROMPT_QA_TO_PLACEHOLDERS},
            {"role":"user","content":json.dumps(user_payload, ensure_ascii=False)}
        ],
    )
    content = clean_model_json(resp.choices[0].message.content)
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", content, flags=re.DOTALL)
        if not m:
            raise
        return json.loads(m.group(0))

def build_attr_value(key: str, val: str) -> str:
    if not key.endswith("attr") or not val:
        return ""
    m = re.match(r"s(\d+)option(\d)attr$", key)
    if m and val.strip().lower() == "correct":
        return f"option-{m.group(2)}-correct"
    return val

def fill_template(template: str, data: dict) -> str:
    rendered = {}
    for k, v in data.items():
        if k.endswith("attr"):
            rendered[k] = build_attr_value(k, str(v))
        else:
            rendered[k] = "" if v is None else str(v)
    html = template
    for k, v in rendered.items():
        html = html.replace(f"{{{{{k}}}}}", v)
        html = html.replace(f"{{{{{k}|safe}}}}", v)
    return html

def render_html_preview(html_str: str, height: int = 900):
    components.html(html_str, height=height, scrolling=True)

def slugify(text: str) -> str:
    s = (text or "webstory").strip().lower()
    s = re.sub(r"[:/\\]+", "-", s)
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^a-z0-9_\-\.]", "", s)
    return s or "webstory"

# ---------------------------
# (NEW) Background image helpers
# ---------------------------
def cf_resize(url: str, width: int = 720, height: int = 1200, fit: str = "cover") -> str:
    if not CLOUDFRONT_IMG_BASE:
        return url
    payload = {"width": width, "height": height, "fit": fit, "url": url}
    b64 = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode()
    return f"{CLOUDFRONT_IMG_BASE.rstrip('/')}/{b64}"

@st.cache_data(show_spinner=False, ttl=3600)
def unsplash_search(query: str, per_page: int = 1) -> List[str]:
    if not UNSPLASH_ACCESS_KEY:
        return []
    try:
        q = urllib.parse.quote_plus(query)
        url = f"https://api.unsplash.com/search/photos?query={q}&per_page={per_page}&orientation=portrait"
        headers = {"Authorization": f"Client-ID {UNSPLASH_ACCESS_KEY}"}
        r = requests.get(url, headers=headers, timeout=12)
        r.raise_for_status()
        data = r.json()
        urls = []
        for item in data.get("results", []):
            # prefer 'urls'->'regular' as a solid default
            u = item.get("urls", {}).get("regular")
            if u:
                urls.append(u)
        return urls
    except Exception:
        return []

def subject_bg_query(subject: str) -> str:
    # simple mapping for nicer images
    mapping = {
        "इतिहास": "Indian history heritage monument texture minimal poster background",
        "भूगोल": "maps terrain satellite abstract minimal portrait background",
        "विज्ञान": "science abstract molecules lab minimal portrait background",
        "राजव्यवस्था": "parliament law justice minimal portrait background",
        "कम्प्यूटर": "technology circuit board code minimal portrait background",
        "गणित": "math geometry equations chalkboard minimal portrait background",
        "सामान्य ज्ञान": "general knowledge education abstract minimal portrait background",
    }
    return mapping.get(subject.strip(), f"{subject} minimal portrait background")

def ensure_backgrounds(placeholders: Dict[str, str], subject: str) -> Dict[str, str]:
    # Cover
    cover = placeholders.get("potraitcoverurl", "").strip()
    if not cover:
        q = subject_bg_query(subject)
        urls = unsplash_search(q, per_page=1)
        chosen = urls[0] if urls else (DEFAULT_COVER_IMAGE or "")
        if chosen:
            placeholders["potraitcoverurl"] = cf_resize(chosen)
    # Results BG
    rbg = placeholders.get("results_bg_image", "").strip()
    if not rbg:
        q2 = f"{subject} celebratory education gradient minimal portrait background"
        urls2 = unsplash_search(q2, per_page=1)
        chosen2 = urls2[0] if urls2 else (DEFAULT_RESULTS_BG_IMAGE or placeholders.get("potraitcoverurl", ""))
        if chosen2:
            placeholders["results_bg_image"] = cf_resize(chosen2)
    return placeholders

# ---------------------------
# (NEW) Web + YouTube references
# ---------------------------
def extract_urls_from_text(text: str) -> List[str]:
    return re.findall(r"https?://[^\s)>\]]+", text)

@st.cache_data(show_spinner=False, ttl=1800)
def perplexity_search(query: str, max_urls: int = 4) -> List[str]:
    if not PERPLEXITY_API_KEY:
        return []
    try:
        url = "https://api.perplexity.ai/chat/completions"
        payload = {
            "model": "llama-3.1-sonar-small-online",
            "messages": [
                {"role":"system","content":"You are a research assistant. Provide 3-6 high-quality URLs for factual verification."},
                {"role":"user","content": query}
            ],
            "max_tokens": 500,
            "temperature": 0.0,
            "top_p": 1.0,
        }
        headers = {"Authorization": f"Bearer {PERPLEXITY_API_KEY}", "Content-Type": "application/json"}
        r = requests.post(url, headers=headers, json=payload, timeout=20)
        r.raise_for_status()
        data = r.json()
        urls = []
        # preferred: citations field
        for ch in data.get("choices", []):
            cites = ch.get("message", {}).get("citations", [])
            if cites:
                urls.extend(cites)
            content = ch.get("message", {}).get("content", "")
            urls.extend(extract_urls_from_text(content))
        # de-dup, trim
        dedup = []
        for u in urls:
            if u not in dedup:
                dedup.append(u)
        return dedup[:max_urls]
    except Exception:
        return []

@st.cache_data(show_spinner=False, ttl=1800)
def bing_web_search(query: str, max_urls: int = 4) -> List[str]:
    if not BING_SEARCH_KEY:
        return []
    try:
        url = "https://api.bing.microsoft.com/v7.0/search"
        headers = {"Ocp-Apim-Subscription-Key": BING_SEARCH_KEY}
        params = {"q": query, "count": max_urls, "mkt": "en-IN", "textDecorations": False}
        r = requests.get(url, headers=headers, params=params, timeout=12)
        r.raise_for_status()
        data = r.json()
        urls = []
        for it in data.get("webPages", {}).get("value", []):
            u = it.get("url")
            if u:
                urls.append(u)
        return urls[:max_urls]
    except Exception:
        return []

@st.cache_data(show_spinner=False, ttl=1800)
def youtube_search(query: str, max_results: int = 3) -> List[str]:
    if not YOUTUBE_API_KEY:
        return []
    try:
        url = "https://www.googleapis.com/youtube/v3/search"
        params = {
            "part": "snippet",
            "q": query,
            "type": "video",
            "maxResults": max_results,
            "key": YOUTUBE_API_KEY,
            "relevanceLanguage": "hi",
            "safeSearch": "moderate",
            "videoDuration": "short"
        }
        r = requests.get(url, params=params, timeout=12)
        r.raise_for_status()
        data = r.json()
        urls = []
        for item in data.get("items", []):
            vid = item.get("id", {}).get("videoId")
            if vid:
                urls.append(f"https://www.youtube.com/watch?v={vid}")
        return urls
    except Exception:
        return []

def pick_sources(web_urls: List[str], yt_urls: List[str], limit: int = 4) -> List[str]:
    # Prefer 2 web + 1-2 YT
    chosen = []
    for u in web_urls[:2]:
        chosen.append(u)
    for u in yt_urls[:2]:
        if len(chosen) >= limit:
            break
        chosen.append(u)
    # pad with web if still short
    for u in web_urls[2:]:
        if len(chosen) >= limit:
            break
        chosen.append(u)
    return chosen[:limit]

def host_path(u: str) -> str:
    try:
        p = urllib.parse.urlparse(u)
        host = (p.netloc or "").replace("www.", "")
        path = (p.path or "").strip("/")
        short = f"{host}/{path}" if path else host
        return short[:80]
    except Exception:
        return u[:80]

def compose_explanation_with_sources(question: str, correct_text: str, initial_exp: str,
                                     subject: str, difficulty: str, exam_profile: str,
                                     language_code: str, sources: List[str]) -> str:
    src_list = "\n".join(sources)
    user_payload = {
        "language": language_code,
        "subject": subject,
        "difficulty": difficulty,
        "exam_profile": exam_profile,
        "question": question,
        "correct_option_text": correct_text,
        "initial_explanation": initial_exp,
        "sources": sources
    }
    resp = gpt_client.chat.completions.create(
        model=GPT_DEPLOYMENT, temperature=0,
        messages=[
            {"role":"system","content":SYSTEM_PROMPT_COMPOSE_EXPLANATION_WITH_SOURCES},
            {"role":"user","content":json.dumps(user_payload, ensure_ascii=False)}
        ]
    )
    return resp.choices[0].message.content.strip()

def analytical_sense_cleanup(text: str, language_code: str) -> str:
    payload = {"language": language_code, "text": text}
    resp = gpt_client.chat.completions.create(
        model=GPT_DEPLOYMENT, temperature=0.1,
        messages=[
            {"role":"system","content":SYSTEM_PROMPT_ANALYTICAL_SENSE},
            {"role":"user","content":json.dumps(payload, ensure_ascii=False)}
        ]
    )
    return resp.choices[0].message.content.strip()

# ---------------------------
# 🧩 All-in-one Builder UI
# ---------------------------
tab_all, = st.tabs(["All-in-one Builder"])

with tab_all:
    st.subheader("Build final AMP HTML from image or structured JSON")
    st.caption("Now with subject/quality knobs, auto background images, web/YouTube references, and analytical cleanup.")

    # Subject & quality knobs
    colA, colB = st.columns(2)
    with colA:
        language_code = st.selectbox("Language", ["hi", "en"], index=0 if DEFAULT_LANGUAGE=="hi" else 1)
        subject = st.selectbox(
            "Subject",
            ["इतिहास","भूगोल","विज्ञान","राजव्यवस्था","कम्प्यूटर","गणित","सामान्य ज्ञान","Other"],
            index=6 if DEFAULT_SUBJECT=="सामान्य ज्ञान" else 0
        )
        if subject == "Other":
            subject = st.text_input("Custom subject", value=DEFAULT_SUBJECT)
    with colB:
        difficulty = st.selectbox("Difficulty", ["आसान","मध्यम","कठिन"],
                                  index=["आसान","मध्यम","कठिन"].index(DEFAULT_DIFFICULTY) if DEFAULT_DIFFICULTY in ["आसान","मध्यम","कठिन"] else 1)
        exam_profile = st.text_input("Exam profile", value=DEFAULT_EXAM_PROFILE)

    # Refinement toggles
    st.markdown("**Refinement Options**")
    colC, colD, colE = st.columns(3)
    with colC:
        add_web_refs = st.toggle("Refine explanations with web refs", value=True)
    with colD:
        add_yt_refs = st.toggle("Add YouTube links", value=True)
    with colE:
        do_analytical = st.toggle("Analytical sense cleanup", value=True)

    # Background images
    st.markdown("**Background Images**")
    colI, colJ = st.columns(2)
    with colI:
        auto_bg = st.toggle("Auto-fill cover & results BG", value=True,
                            help="Uses Unsplash if key present, else falls back to defaults.")
    with colJ:
        custom_cover = st.text_input("Override cover image URL (optional)", value="")
    custom_results_bg = st.text_input("Override results background URL (optional)", value="")

    # Mode & uploads
    mode = st.radio("Choose input", ["Image (OCR → JSON)", "Structured JSON (skip OCR)"], horizontal=True)
    up_tpl = st.file_uploader("📎 Upload AMP HTML template", type=["html", "htm"], key="tpl")
    show_debug = st.toggle("Show OCR / JSON previews", value=False)

    questions_data = None

    if mode == "Image (OCR → JSON)":
        up_img = st.file_uploader("📎 Upload quiz image (JPG/PNG)", type=["jpg","jpeg","png"], key="img")
        if up_img:
            img_bytes = up_img.getvalue()
            try:
                if show_debug:
                    st.image(Image.open(io.BytesIO(img_bytes)).convert("RGB"), caption="Uploaded image", use_container_width=True)
                with st.spinner("🔍 OCR (Azure Document Intelligence)…"):
                    raw_text = ocr_extract(img_bytes)
                if not raw_text.strip():
                    st.error("OCR returned empty text. Try a clearer image.")
                    st.stop()
                if show_debug:
                    with st.expander("📄 OCR Text"):
                        st.text(raw_text[:4000] if len(raw_text) > 4000 else raw_text)
                with st.spinner("🤖 Parsing OCR into questions JSON…"):
                    questions_data = gpt_ocr_text_to_questions(raw_text)
                if show_debug:
                    with st.expander("🧱 Structured Questions JSON"):
                        st.code(json.dumps(questions_data, ensure_ascii=False, indent=2)[:4000], language="json")
            except Exception as e:
                st.error(f"Failed to process image → JSON: {e}")
                st.stop()
    else:
        up_json = st.file_uploader("📎 Upload structured questions JSON", type=["json"], key="json")
        if up_json:
            try:
                questions_data = json.loads(up_json.getvalue().decode("utf-8"))
                if show_debug:
                    with st.expander("🧱 Structured Questions JSON"):
                        st.code(json.dumps(questions_data, ensure_ascii=False, indent=2)[:4000], language="json")
            except Exception as e:
                st.error(f"Invalid JSON: {e}")
                st.stop()

    build = st.button("🛠️ Build final HTML", disabled=not (questions_data and up_tpl))

    if build and questions_data and up_tpl:
        try:
            # → placeholders
            with st.spinner("🧩 Generating placeholders (subject/quality aware)…"):
                placeholders = gpt_questions_to_placeholders(
                    questions_data, subject=subject, difficulty=difficulty,
                    exam_profile=exam_profile, language_code=language_code
                )
                if show_debug:
                    with st.expander("🧩 Placeholder JSON (pre-refinement)"):
                        st.code(json.dumps(placeholders, ensure_ascii=False, indent=2)[:4000], language="json")

            # background images
            if auto_bg:
                placeholders = ensure_backgrounds(placeholders, subject)
            if custom_cover.strip():
                placeholders["potraitcoverurl"] = custom_cover.strip()
            if custom_results_bg.strip():
                placeholders["results_bg_image"] = custom_results_bg.strip()

            # refine explanations with refs + analytical sense
            qs = questions_data.get("questions", [])
            if qs:
                with st.spinner("🔗 Searching references and polishing explanations…"):
                    for idx in range(2, 7):  # s2..s6
                        qi = idx - 2
                        if qi >= len(qs):
                            # ensure empties for template safety
                            placeholders.setdefault(f"s{idx}attachment1", "")
                            continue

                        qobj = qs[qi]
                        question_txt = qobj.get("question", "").strip()
                        correct_key = qobj.get("correct_option", "").strip()
                        options = qobj.get("options", {}) or {}
                        correct_text = options.get(correct_key, "").strip()
                        initial_exp = placeholders.get(f"s{idx}attachment1", qobj.get("explanation","")).strip()

                        # gather sources
                        web_urls = []
                        if PERPLEXITY_API_KEY:
                            web_urls = perplexity_search(f"{subject} {question_txt}", max_urls=6)
                        elif BING_SEARCH_KEY:
                            web_urls = bing_web_search(f"{subject} {question_txt}", max_urls=6)

                        yt_urls = youtube_search(f"{subject} {question_txt} explanation", max_results=3) if add_yt_refs else []
                        sources = pick_sources(web_urls if add_web_refs else [], yt_urls, limit=4)

                        # compose compact explanation with sources
                        if add_web_refs or add_yt_refs:
                            refined = compose_explanation_with_sources(
                                question=question_txt,
                                correct_text=correct_text or f"Option {correct_key}",
                                initial_exp=initial_exp,
                                subject=subject, difficulty=difficulty, exam_profile=exam_profile,
                                language_code=language_code, sources=sources
                            )
                        else:
                            refined = initial_exp or ""

                        # analytical cleanup (short, exam-fit)
                        if do_analytical:
                            refined = analytical_sense_cleanup(refined or initial_exp, language_code)

                        # append "Sources:" line if we have any and it's not already present
                        if (add_web_refs or add_yt_refs) and sources:
                            src_line = "Sources: " + "; ".join([host_path(u) for u in sources])
                            if "Sources:" not in refined:
                                refined = (refined + "\n\n" + src_line).strip()

                        placeholders[f"s{idx}attachment1"] = refined

            # read template
            template_html = up_tpl.getvalue().decode("utf-8")

            # merge
            final_html = fill_template(template_html, placeholders)

            # filename: storytitle + timestamp
            base = slugify(placeholders.get("storytitle", "webstory"))
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            ts_name = f"{base}_{ts}.html"

            # save locally (optional)
            Path(ts_name).write_text(final_html, encoding="utf-8")

            # upload to S3 (NO ACL) under HTML_S3_PREFIX
            key_prefix = HTML_S3_PREFIX.strip("/")
            s3_key = f"{key_prefix}/{ts_name}" if key_prefix else ts_name
            with st.spinner(f"☁️ Uploading to s3://{AWS_BUCKET}/{s3_key} …"):
                res = s3_put_text_file(
                    bucket=AWS_BUCKET,
                    key=s3_key,
                    body=final_html.encode("utf-8"),
                    content_type="text/html; charset=utf-8"
                )

            if res.get("ok"):
                cdn_url = f"{CDN_HTML_BASE.rstrip('/')}/{s3_key}"
                st.success(f"✅ Final HTML saved as **{ts_name}** and uploaded to S3.")
                st.markdown(f"- **CDN URL:** {cdn_url}")
            else:
                st.error(f"S3 upload failed: {res.get('error','unknown error')}")

            # 🔍 Source preview (always safe)
            with st.expander("🔍 HTML Preview (source)"):
                st.code(final_html[:120000], language="html")

            # 🖼️ Live HTML viewer (best-effort)
            st.markdown("### 🖼️ Live Preview (best effort)")
            st.caption("AMP pages may not fully render in this viewer due to sandbox/CSP. Download to test in a browser.")
            render_height = st.slider("Preview height (px)", min_value=400, max_value=1600, value=900, step=50)
            render_html_preview(final_html, height=render_height)

            # ⬇️ Download
            st.download_button(
                "⬇️ Download final HTML",
                data=final_html.encode("utf-8"),
                file_name=ts_name,
                mime="text/html"
            )

            st.info("If the preview looks blank, that’s likely AMP sandboxing. Download and open locally or deploy to view.")
        except Exception as e:
            st.error(f"Build failed: {e}")

    elif not (questions_data and up_tpl):
        st.info("Upload an input (image or JSON) **and** a template to enable the Build button.")
