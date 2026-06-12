import os
import requests
import streamlit as st

st.set_page_config(page_title="RAG UI", layout="wide")

default_api_base = os.getenv("API_BASE_URL", "http://backend:8000/api")
if "api_base" not in st.session_state:
    st.session_state.api_base = default_api_base

st.title("Production RAG UI")
st.session_state.api_base = st.text_input("API Base URL", value=st.session_state.api_base)
api_base = st.session_state.api_base

# ── Upload ────────────────────────────────────────────────────────────
st.divider()
st.header("Upload Document")
uploaded = st.file_uploader("Upload a document", type=["pdf", "docx", "txt", "png", "jpg", "jpeg"])
if uploaded and st.button("Ingest Document"):
    files = {"file": (uploaded.name, uploaded.getvalue(), uploaded.type or "application/octet-stream")}
    resp = requests.post(f"{api_base}/documents/upload", files=files, timeout=120)
    if resp.ok:
        st.success(resp.json()["message"])
        st.rerun()
    else:
        st.error(resp.text)

# ── Manage ingested documents ─────────────────────────────────────────
st.divider()
st.header("Manage Ingested Documents")

try:
    resp = requests.get(f"{api_base}/documents", timeout=30)
    if resp.ok:
        data = resp.json()
        sources = data.get("sources", [])
        count = data.get("count", 0)

        if not sources:
            st.info("No documents ingested yet.")
        else:
            st.write(f"**{count} document(s) in vector store:**")
            for source in sources:
                col1, col2 = st.columns([4, 1])
                col1.write(f"📄 {source}")
                if col2.button("Delete", key=f"del_{source}"):
                    dr = requests.delete(f"{api_base}/documents/{source}", timeout=30)
                    if dr.ok:
                        st.success(f"Deleted '{source}'")
                        st.rerun()
                    else:
                        st.error(f"Error {dr.status_code}: {dr.text}")

            st.divider()
            if st.button("🗑️ Delete ALL documents", type="primary"):
                dr = requests.delete(f"{api_base}/documents/all", timeout=30)
                if dr.ok:
                    st.success("All documents deleted.")
                    st.rerun()
                else:
                    st.error(f"Error {dr.status_code}: {dr.text}")
    else:
        st.error(f"Backend error {resp.status_code}: {resp.text}")

except requests.exceptions.ConnectionError:
    st.error("Cannot connect to backend. Is it running?")
except Exception as e:
    st.error(f"Unexpected error: {e}")