import os
import requests
import streamlit as st

st.set_page_config(page_title="Evaluate | RAG UI", layout="wide")

api_base = st.session_state.get("api_base", os.getenv("API_BASE_URL", "http://backend:8000/api"))

st.title("Evaluate RAG Pipeline")

st.divider()

# --- Ask with context section (matches screenshot) ---
st.header("Ask a question")
question = st.text_area("Ask a question")

if st.button("Ask"):
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Thinking..."):
            resp = requests.post(
                f"{api_base}/ask",
                json={"query": question, "top_k": 3},
                timeout=120,
            )
        if resp.ok:
            data = resp.json()
            st.subheader("Answer")
            st.write(data["answer"])
            st.subheader("Retrieved Contexts")
            for idx, context in enumerate(data["contexts"], start=1):
                with st.expander(f"Chunk {idx}"):
                    st.write(context)
        else:
            st.error(f"Error {resp.status_code}: {resp.text}")

st.divider()

# --- RAG Evaluation metrics section ---
st.header("RAG Metrics Evaluation")
st.write("Runs the full evaluation suite against your ingested documents.")

if st.button("Run Evaluation"):
    with st.spinner("Evaluating... this may take a moment."):
        resp = requests.post(f"{api_base}/evaluate", timeout=300)

    if resp.ok:
        metrics = resp.json().get("metrics", {})
        if metrics:
            st.success("Evaluation complete!")
            cols = st.columns(len(metrics))
            for col, (metric_name, metric_value) in zip(cols, metrics.items()):
                col.metric(
                    label=metric_name.replace("_", " ").title(),
                    value=round(metric_value, 4) if isinstance(metric_value, float) else metric_value,
                )
            st.divider()
            st.subheader("Raw Metrics")
            st.json(metrics)
        else:
            st.info("Evaluation returned no metrics.")
    else:
        st.error(f"Error {resp.status_code}: {resp.text}")