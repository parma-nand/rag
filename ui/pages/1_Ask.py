import os
import requests
import streamlit as st

st.set_page_config(page_title="Ask | RAG UI", layout="wide")

api_base = st.session_state.get("api_base", os.getenv("API_BASE_URL", "http://backend:8000/api"))

st.title("Ask a Question")

question = st.text_area("Ask a question")
top_k = st.slider("Number of chunks to retrieve", min_value=1, max_value=10, value=3)

if st.button("Ask"):
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Thinking..."):
            resp = requests.post(
                f"{api_base}/ask",
                json={"query": question, "top_k": top_k},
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
st.header("Semantic Search")

search_query = st.text_input("Search query")
search_top_k = st.slider("Top K results", min_value=1, max_value=10, value=3, key="search_k")

if st.button("Search"):
    if not search_query.strip():
        st.warning("Please enter a search query.")
    else:
        with st.spinner("Searching..."):
            resp = requests.post(
                f"{api_base}/search",
                json={"query": search_query, "top_k": search_top_k},
                timeout=120,
            )
        if resp.ok:
            results = resp.json().get("results", [])
            if results:
                for idx, result in enumerate(results, start=1):
                    with st.expander(f"Result {idx}"):
                        st.write(result)
            else:
                st.info("No results found.")
        else:
            st.error(f"Error {resp.status_code}: {resp.text}")