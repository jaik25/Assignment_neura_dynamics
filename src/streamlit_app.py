from src.vectorstore import get_vector_store
import streamlit as st
import tempfile
import os
from src.langgraph_pipeline import LangGraphPipeline
from src.nodes.pdf_node import ingest_pdf


st.set_page_config(page_title="LangGraph Demo", layout="wide", page_icon="🤖")

CSS = """
<style>
/* App background and header */
.stApp {
  background: linear-gradient(90deg, #0f172a 0%, #07114a 100%);
  color: #e6eef8;
}
.custom-header {
  padding: 18px 24px;
  border-radius: 8px;
  background: linear-gradient(90deg, rgba(99,102,241,0.12), rgba(16,185,129,0.08));
  box-shadow: 0 6px 18px rgba(2,6,23,0.6);
}
.accent {
  color: #7dd3fc;
}
.card {
  background: rgba(255,255,255,0.04);
  padding: 12px;
  border-radius: 10px;
}
.purple-btn button {
  background: linear-gradient(90deg,#7c3aed,#06b6d4)!important;
  color: white !important;
}
.chip {
  display:inline-block; padding:6px 10px; margin:4px; border-radius:20px; background:#0ea5a4; color:white; cursor:pointer;
}
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)

st.markdown("""
<div class='custom-header'>
  <h1 style='margin:0'>LangGraph + LangChain Demo <span class='accent'>— Interactive Playground</span></h1>
  <p style='margin:0.2rem 0 0 0; color:#cbd5e1'>Upload a PDF, ask questions, or get live weather summaries.</p>
</div>
""", unsafe_allow_html=True)

# choose vector store: Qdrant if available, otherwise a local in-memory store
vector_store = get_vector_store()
pipeline = LangGraphPipeline(qdrant=vector_store)

# Keep a compact sidebar for settings and diagnostics
with st.sidebar:
    st.markdown("## Settings & Runtime Keys")
    if "OPENWEATHER_API_KEY" not in st.session_state:
        st.session_state["OPENWEATHER_API_KEY"] = ""
    api_input = st.text_input(
        "OpenWeather API key (session)",
        value=st.session_state.get("OPENWEATHER_API_KEY", ""),
        type="password",
        help="Optional: paste your OpenWeather API key here for this session only",
    )
    st.session_state["OPENWEATHER_API_KEY"] = api_input
    if st.session_state.get("OPENWEATHER_API_KEY"):
        st.success("Runtime OpenWeather API key set for this session")
        if st.button("Clear runtime OpenWeather API key"):
            st.session_state["OPENWEATHER_API_KEY"] = ""
            st.experimental_rerun()
    else:
        st.info("No runtime OpenWeather API key set — will use `.env` or demo fallback")

    with st.expander("How to get an OpenWeather API key"):
        st.write(
            "Create a free account at https://openweathermap.org/ and obtain an API key from your account dashboard. Paste it into the field above; it will be stored only for this Streamlit session."
        )

    st.markdown("---")
    st.markdown("**Vector store**")
    store_type = "Qdrant" if vector_store.__class__.__name__.lower().find("local") == -1 else "Local (in-memory)"
    st.write(store_type)


# Main area: Tabs for PDF ingestion vs Weather suggestions
tab1, tab2 = st.tabs(["📄 PDF Ingestion", "☀️ Weather & Suggestions"])

with tab1:
    st.markdown("### PDF Ingestion & Indexing")
    st.markdown("<div class='card'>Upload PDFs here to index their content for RAG-style question answering.</div>", unsafe_allow_html=True)
    uploaded = st.file_uploader("Upload PDF to index", type=["pdf"])
    if uploaded is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded.read())
            tmp_path = tmp.name
        n = ingest_pdf(tmp_path, vector_store)
        try:
            os.unlink(tmp_path)
        except Exception:
            pass
        st.success(f"Ingested {n} chunks into vector store")

    st.markdown("---")
    st.markdown("**Helpful tips**: Use short, focused questions about the uploaded document for best results.")

with tab2:
    st.markdown("### Weather Suggestions")
    st.markdown("<div class='card'>Quickly fetch weather for popular cities or type your own query below.</div>", unsafe_allow_html=True)
    cols = st.columns([1,1,1])
    sample_cities = ["New York", "London", "Mumbai"]
    for c, city in zip(cols, sample_cities):
        if c.button(city, key=f"city_{city}"):
            st.session_state['user_q'] = f"What's the weather like in {city}?"
            st.experimental_rerun()

    st.markdown("---")
    st.markdown("**Or ask a custom question:**")

if "user_q" not in st.session_state:
    st.session_state["user_q"] = ""

user_q = st.text_input("Enter your question (ask about weather or the uploaded PDF)", value=st.session_state.get("user_q", ""))

if st.button("Send", key="send_button") and user_q:
    with st.spinner("Processing..."):
        out = pipeline.run(user_q, weather_api_key=st.session_state.get("OPENWEATHER_API_KEY") or None)
        st.markdown("**Mode:** " + out.get("mode", "unknown"))
        if out.get("mode") == "weather":
            raw = out.get("raw") or {}
            if isinstance(raw, dict) and raw.get("error"):
                st.error(f"Weather API error: {raw.get('error')} (status: {raw.get('status_code')})")
                if raw.get("raw") is not None:
                    st.write("**API response:**")
                    try:
                        st.json(raw.get("raw"))
                    except Exception:
                        st.write(raw.get("raw"))
            else:
                st.json(raw)
                st.markdown("**Summary:**")
                st.write(out.get("summary"))
        else:
            st.markdown("**Answer:**")
            st.write(out.get("answer"))
