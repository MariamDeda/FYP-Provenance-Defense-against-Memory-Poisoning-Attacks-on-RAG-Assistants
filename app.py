"""
app.py - entry point for the MedicalRAG + ProvRAG security dashboard.

Run:
    streamlit run app.py                      # http://localhost:8501
    streamlit run app.py --server.port 8502   # a second, identical instance

The whole dashboard (Ask / Security monitor / Attack lab / Setup) lives in provrag_dashboard.py; this file
just launches it, so `streamlit run app.py` is all you need. The original simple Q&A app is kept as
app_original_qa.py for reference.
"""
from provrag_dashboard import main

main()
