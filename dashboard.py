"""Alias for the old entry point. The dashboard now lives in provrag_dashboard.py and is launched by app.py.
Running `streamlit run dashboard.py` still works and is identical to `streamlit run app.py`."""
from provrag_dashboard import main

main()
