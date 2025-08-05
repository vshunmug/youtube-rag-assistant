
import streamlit as st
from rag_qa import get_rag_chain

st.title("🎙️ YouTube Transcript Assistant")

qa_chain = get_rag_chain()

query = st.text_input("Ask a question:")
if query:
    response = qa_chain.run(query)
    st.success(response)
