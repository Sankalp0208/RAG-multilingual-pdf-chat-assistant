import streamlit as st
import tempfile
from rag_pipeline import *

st.set_page_config(page_title="Multilingual RAG Assistant", layout="wide")

st.title("📄 Multilingual RAG Assistant")
st.markdown("Supports English | हिंदी | मराठी")

# Upload PDF
uploaded_file = st.file_uploader("Upload your PDF", type=["pdf"])

if uploaded_file:

    # Save file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.read())
        temp_path = tmp_file.name

    st.success("✅ File uploaded successfully!")

    # Process PDF
    with st.spinner("🔄 Processing document... Please wait"):
        docs = load_pdf(temp_path)
        chunks = split_documents(docs)
        vectordb = create_vector_store(chunks)
        chain = create_rag_chain(vectordb)
        llm = get_llm()

    st.success("✅ Document processed successfully!")

    # 🔷 Summary Section
    if st.button("📌 Generate Summary"):
        with st.spinner("Generating summary..."):
            summary = generate_summary(llm, docs)
        st.subheader("📄 Summary (EN | हिंदी | मराठी)")
        st.write(summary)

    st.divider()

    # 🔷 Q&A Section
    st.subheader("💬 Ask Questions from Document")

    user_query = st.text_input("Enter your question")

    if user_query:
        with st.spinner("Thinking..."):
            answer = ask_question(chain, user_query)

        st.subheader("📢 Answer")
        st.write(answer)