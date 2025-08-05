import streamlit as st
import os
from PyPDF2 import PdfReader

from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_community.vectorstores import FAISS

from langchain.text_splitter import RecursiveCharacterTextSplitter

from langchain.chains import RetrievalQA
from langchain_community.llms import Ollama
from langchain.chains.question_answering import load_qa_chain
import pandas as pd
import sqlite3


def extract_text_from_pdf(pdf_path):
    """Extract text from a PDF file."""
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text


def create_faiss_vector_store(text, path="faiss_index"):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_text(text)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = FAISS.from_texts(chunks, embedding=embeddings)
    vector_store.save_local(path)

def load_faiss_vector_store(path="faiss_index"):
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)
    return vector_store

def build_qa_chain(vector_store_path = "faiss_index"):
    vector_store = load_faiss_vector_store(vector_store_path)
    retriever = vector_store.as_retriever()
    
    llm = Ollama(model="llama3.2")
    qa_chain = load_qa_chain(llm, chain_type="stuff")
    qa_chain = RetrievalQA(retriever=retriever, combine_documents_chain=qa_chain)
    return qa_chain 

st.title("RAG Chatbot with FAISS and LLAMA")
st.write("Upload a PDF file to create a vector store and ask questions.")

uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")







uploaded_csv = st.file_uploader("Or upload a CSV file", type="csv")

def extract_text_from_csv(pdf_path):
    def row_to_text(row):
        return (
            f"At {row['Time']}, the engine RPM was {row['Engine RPM [RPM]']} RPM, "
            f"vehicle speed was {row['Vehicle Speed Sensor ']} km/h, and throttle position was {row['Absolute Throttle Position [%]']}%."
        )
    df = pd.read_csv(pdf_path)
    text_list = df.apply(row_to_text, axis=1).tolist()
    text = ""
    for t in text_list:
        text += t + " "
    return text

if uploaded_csv is not None:
    csv_path = f"uploaded/{uploaded_csv.name}"
    os.makedirs("uploaded", exist_ok=True)
    with open(csv_path, "wb") as f:
        f.write(uploaded_csv.getbuffer())
    
    text = extract_text_from_csv(csv_path)
    
    st.info("Creating FAISS vector store...")
    create_faiss_vector_store(text)
    
    st.info("Initializing QA chain...")
    qa_chain = build_qa_chain()
    st.success("Vector store created and QA chain initialized. You can now ask questions.")
    
    
    
    
    
    

if uploaded_file is not None:
    pdf_path = f"uploaded/{uploaded_file.name}"
    os.makedirs("uploaded", exist_ok = True)
    
    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
        
    text = extract_text_from_pdf(pdf_path)
    
    st.info("Creating FAISS vector store...")
    create_faiss_vector_store(text)
   
    st.info("Initializing QA chain...")
    qa_chain = build_qa_chain()
    st.success("Vector store created and QA chain initialized. You can now ask questions.")
    
if 'qa_chain' in locals():
    question = st.text_input("Ask a question about the PDF:")
    
    if question:
        st.info("querrying the vector store...")
        sql_query = qa_chain.run(f"I want to answer the following question: {question} To answer this question, I will use the following context: "
                              f"write me a SQLite3 query from a table called seat_data that contains the following columns: 'Time', 'Engine_RPM', 'Vehicle_Speed_Sensor_[km/h]', 'Absolute_Throttle_Position_[%]'."
                              f"Please use the column names as I have written and write only the SQL query, do not write any other text.")
        st.write(qa_chain)
        st.write("SQL Query:")
        st.write(sql_query)
        sqlite3_conn = sqlite3.connect("seat_data.db")
        df = pd.read_sql_query(sql_query, sqlite3_conn)
        st.write("SQL Query Result:")
        st.dataframe(df)
        sqlite3_conn.close()
        st.info("Generating answer...")
        answer = qa_chain.run(
                              f"Please answer the following question: {question}"
                              f"Using the following context: {df} and the vector store created from the PDF file."
                        )

        st.success(f"Answer: {answer}")