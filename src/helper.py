# src/helper.py

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_huggingface import HuggingFacePipeline
from transformers import pipeline
from langchain.chains import RetrievalQA
from langchain_community.document_loaders import PyPDFLoader

# ------------------------------
# 1️⃣ Load PDF documents
# ------------------------------
def load_docs():
    loader = PyPDFLoader(r"C:\End-to-end-Medical-chatbot-Generative-AI\Data\Medical_book.pdf")
    docs = loader.load()
    return docs

# ------------------------------
# 2️⃣ Initialize FAISS index
# ------------------------------
def init_local_index(docs):
    embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(docs, embedding)
    return vectorstore

# ------------------------------
# 3️⃣ Initialize LLM
# ------------------------------
def get_llm_model():
    hf_pipeline = pipeline(
        "text2text-generation",   # ✅ correct pipeline for T5
        model="google/flan-t5-small",
        max_new_tokens=200,
        device=-1  # CPU; change to 0 if you want GPU
    )
    return HuggingFacePipeline(pipeline=hf_pipeline)

# ------------------------------
# 4️⃣ Global Initialization
# ------------------------------
print("⏳ Loading documents...")
docs = load_docs()

print("⏳ Building FAISS index...")
vectorstore = init_local_index(docs)

print("⏳ Loading LLM...")
llm = get_llm_model()

print("✅ Initialization complete.")

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vectorstore.as_retriever(),
    chain_type="stuff"
)

# ------------------------------
# 5️⃣ Chatbot response
# ------------------------------
def get_response(user_msg: str) -> str:
    if not user_msg:
        return "I didn't receive any message."
    
    raw_response = qa_chain.run(user_msg)

    # Optional cleanup
    if "Answer:" in raw_response:
        return raw_response.split("Answer:")[-1].strip()
    return raw_response.strip()
