import os
import json
import numpy as np
import warnings
from dotenv import load_dotenv

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import TextLoader, PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import MergerRetriever, EnsembleRetriever
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_groq import ChatGroq

warnings.filterwarnings("ignore")

# ==============================
# Load documents
# ==============================
file_path = "/Users/abhishek/Desktop/Hackathon/data.pdf"

if file_path.lower().endswith(".pdf"):
    loader = PyMuPDFLoader(file_path)
elif file_path.lower().endswith(".txt"):
    loader = TextLoader(file_path, encoding="utf-8")
else:
    raise ValueError("Unsupported file format.")

documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=200)
docs = text_splitter.split_documents(documents)

# ==============================
# API key
# ==============================
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
if not groq_api_key:
    raise ValueError("❌ GROQ_API_KEY is missing.")

# ==============================
# LLM
# ==============================
llm1 = ChatGroq(
    api_key=groq_api_key,
    model="llama3-8b-8192",
    temperature=0.7
)

# ==============================
# Embeddings (upgrade to mpnet)
# ==============================
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")

vectorstore = FAISS.from_documents(docs, embedding_model)
vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 12})

bm25_retriever = BM25Retriever.from_documents(docs)
bm25_retriever.k = 12

ensemble_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, vector_retriever],
    weights=[0.5, 0.5]
)

merger_retriever = MergerRetriever(
    retrievers=[bm25_retriever, vector_retriever],
    sort_by_score=True
)

# ==============================
# Reranker (upgrade to deeper model)
# ==============================
reranker = HuggingFaceCrossEncoder(model_name="cross-encoder/ms-marco-MiniLM-L-12-v2")

def rerank_results(query, retrieved_docs):
    pairs = [(query, doc.page_content) for doc in retrieved_docs]
    scores = np.array(reranker.score(pairs)).flatten()
    return [doc for _, doc in sorted(zip(scores, retrieved_docs), key=lambda x: x[0], reverse=True)]

# ==============================
# RAG QA Function
# ==============================
def rag_answer(query):
    retrieved_docs = merger_retriever.get_relevant_documents(query)
    if not retrieved_docs:
        return "I don't know."

    reranked_docs = rerank_results(query, retrieved_docs)
    context = "\n\n".join([doc.page_content for doc in reranked_docs[:5]])

    prompt = f"""
You are a helpful assistant that answers questions strictly based on the provided context.
Follow these rules:
1. Only use information from the context below to answer.
2. If the answer is not in the context, reply exactly: "I don't know."
3. Do not make up any facts or add extra information.

Context:
{context}

Question:
{query}

Answer:
""".strip()

    response = llm1.invoke(prompt)
    return response.content if hasattr(response, "content") else str(response)

# ==============================
# Run
# ==============================
if __name__ == "__main__":
    questions = [
        "What is the grace period for premium payment under the National Parivar Mediclaim Plus Policy?",
        "What is the waiting period for pre-existing diseases (PED) to be covered?",
        "Does this policy cover maternity expenses, and what are the conditions?",
        "What is the waiting period for cataract surgery?",
        "Are the medical expenses for an organ donor covered under this policy?",
        "What is the No Claim Discount (NCD) offered in this policy?",
        "Is there a benefit for preventive health check-ups?",
        "How does the policy define a 'Hospital'?",
        "What is the extent of coverage for AYUSH treatments?",
        "Are there any sub-limits on room rent and ICU charges for Plan A?"
    ]
    
    results = []
    for q in questions:
        answer = rag_answer(q)
        results.append({"question": q, "answer": answer})

    with open("qa_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=4)

    print("✅ Q&A results saved to qa_results.json")
