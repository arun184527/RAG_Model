from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os

# 1️⃣ Load your Groq API key from the .env file
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    raise ValueError("❌ GROQ_API_KEY not found! Please set it in your .env file.")

# 2️⃣ Sample document
text = """
Retrieval-Augmented Generation (RAG) combines the power of information retrieval
and language generation. It first retrieves relevant chunks of information from
a knowledge base and then uses a language model to generate responses based on them.
"""

# 3️⃣ Split text into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
docs = splitter.create_documents([text])

# 4️⃣ Create embeddings and FAISS vector store
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(docs, embeddings)
retriever = vectorstore.as_retriever()

# 5️⃣ Create LLM and prompt
llm = ChatGroq(model="llama-3.1-8b-instant")
prompt = ChatPromptTemplate.from_template(
    "Answer the question based on the following context:\n{context}\n\nQuestion: {question}"
)

# 6️⃣ RAG pipeline for LangChain 1.x
def rag_query(question):
    context_docs = retriever.invoke(question)  # ✅ Updated for LangChain v1.x
    context = "\n\n".join([doc.page_content for doc in context_docs])
    formatted_prompt = prompt.format(context=context, question=question)
    response = llm.invoke(formatted_prompt)
    return response.content

# 7️⃣ Test query
if __name__ == "__main__":
    query = "What is Retrieval-Augmented Generation?"
    answer = rag_query(query)
    print("🔍 Query:", query)
    print("💬 Answer:", answer)