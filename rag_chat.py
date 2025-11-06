from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from dotenv import load_dotenv
import gradio as gr
import os

# 1️⃣ Load environment variables
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    raise ValueError("❌ GROQ_API_KEY not found. Please create a .env file with your key.")

# 2️⃣ Load Documents
data_folder = "data"
docs = []

if not os.path.exists(data_folder):
    print("⚠️ 'data' folder not found. Please create it and add documents.")
    exit()

for file in os.listdir(data_folder):
    path = os.path.join(data_folder, file)
    text = None

    # ✅ Handle .txt files safely
    if file.endswith(".txt"):
        for encoding in ["utf-8", "utf-8-sig", "utf-16", "latin-1"]:
            try:
                with open(path, "r", encoding=encoding) as f:
                    text = f.read().strip()
                if text:
                    print(f"📄 Loaded {file} using {encoding} encoding ({len(text)} chars)")
                    break
            except Exception:
                continue

        if not text:
            print(f"⚠️ Skipping {file}: could not read properly.")
            continue

        print(f"📝 Preview of {file}:\n{text[:200]}\n{'-'*60}")
        docs.append(Document(page_content=text, metadata={"source": file}))

    # ✅ Handle PDFs
    elif file.endswith(".pdf"):
        try:
            loader = PyPDFLoader(path)
            pdf_docs = loader.load()
            docs.extend(pdf_docs)
            print(f"📘 Loaded PDF file: {file} ({len(pdf_docs)} pages)")
        except Exception as e:
            print(f"⚠️ Error loading PDF {file}: {e}")

if not docs:
    print("⚠️ No valid documents found. Please add .txt or .pdf files in the 'data' folder.")
    exit()
else:
    print(f"✅ Successfully loaded {len(docs)} document(s).")

# 3️⃣ Split into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
split_docs = splitter.split_documents(docs)

if not split_docs:
    print("⚠️ No valid text chunks created. Please check file content.")
    exit()

print(f"✅ Split into {len(split_docs)} chunks.")

# 4️⃣ Create Embeddings & FAISS Index
print("🔍 Creating embeddings and building FAISS index...")
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(split_docs, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

# 5️⃣ Initialize LLM
llm = ChatGroq(model="llama-3.1-8b-instant")

# 6️⃣ Prompt Template
prompt = ChatPromptTemplate.from_template("""
Use the context below to answer the question.
If the answer isn't in the context, say "I don’t know based on the given data."

Context:
{context}

Question: {question}
""")

# 7️⃣ RAG Query Function
def rag_query(question):
    try:
        docs_found = retriever.invoke(question)

        if docs_found:
            print("\n🔎 Retrieved Context Snippet:")
            print(docs_found[0].page_content[:300])
            print("-" * 60)
        else:
            print("⚠️ No context found for query.")

        trigger_words = ["contain", "content", "written", "inside", "what is in", "in the file"]
        if any(word in question.lower() for word in trigger_words):
            if len(docs) == 1:
                doc = docs[0]
                return f"📄 The file **{doc.metadata['source']}** contains:\n\n{doc.page_content}"
            else:
                combined = "\n\n".join(
                    [f"{d.metadata['source']}:\n{d.page_content}" for d in docs]
                )
                return f"📄 Here is the content of the available documents:\n\n{combined}"

        context = "\n\n".join([doc.page_content for doc in docs_found])
        if not context.strip():
            return "I don’t know based on the given data."

        formatted_prompt = prompt.format(context=context, question=question)
        response = llm.invoke(formatted_prompt)
        return response.content.strip()

    except Exception as e:
        return f"❌ Error while answering: {e}"

# 8️⃣ Gradio Chat Interface
def chat_interface(message, history):
    history = history or []
    answer = rag_query(message)
    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": answer})
    return history

# ✅ Launch Chatbot
gr.ChatInterface(
    fn=chat_interface,
    type="messages",
    title="📚 RAG Chatbot (Local Docs)",
    description="Ask questions based on your local text or PDF files.",
    examples=[
        "What does info.txt contain?",
        "Summarize the content of the document.",
        "What is written in the file?",
        "Explain the document briefly.",
    ]
).launch()