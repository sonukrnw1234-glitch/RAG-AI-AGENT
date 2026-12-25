
import os
import re
import json
import uuid
import html

import streamlit as st
from dotenv import load_dotenv
from bs4 import BeautifulSoup

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_chroma import Chroma

from langchain.agents import create_agent
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver


# ==========================================
# 1. CONFIGURATION
# ==========================================

load_dotenv()

st.set_page_config(
    page_title="PDF RAG Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 PDF RAG Assistant")
st.caption("Your personal AI assistant for PDF documents.")

if not os.getenv("GROQ_API_KEY"):
    st.error("Please configure GROQ_API_KEY in your .env file.")
    st.stop()


# ==========================================
# 2. DIRECTORIES
# ==========================================

PDF_DIR = "./doc_files"
DB_DIR = "./chroma_db"
REGISTRY_FILE = "./documents.json"

os.makedirs(PDF_DIR, exist_ok=True)
os.makedirs(DB_DIR, exist_ok=True)


# ==========================================
# 3. DOCUMENT REGISTRY
# ==========================================

def load_registry():

    if not os.path.exists(REGISTRY_FILE):
        return {}

    try:
        with open(REGISTRY_FILE, "r") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def save_registry(registry):

    with open(REGISTRY_FILE, "w") as f:
        json.dump(registry, f, indent=4)


# ==========================================
# 4. SESSION STATE
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "registry" not in st.session_state:
    st.session_state.registry = load_registry()

if "vector_store" not in st.session_state:

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    st.session_state.vector_store = Chroma(
        collection_name="pdf_documents",
        persist_directory=DB_DIR,
        embedding_function=embeddings
    )


# ==========================================
# 5. CLEAN PDF TEXT
# ==========================================

def clean_text(text):

    text = html.unescape(text)

    text = re.sub(
        r"<\s*br\s*/?\s*>",
        "\n",
        text,
        flags=re.IGNORECASE
    )

    soup = BeautifulSoup(text, "html.parser")
    text = soup.get_text(separator="\n")

    text = html.unescape(text)

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def clean_answer(text):

    text = html.unescape(text)

    text = re.sub(
        r"<\s*br\s*/?\s*>",
        "\n",
        text,
        flags=re.IGNORECASE
    )

    text = re.sub(
        r"</?\s*(p|div|span)\b[^>]*>",
        "\n",
        text,
        flags=re.IGNORECASE
    )

    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ==========================================
# 6. INITIALIZE VECTOR DATABASE
# ==========================================

vector_db = st.session_state.vector_store


# ==========================================
# 7. ADD PDF DOCUMENT
# ==========================================

def add_document(uploaded_file):

    doc_id = str(uuid.uuid4())

    filename = os.path.basename(uploaded_file.name)

    stored_name = doc_id + ".pdf"

    file_path = os.path.join(PDF_DIR, stored_name)

    # Save PDF
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getvalue())

    try:

        # Load PDF
        loader = PyPDFLoader(file_path)
        documents = loader.load()

        # Clean extracted text
        for doc in documents:

            doc.page_content = clean_text(doc.page_content)

            doc.metadata["doc_id"] = doc_id
            doc.metadata["original_filename"] = filename
            doc.metadata["source"] = filename

        # Remove empty pages
        documents = [
            doc for doc in documents
            if doc.page_content.strip()
        ]

        if not documents:
            raise ValueError(
                "No readable text found in this PDF. "
                "It may be a scanned document."
            )

        # Split documents
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        chunks = splitter.split_documents(documents)

        # Add vectors to existing database
        vector_db.add_documents(documents=chunks)

        # Update document registry
        registry = st.session_state.registry

        registry[doc_id] = {
            "filename": filename,
            "stored_name": stored_name,
            "chunks": len(chunks)
        }

        save_registry(registry)

        st.session_state.registry = registry

        return True, f"{filename} added successfully!"

    except Exception:

        # Remove partially saved PDF
        if os.path.exists(file_path):
            os.remove(file_path)

        raise


# ==========================================
# 8. DELETE PDF DOCUMENT
# ==========================================

def delete_document(doc_id):

    registry = st.session_state.registry

    if doc_id not in registry:
        return

    document = registry[doc_id]

    # Delete corresponding vectors only
    vector_db.delete(
        where={"doc_id": doc_id}
    )

    # Delete original PDF
    file_path = os.path.join(
        PDF_DIR,
        document["stored_name"]
    )

    if os.path.exists(file_path):
        os.remove(file_path)

    # Update registry
    del registry[doc_id]

    save_registry(registry)

    st.session_state.registry = registry


# ==========================================
# 9. INITIALIZE LLM
# ==========================================

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)


# ==========================================
# 10. RETRIEVAL TOOL
# ==========================================

@tool
def retrieve_context(query: str):
    """
    Search uploaded PDF documents and retrieve
    relevant information with source and page numbers.
    """

    results = vector_db.similarity_search(
        query=query,
        k=5
    )

    if not results:
        return "No relevant information found in uploaded PDFs."

    context = []

    for index, doc in enumerate(results, 1):

        filename = doc.metadata.get(
            "original_filename", "Unknown"
        )

        page = doc.metadata.get("page")

        if page is not None:
            page = int(page) + 1
        else:
            page = "Unknown"

        context.append(
            f"""
            Document {index}

            Filename: {filename}
            Page: {page}

            Content:
            {doc.page_content}
            """
        )

    return "\n\n".join(context)


# ==========================================
# 11. SYSTEM PROMPT
# ==========================================

system_prompt = """
You are a professional AI PDF assistant.

Your job is to answer questions using uploaded PDF documents.

IMPORTANT RULES:

1. Always use retrieve_context for questions that
   require information from uploaded PDFs.

2. Answer accurately using retrieved information.

3. Never invent facts, sources or page numbers.

4. If the answer is not available in the retrieved
   documents, clearly say that you could not find it.

5. Explain concepts in simple, understandable language.

6. Use headings when necessary.

7. Use bullet points for lists.

8. Use numbered lists for steps.

9. Use Markdown tables only when useful.

10. Never output HTML tags such as <br>, <div>,
    <p> or <table>.

11. Never output escaped HTML entities.

12. Avoid unnecessary introductions, conclusions
    and repeated information.

13. Mention the source filename and page number
    when available.

14. Always return clean, readable Markdown.
"""


# ==========================================
# 12. CREATE AGENT
# ==========================================

if "agent" not in st.session_state:

    memory = InMemorySaver()

    st.session_state.agent = create_agent(
        model=llm,
        tools=[retrieve_context],
        system_prompt=system_prompt,
        checkpointer=memory
    )


# ==========================================
# 13. SIDEBAR - DOCUMENT MANAGER
# ==========================================

with st.sidebar:

    st.header("📂 Document Manager")

    st.caption("Upload and manage PDFs anytime.")

    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        key="pdf_uploader"
    )

    if st.button(
        "➕ Add Documents",
        use_container_width=True,
        type="primary"
    ):

        if not uploaded_files:

            st.warning("Please select PDF files first.")

        else:

            success_count = 0

            with st.spinner("Processing PDFs..."):

                for file in uploaded_files:

                    try:

                        success, message = add_document(file)

                        if success:
                            success_count += 1

                    except Exception as e:

                        st.error(
                            f"{file.name}: {str(e)}"
                        )

            if success_count > 0:

                st.success(
                    f"{success_count} PDF(s) added successfully!"
                )

                st.rerun()

    st.divider()

    st.subheader("Your Documents")

    registry = st.session_state.registry

    if not registry:

        st.info("No PDFs uploaded yet.")

    else:

        st.caption(
            f"Total documents: {len(registry)}"
        )

        for doc_id, document in list(registry.items()):

            with st.container(border=True):

                st.write("📄", document["filename"])

                st.caption(
                    f'{document["chunks"]} chunks indexed'
                )

                if st.button(
                    "🗑️ Delete",
                    key=f"delete_{doc_id}",
                    use_container_width=True
                ):

                    try:

                        delete_document(doc_id)

                        st.success("Document deleted!")

                        st.rerun()

                    except Exception as e:

                        st.error(
                            f"Could not delete document: {str(e)}"
                        )


# ==========================================
# 14. MAIN CHAT INTERFACE
# ==========================================

st.subheader("💬 Chat with your documents")

if st.session_state.registry:

    st.success(
        f'{len(st.session_state.registry)} PDF(s) available in your knowledge base.'
    )

else:

    st.info(
        "No documents uploaded. You can still use the chat, "
        "but PDF-based answers require uploading a document."
    )


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# Chat input is ALWAYS available
query = st.chat_input(
    "Ask anything..."
)


# ==========================================
# 15. GENERATE ANSWER
# ==========================================

if query:

    st.session_state.messages.append({
        "role": "user",
        "content": query
    })

    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):

        # Check whether PDFs are available
        if not st.session_state.registry:

            answer = (
                "I don't have any PDF documents in my knowledge base. "
                "Please upload a PDF using the Document Manager "
                "in the sidebar, and then ask your question again."
            )

            st.markdown(answer)

        else:

            with st.spinner(
                "Searching documents and generating answer..."
            ):

                try:

                    response = st.session_state.agent.invoke(
                        {
                            "messages": [
                                {
                                    "role": "user",
                                    "content": query
                                }
                            ]
                        },
                        {
                            "configurable": {
                                "thread_id": "pdf_chat"
                            }
                        }
                    )

                    answer = response["messages"][-1].content

                    answer = clean_answer(answer)

                    st.markdown(answer)

                except Exception as e:

                    answer = (
                        f"Sorry, something went wrong: {str(e)}"
                    )

                    st.error(answer)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })
