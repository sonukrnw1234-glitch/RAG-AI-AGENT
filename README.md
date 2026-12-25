# 📚 PDF RAG Assistant

An AI-powered PDF Question Answering Assistant built using Python, Streamlit, LangChain, LangGraph, Groq, Hugging Face Embeddings, and ChromaDB.

The application uses Retrieval-Augmented Generation (RAG) to retrieve relevant information from uploaded PDF documents and generate context-aware answers using an intelligent AI agent.

## 🚀 Features

- Multiple PDF document uploads.
- RAG-based question answering.
- Semantic search using Hugging Face embeddings.
- ChromaDB vector database integration.
- Intelligent AI agent using LangChain and LangGraph.
- Groq LLM integration.
- Document addition and deletion.
- Source filename and page number tracking.
- Conversation memory using LangGraph checkpointing.
- Persistent document and vector storage.
- Clean Markdown responses.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Frontend and user interface |
| LangChain | LLM integration and tools |
| LangGraph | Agent workflow and memory |
| Groq | LLM inference |
| Hugging Face | Embedding integration |
| Sentence Transformers | Text embeddings |
| ChromaDB | Vector database |
| PyPDF | PDF text extraction |
| BeautifulSoup | HTML and text cleaning |

## 🏗️ Project Architecture

All RAG application-related files, databases, uploaded documents, and storage are maintained inside the `RAG/` directory.

```text
PDF-RAG-Assistant/
│
├── RAG/
│   │
│   ├── App/
│      └── ragAiAgent.py
│___  
│   ├── doc_files/
│   │   └── Uploaded PDF documents
│   │
│   ├── chroma_db/
│   │   └── ChromaDB vector storage
│   │
│   ├── documents.json
│   │   └── Document registry
│   │
│   └── Other database and storage files
│
├── requirements.txt
├── README.md
├── .gitignore
└── .env
```

### RAG Workflow

1. **Document Upload:** Users upload PDF documents through Streamlit.
2. **Text Extraction:** PyPDFLoader extracts text from PDF files.
3. **Text Cleaning:** BeautifulSoup and regular expressions clean extracted content.
4. **Text Chunking:** RecursiveCharacterTextSplitter divides documents into smaller chunks.
5. **Embedding Generation:** Hugging Face generates vector embeddings.
6. **Vector Storage:** ChromaDB stores document embeddings.
7. **User Query:** The user submits a question through the chat interface.
8. **Context Retrieval:** The AI agent calls the retrieval tool to find relevant document chunks.
9. **LLM Processing:** Groq generates an answer using the retrieved context.
10. **Response Generation:** The assistant returns a clean Markdown response with available source information.

## ⚙️ Installation and Setup

### 1. Clone Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd PDF-RAG-Assistant
```

### 2. Create Virtual Environment

```bash
python3 -m venv venv
```

### 3. Activate Environment

**macOS / Linux**

```bash
source venv/bin/activate
```

**Windows**

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure Environment Variables

Create a `.env` file in the project root directory.

```env
GROQ_API_KEY=your_groq_api_key
```

Get your API key from:

https://console.groq.com/keys

### 6. Run Application

From the project root directory:

```bash
streamlit run RAG/App/ragAiAgent.py
```

## 🤖 Models Used

**LLM**
- Provider: Groq
- Model: `openai/gpt-oss-20b`

**Embedding Model**
- Provider: Hugging Face
- Model: `sentence-transformers/all-MiniLM-L6-v2`

## 🔐 Security

- API keys are managed using environment variables.
- `.env` is excluded from Git tracking.
- Uploaded PDFs and vector database files are maintained locally.
- Sensitive database files are excluded from version control.

## 🔮 Future Improvements

- Streaming AI responses.
- Support for DOCX, TXT, and additional document formats.
- Multiple chat sessions.
- Advanced document filtering.
- User authentication and authorization.
- Hybrid search and reranking.
- Cloud deployment.
- Multi-user document management.

## 👨‍💻 Author

**Sonu Kumar**

B.Tech Computer Science and Engineering  
National Institute of Technology, Silchar

## 📄 License

This project is intended for educational and learning purposes.