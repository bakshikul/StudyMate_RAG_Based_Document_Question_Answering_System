# 📚 StudyMate_RAG_Based_Document_Question_Answering_System

**StudyMate** is a Retrieval-Augmented Generation (RAG) based document question-answering application that allows users to upload PDF documents and interact with their content using natural language.

The application retrieves relevant information from uploaded documents and uses a Large Language Model (LLM) to generate accurate, context-aware responses. Instead of relying on general knowledge, the system is designed to answer questions using the information available in the uploaded document.

---

## 🚀 Features

- **PDF Document Upload:** Upload PDF files and interact with their content.
- **Document Processing:** Extracts text from PDFs using PyPDFLoader.
- **Text Chunking:** Splits documents into smaller chunks using RecursiveCharacterTextSplitter.
- **Text Embeddings:** Converts text chunks into numerical vector representations using Hugging Face embeddings.
- **Vector Database:** Stores and retrieves document embeddings using ChromaDB.
- **Semantic Search:** Retrieves relevant document passages using Maximum Marginal Relevance (MMR).
- **AI-Powered Responses:** Uses TinyLlama to generate context-aware answers.
- **Interactive Chat Interface:** Ask questions and receive responses through a Streamlit interface.
- **Context-Based Answering:** Instructs the model to answer only from the retrieved document context.
- **Conversation Management:** Maintains chat history and provides an option to clear the conversation.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Web application interface |
| LangChain | RAG application framework |
| ChromaDB | Vector database |
| Hugging Face | Embeddings and model integration |
| TinyLlama | Language model for answer generation |
| PyPDFLoader | PDF document loading |
| Sentence Transformers | Text embedding models |
| RecursiveCharacterTextSplitter | Document chunking |

---

## 🧠 Understanding the RAG Architecture

The application follows a Retrieval-Augmented Generation workflow consisting of two major stages.

### 1. Document Processing and Indexing

1. The user uploads a PDF document.
2. PyPDFLoader extracts the document's text.
3. RecursiveCharacterTextSplitter divides the text into smaller chunks.
4. Hugging Face embeddings convert the chunks into vector representations.
5. ChromaDB stores the vectors for efficient retrieval.

### 2. Question Answering and Retrieval

1. The user enters a question through the Streamlit chat interface.
2. The retriever searches for relevant document passages.
3. Maximum Marginal Relevance (MMR) retrieves relevant and diverse chunks.
4. Retrieved passages are combined into a context.
5. The context and question are passed to TinyLlama.
6. The language model generates a response based on the provided context.
7. The answer is displayed in the Streamlit application.

### RAG Workflow

\`\`\`text
       PDF Document
             |
             v
       PyPDFLoader
             |
             v
      Text Extraction
             |
             v
    Text Chunking
             |
             v
    Hugging Face Embeddings
             |
             v
         ChromaDB
             |
             |
      User Question
             |
             v
      MMR Retriever
             |
             v
    Relevant Document Chunks
             |
             v
     Context + Question
             |
             v
         TinyLlama
             |
             v
      Generated Answer
             |
             v
      Streamlit Interface
\`\`\`

---

## 📂 Project Structure

\`\`\`text
StudyMate_RAG_Based_Document_Question_Answering_System/
│
├── app.py                 # Streamlit web application
│
├── main.py                # Command-line RAG implementation
│
├── create_database.py    # Creates the ChromaDB vector database
│
├── requirements.txt      # Python dependencies
│
├── Chroma_DB/             # Generated vector database
│
├── .env                   # Environment variables (not uploaded)
│
├── .gitignore             # Git ignored files
│
└── README.md              # Project documentation
\`\`\`

---

## ⚙️ Installation and Setup

Follow these steps to run StudyMate locally.

### Step 1: Clone the Repository

\`\`\`bash
git clone https://github.com/YOUR-USERNAME/StudyMate_RAG_Based_Document_Question_Answering_System.git
\`\`\`

### Step 2: Navigate to the Project Directory

\`\`\`bash
cd StudyMate_RAG_Based_Document_Question_Answering_System
\`\`\`

### Step 3: Create a Virtual Environment

\`\`\`bash
python -m venv venv
\`\`\`

Activate the environment:

**Windows:**

\`\`\`bash
venv\\Scripts\\activate
\`\`\`

**Linux / macOS:**

\`\`\`bash
source venv/bin/activate
\`\`\`

### Step 4: Install Dependencies

\`\`\`bash
pip install -r requirements.txt
\`\`\`

### Step 5: Run the Application

\`\`\`bash
streamlit run app.py
\`\`\`

The application will open in your browser.

**Note:** The first run may take some time because the Hugging Face embedding model and TinyLlama model need to be downloaded and loaded.

---

## 💬 How to Use StudyMate

1. Launch the Streamlit application.
2. Upload a PDF document using the sidebar.
3. Wait for the document processing and embedding generation to complete.
4. Enter your question in the chat input.
5. Receive an AI-generated answer based on your uploaded document.
6. Ask additional questions to explore the document.
7. Use the Clear Conversation option to reset the chat history.

### Example Questions

- Summarize the main idea of the document.
- Explain the important concepts.
- What are the key points discussed?
- Explain a particular topic in simple language.
- What does the document say about a specific concept?

---

## ⚡ RAG Configuration

The application uses the following document-processing and retrieval configuration:

| Parameter | Value |
|---|---|
| Chunk Size | 1000 characters |
| Chunk Overlap | 200 characters |
| Retrieval Method | Maximum Marginal Relevance (MMR) |
| Number of Retrieved Passages | 4 (default, configurable) |
| Fetch K | 10 |
| Lambda Multiplier | 0.5 |
| Language Model | TinyLlama 1.1B Chat |
| Vector Database | ChromaDB |

The number of retrieved passages can be adjusted through the Streamlit sidebar.

---

## 🔍 Additional Implementation

The project also includes separate scripts for experimenting with the RAG pipeline:

- **create_database.py:** Demonstrates PDF loading, text splitting, embedding generation, and persistent ChromaDB storage.
- **main.py:** Implements a command-line document question-answering workflow using an existing ChromaDB database.
- **app.py:** Provides the complete interactive Streamlit application.

**Note:** The command-line scripts are separate from the main Streamlit workflow. The PDF path in `create_database.py` should be updated to match your local environment before execution.

---

## 🔮 Future Improvements

- Support for multiple document formats such as DOCX and TXT.
- Support for uploading multiple documents simultaneously.
- Integration with additional LLM providers such as OpenAI and Mistral AI.
- Displaying source documents and page references with generated answers.
- Improved retrieval accuracy through advanced embedding and reranking techniques.
- Chat history storage and conversation management.
- Deployment on Streamlit Community Cloud or another hosting platform.

---

## 🎯 Learning Outcomes

Through this project, I gained practical experience with:

- Understanding Retrieval-Augmented Generation (RAG) architecture.
- Working with Large Language Models (LLMs).
- Implementing document loading and text preprocessing.
- Generating text embeddings using Hugging Face.
- Working with vector databases and semantic search.
- Implementing MMR-based document retrieval.
- Integrating LangChain components into an AI application.
- Building interactive AI applications using Streamlit.
- Understanding context-aware question answering.

---

## 👨‍💻 Author

**Kul Bakshi**

Computer Science Engineering | Artificial Intelligence & Machine Learning

GitHub: https://github.com/bakshikul

---

⭐ If you find this project interesting, consider giving the repository a star!
