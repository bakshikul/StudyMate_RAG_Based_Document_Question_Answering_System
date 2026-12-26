# 📚 StudyMate – RAG-Based Document Question Answering System

StudyMate is a Python-based application that lets you upload PDF documents and ask questions about their content. It uses Retrieval-Augmented Generation (RAG) to find relevant information from a document and generate answers based on the retrieved content.

I built this project to understand how RAG works in practice, from loading and processing documents to generating embeddings, retrieving relevant information, and passing the context to a language model.

## 🚀 Features

- **PDF Upload:** Upload PDF documents directly through the application.
- **Text Extraction:** Extract document content using PyPDFLoader.
- **Text Chunking:** Split large documents into smaller chunks for efficient retrieval.
- **Embeddings:** Convert text into vector representations using Hugging Face embeddings.
- **Vector Database:** Store and retrieve document embeddings using ChromaDB.
- **Semantic Retrieval:** Find relevant passages using Maximum Marginal Relevance (MMR).
- **AI-Powered Answers:** Generate context-based responses using TinyLlama.
- **Interactive Chat:** Ask multiple questions through a Streamlit interface.
- **Chat Management:** Clear the conversation whenever needed.
- **Context-Based Responses:** The model is instructed not to use information outside the retrieved document context.

## 🛠️ Tech Stack

| Technology | Usage |
|---|---|
| Python | Application development |
| LangChain | RAG pipeline |
| Streamlit | User interface |
| ChromaDB | Vector storage |
| Hugging Face | Embeddings and model integration |
| TinyLlama | Answer generation |
| PyPDFLoader | PDF processing |
| Sentence Transformers | Text embeddings |

## 🧠 How It Works

The project follows a Retrieval-Augmented Generation workflow.

**1. Document Processing**

1. Upload a PDF document.
2. Extract its text using PyPDFLoader.
3. Split the extracted text into smaller chunks.
4. Generate embeddings using Hugging Face.
5. Store the embeddings in ChromaDB.

**2. Question Answering**

1. Enter a question in the chat interface.
2. The retriever searches for relevant document passages.
3. MMR retrieves relevant and diverse chunks.
4. The retrieved passages are combined into context.
5. The context and question are passed to TinyLlama.
6. The model generates an answer using the provided context.
7. The answer appears in the Streamlit interface.

## 📂 Project Structure

The repository contains the following files:

- `app.py` – Main Streamlit application with PDF upload, document processing, retrieval, and chat functionality.
- `main.py` – Command-line implementation of the RAG pipeline.
- `create_database.py` – Loads a PDF, generates embeddings, and creates a persistent ChromaDB database.
- `requirements.txt` – Python dependencies required by the project.
- `Chroma_DB/` – Generated vector database when using the database creation script.
- `.env` – Local environment configuration; not included in version control.
- `.gitignore` – Specifies files and folders Git should ignore.
- `README.md` – Project documentation.

## ⚙️ Installation and Setup

Follow these steps to run the project on your computer.

**Step 1: Clone the repository**

    git clone https://github.com/bakshikul/StudyMate_RAG_Based_Document_Question_Answering_System.git

**Step 2: Open the project directory**

    cd StudyMate_RAG_Based_Document_Question_Answering_System

**Step 3: Create a virtual environment**

    python -m venv venv

Activate it on Windows:

    venv\Scripts\activate

**Step 4: Install the required dependencies**

    pip install -r requirements.txt

**Step 5: Start the application**

    streamlit run app.py

The application will open in your browser.

**Note:** On the first run, Hugging Face may download the embedding model and TinyLlama model. This can take some time depending on your internet connection and system resources.

## 💬 Using the Application

1. Run the Streamlit application.
2. Upload a PDF using the sidebar.
3. Wait for the document to be processed.
4. Enter a question in the chat box.
5. Read the generated response.
6. Continue asking questions about the uploaded document.

Some example questions:

- Summarize the main idea of this document.
- Explain the important concepts.
- What are the key points discussed?
- Explain a particular topic in simple language.

## ⚡ RAG Configuration

The following settings are used in the current Streamlit implementation:

| Parameter | Configuration |
|---|---|
| Chunk Size | 1000 |
| Chunk Overlap | 200 |
| Retrieval Method | MMR |
| Retrieved Passages (k) | 4 by default |
| Fetch K | 10 |
| Lambda Multiplier | 0.5 |
| Language Model | TinyLlama 1.1B Chat |
| Vector Database | ChromaDB |

The number of retrieved passages can also be adjusted using the sidebar slider.

## 📌 Additional Scripts

Apart from the Streamlit application, the project includes two scripts for understanding the individual stages of a RAG pipeline.

**create_database.py**

Handles PDF loading, text splitting, embedding generation, and persistent storage in ChromaDB.

**main.py**

Implements a command-line question-answering system that retrieves relevant passages from an existing ChromaDB database and generates answers using TinyLlama.

These scripts are separate implementations and are not required to launch the main Streamlit application.

## 🔮 Future Improvements

Some improvements I would like to explore next:

- Support for DOCX and TXT documents.
- Multiple PDF uploads.
- Integration with additional LLM providers.
- Displaying source pages for generated answers.
- Improving retrieval accuracy with reranking.
- Saving chat history.
- Deploying the application online.

## 🎓 What I Learned

While building this project, I gained practical experience with:

- Understanding Retrieval-Augmented Generation (RAG).
- Working with Large Language Models (LLMs).
- Document loading and text preprocessing.
- Text embeddings and semantic search.
- Vector databases using ChromaDB.
- MMR-based document retrieval.
- Building RAG pipelines using LangChain.
- Integrating AI models into Python applications.
- Developing interactive applications using Streamlit.

## 👨‍💻 Author

**Kul Bakshi**

Computer Science Engineering | Artificial Intelligence & Machine Learning

- GitHub: [@bakshikul](https://github.com/bakshikul)
- Live Demo: https://studymateragbaseddocumentquestionansweringsystem-umni2cahzhrvw.streamlit.app/
- Project Repository: [StudyMate – RAG-Based Document Question Answering System](https://github.com/bakshikul/StudyMate_RAG_Based_Document_Question_Answering_System)

---

If you find this project useful or interesting, feel free to explore the repository and leave a ⭐!
