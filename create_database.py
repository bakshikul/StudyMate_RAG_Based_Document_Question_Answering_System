# load pdf
# create chunks
# create the embeddings
# store in chroma db

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma


loader = PyPDFLoader(r"C:\Users\LENOVO\Desktop\RAG Project\document_loaders\deep_learning_book.pdf")
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(
  chunk_size = 1000,
  chunk_overlap = 200,
)
chunks = splitter.split_documents(docs)

hugging_embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")

vector_store = Chroma.from_documents(
  documents = chunks,
  embedding = hugging_embeddings,
  persist_directory = "Chroma_DB"
)

