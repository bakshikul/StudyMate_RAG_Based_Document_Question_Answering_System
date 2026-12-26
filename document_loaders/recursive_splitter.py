from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

data = PyPDFLoader(
    r"C:\Users\LENOVO\Desktop\RAG Project\document_loaders\GRU.pdf"
)
docs = data.load()
# print(docs)
# print(len(docs))

splitter = RecursiveCharacterTextSplitter(
  chunk_size = 1000,
  chunk_overlap = 10,
)

chunks = splitter.split_documents(docs)
# print(len(chunks))
print(chunks[0].page_content)