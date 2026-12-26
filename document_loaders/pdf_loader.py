from langchain_community.document_loaders import PyPDFLoader

data = PyPDFLoader(
    r"C:\Users\LENOVO\Desktop\RAG Project\document_loaders\GRU.pdf"
)
docs = data.load()
print(docs)
# print(len(docs))