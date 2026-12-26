from langchain_community.document_loaders import TextLoader

data = TextLoader(
    r"C:\Users\LENOVO\Desktop\RAG Project\document_loaders\notes.txt"
)
docs = data.load()
print(docs[0].page_content)