from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import TextLoader

data = TextLoader(r'C:\Users\LENOVO\Desktop\RAG Project\document_loaders\note.txt')
docs = data.load()
splitter = CharacterTextSplitter(
  separator = "",
  chunk_size = 10,
  chunk_overlap = 1,
)
chunks = splitter.split_documents(docs) # splits on \n\n means 2-line breaks -> if separator = "" not used
# print(len(chunks))
# print(chunks)

for i in chunks:
  print(i.page_content)
  print()
  print()