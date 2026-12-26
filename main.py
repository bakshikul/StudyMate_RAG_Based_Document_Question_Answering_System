from dotenv import load_dotenv
load_dotenv()

from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings

# from langchain_community.document_loaders import TextLoader
# from langchain_community.document_loaders import PyPDFLoader
# from langchain_text_splitters import RecursiveCharacterTextSplitter

# from langchain_mistralai import ChatMistralAI
# model = ChatMistralAI(model = 'mistral-small-2506')

# data = TextLoader(
#     r"C:\Users\LENOVO\Desktop\RAG Project\document_loaders\notes.txt"
# )
# docs = data.load()

# data = PyPDFLoader(r"C:\Users\LENOVO\Desktop\RAG Project\document_loaders\deep_learning_book.pdf")
# docs = data.load()

# splitter = RecursiveCharacterTextSplitter(
#   chunk_size = 1000,
#   chunk_overlap = 200,
# )

# chunks = splitter.split_documents(docs)

embeddings_model = HuggingFaceEmbeddings()

vector_store = Chroma(
  persist_directory = "Chroma_DB",
  embedding_function = embeddings_model,
)

retriever = vector_store.as_retriever(
  search_type  = "mmr",
  search_kwargs = {
    "k" : 4,
    "fetch_k" : 10,
    "lambda_mult" : 0.5,
  },
)

llm = HuggingFacePipeline.from_model_id(
  model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
  task = "text-generation",
  pipeline_kwargs = dict(
        max_new_tokens=512,
        do_sample=False,
        repetition_penalty=1.03,
    )
)

model = ChatHuggingFace(llm = llm)

template = ChatPromptTemplate.from_messages(

  [('system',  """
You are a helpful AI assistant
Use only the provided context to answer the question
If the answer is not present in the context,
Say : 'I could not find the answer in the given document' 
"""), 
   ("human" , """
Context : {context}
Question : {question}
""")]
)

print("---------- RAG System Created ----------")
print("Press 0 to exit ")

while True :
  query = input("You : ")

  if query == "0" :
    break

  docs = retriever.invoke(query)
  context = "\n\n".join (
    [doc.page_content for doc in docs]
  )
  final_prompt = template.invoke(
    {
      "context" : context,
      "question" : query,
    }
  )
  response = model.invoke(final_prompt)
  print()
  print("AI Response : " , response.content)


# prompt = template.format_messages(data = docs[1])
# response = model.invoke(prompt)
# print(response.content)