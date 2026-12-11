from langchain_community import vectorstores
from langchain_core.outputs import chat_result
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate


load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("INVALID API KEY")


def pdf_loader():

    path = input("Paste the path of pdf: ").strip().strip('"')

    if not os.path.exists(path):
        raise ValueError("Invalid path")

    loader = PyPDFLoader(path)

    try:
        doc = loader.load()
        print(f"Length of page : {len(doc)}")

        excerpts = "".join(d.page_content for d in doc)

        splitter = RecursiveCharacterTextSplitter(
            chunk_size = 800,
            chunk_overlap = 150
        )

        chunks = splitter.split_documents(doc)
        print(f"Length of chunks : {len(chunks)}")

    except Exception as e:
        raise ValueError(f"Error while loading documents: {e}") from e

    return chunks, excerpts


def get_vectorstore():

    chunks = pdf_loader()
    embeddings = HuggingFaceEmbeddings(
        model_name = "BAAI/bge-m3"
    )
    persist_directory = "chroma_db"

    try:
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=persist_directory,
            collection_name="document"
        )
    except Exception as e:
        raise ValueError(f"Error while creating vectorstore: {e}") from e

    return vectorstore


def retriever(vectorstore , query):
    
    mmr_retriever = vectorstore.as_retriever(
        search_type = "mmr",
        search_kwargs = {
            "k" : 4,
            "fetch_k" : 20,
            "lambda_mult" : 0.5
        }
    )

    result = mmr_retriever.invoke(query)
    
    return result


llm = ChatGroq(
    model = "qwen/qwen3.8-27b",
    temperature=0
)

prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Answer the question using ONLY the context below. "
     "If the answer is not in the context, say: \"I don't know based on the provided document.\"\n\n"
     "Context:\n{context}"),
    ("human", "{question}"),
])

def generator():

    vectorstore = get_vectorstore()

    while True:
        query = input("Ask your questions about document (type 'exit' to quit): ").strip()

        if query == "exit":
            break

        results = retriever(vectorstore, query)
        context = "\n\n".join(doc.page_content for doc in results)  
    
        messages = prompt.format_messages(
            context = context,
            question = query
        )

        response = llm.invoke(messages).content
        print(response)

    return response


if __name__ == "__main__":
    print(generator())


    

    

        











