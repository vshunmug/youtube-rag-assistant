
from langchain.vectorstores import FAISS
from langchain.embeddings import OpenAIEmbeddings
from langchain.llms import OpenAI
from langchain.chains import RetrievalQA

def get_rag_chain(index_dir="index/faiss_kb_index"):
    db = FAISS.load_local(index_dir, OpenAIEmbeddings())
    chain = RetrievalQA.from_chain_type(llm=OpenAI(temperature=0), retriever=db.as_retriever())
    return chain

if __name__ == "__main__":
    chain = get_rag_chain()
    query = input("Ask a question: ")
    answer = chain.run(query)
    print("Answer:", answer)
