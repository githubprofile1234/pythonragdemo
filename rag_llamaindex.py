# Python version used was 3.13.4, additional packages were installed in a virtual env using requirements.txt
from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader
)
from llama_index.core import Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama

DATA_DIR = "./data"

def create_index():
    """ Create index """
    documents = SimpleDirectoryReader(DATA_DIR).load_data(show_progress=True)
    embed_model = HuggingFaceEmbedding()
    Settings.embed_model = embed_model
    index = VectorStoreIndex.from_documents(documents, show_progress=True)
    return index

if __name__ == "__main__":
    index = create_index()
    llm = Ollama(model = "llama3:8b", request_timeout=300.0)
    query_engine = index.as_query_engine(llm = llm, similarity_top_k=5)
    response = query_engine.query("get quotes from all providers for name=name1")
    print(f"Query Response: {response}")
