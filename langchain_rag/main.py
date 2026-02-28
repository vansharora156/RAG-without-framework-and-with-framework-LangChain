import os
import argparse
from dotenv import load_dotenv

from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

class LangChainRAGPipeline:
    def __init__(self):
        self.data_dir = "data"
        self.index_path = "faiss_index"
        
        print("Loading local embedding model: all-MiniLM-L6-v2")
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        
        self.llm = ChatOpenAI(
            model="llama-3.3-70b-versatile",
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url="https://api.groq.com/openai/v1",
            temperature=0
        )

    def ingest_data(self):
        print(f"Loading documents from {self.data_dir}...")
        
        documents = []
        for file in os.listdir(self.data_dir):
            path = os.path.join(self.data_dir, file)
            if file.endswith(".txt"):
                loader = TextLoader(path)
                documents.extend(loader.load())
            elif file.endswith(".pdf"):
                loader = PyPDFLoader(path)
                documents.extend(loader.load())

        if not documents:
            print("No documents found to process.")
            return

        print(f"Loaded {len(documents)} documents. Splitting text...")
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        chunks = text_splitter.split_documents(documents)
        print(f"Created {len(chunks)} chunks.")
        
        print("Creating and saving FAISS vector store...")
        vectorstore = FAISS.from_documents(chunks, self.embeddings)
        vectorstore.save_local(self.index_path)
        print(f"Vector store successfully saved to {self.index_path}")

    def query(self, user_query: str):
        if not os.path.exists(self.index_path):
            return "Index not found. Please run ingest first using --ingest."

        vectorstore = FAISS.load_local(
            self.index_path, 
            self.embeddings,
            allow_dangerous_deserialization=True
        )
        retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

        system_prompt = (
            "You are an assistant for question-answering tasks. "
            "Use the following pieces of retrieved context to answer the question. "
            "If you don't know the answer, say that you don't know. "
            "Cite the source and page of your information using the metadata provided.\n\n"
            "Context:\n{context}"
        )

        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{input}"),
        ])

        print(f"Querying: {user_query}")
        
        # Retrieve context manually
        docs = retriever.invoke(user_query)
        context = "\n\n".join([f"Source: {d.metadata.get('source', 'Unknown')}\nContent:\n{d.page_content}" for d in docs])
        
        messages = prompt.format_messages(input=user_query, context=context)
        response = self.llm.invoke(messages)
        
        # To print sources clearly
        print(f"\nRetrieved {len(docs)} relevant chunks.")
        
        return response.content

def main():
    parser = argparse.ArgumentParser(description="LangChain based RAG implementation")
    parser.add_argument("--query", type=str, help="Question to ask the RAG agent")
    parser.add_argument("--ingest", action="store_true", help="Ingest new documents from 'data/' directory")
    parser.add_argument("--interactive", action="store_true", help="Run in interactive chat mode")
    
    args = parser.parse_args()
    
    print("Initializing LangChain RAG Pipeline...")
    pipeline = LangChainRAGPipeline()
    
    if args.ingest:
        print("\nStarting ingestion process...")
        pipeline.ingest_data()
        
    if args.query:
        print(f"\nUser Query: {args.query}")
        print("-" * 50)
        answer = pipeline.query(args.query)
        print("-" * 50)
        print("Answer:")
        print(answer)
        print("-" * 50)

    if args.interactive:
        print("\n=== Interactive RAG Chat ===")
        print("Type 'exit' or 'quit' to stop.")
        while True:
            try:
                user_input = input("\nYour Question: ")
                if user_input.lower() in ['exit', 'quit']:
                    break
                if not user_input.strip():
                    continue
                
                print("-" * 30)
                answer = pipeline.query(user_input)
                print(f"\nAnswer:\n{answer}")
                print("-" * 30)
            except KeyboardInterrupt:
                break
    
    if not (args.ingest or args.query or args.interactive):
        print("Please provide --ingest, --query, or --interactive arguments.")
        parser.print_help()

if __name__ == "__main__":
    main()
