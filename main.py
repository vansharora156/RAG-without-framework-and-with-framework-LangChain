import os
import argparse
from src.rag_pipeline import RAGPipeline

def main():
    parser = argparse.ArgumentParser(description="Industry-Grade RAG Agent (Core Python, No Frameworks)")
    parser.add_argument("--query", type=str, help="Question to ask the RAG agent")
    parser.add_argument("--ingest", action="store_true", help="Ingest new documents from 'data/' directory")
    parser.add_argument("--interactive", action="store_true", help="Run in interactive chat mode")
    
    args = parser.parse_args()
    
    # Initialize Pipeline
    print("Initializing RAG Pipeline...")
    pipeline = RAGPipeline()
    
    if args.ingest:
        print("Starting ingestion process...")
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
    
    if not args.ingest and not args.query and not args.interactive:
        print("Please provide --ingest, --query, or --interactive arguments.")
        print("Example: python main.py --ingest")
        print("Example: python main.py --interactive")

if __name__ == "__main__":
    main()
