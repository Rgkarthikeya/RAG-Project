import argparse
import sys
from pathlib import Path
from src.rag_pipeline import RAGPipeline


def print_banner():
    banner = r"""
=============================================================
           Document RAG Pipeline (FAISS + Llama)
=============================================================
    """
    print(banner)


def main():
    parser = argparse.ArgumentParser(description="Multi-Doc RAG with FAISS and Llama")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Command: Ingest
    ingest_parser = subparsers.add_parser("ingest", help="Ingest a document or directory into FAISS")
    ingest_parser.add_argument("path", help="Path to file (.pdf, .docx, .txt, .md, .csv, .json) or directory")

    # Command: Query
    query_parser = subparsers.add_parser("query", help="Ask a question against indexed documents")
    query_parser.add_argument("prompt", help="Question or prompt to answer")
    query_parser.add_argument("--top-k", type=int, default=4, help="Number of chunks to retrieve (default: 4)")

    # Command: Chat
    subparsers.add_parser("chat", help="Start an interactive RAG chat session")

    # Command: Stats
    subparsers.add_parser("stats", help="Display FAISS vector store status and indexed documents")

    # Command: Reset
    subparsers.add_parser("reset", help="Clear all indexed vectors and documents")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    pipeline = RAGPipeline()

    if args.command == "ingest":
        target = Path(args.path)
        if target.is_dir():
            res = pipeline.ingest_directory(target)
            print(f"Directory Ingestion Result: {res}")
        elif target.is_file():
            res = pipeline.ingest_file(target)
            print(f"File Ingestion Result: {res}")
        else:
            print(f"Error: Path does not exist: {target}")

    elif args.command == "query":
        print(f"\nSearching FAISS & Querying Model for: '{args.prompt}'\n" + "-" * 50)
        res = pipeline.query(args.prompt, top_k=args.top_k)
        print("\n=== Answer ===")
        print(res.get("answer"))

        lat = res.get("latency", {})
        tok = res.get("tokens", {})
        ev = res.get("evaluation", {})
        sec = res.get("security", {})

        print("\n=== Telemetry & Performance ===")
        print(f"⏱️ Latency: Total: {lat.get('total_latency_ms')}ms | Embed: {lat.get('embedding_ms')}ms | FAISS: {lat.get('faiss_search_ms')}ms | LLM: {lat.get('llm_generation_ms')}ms")
        print(f"🪙 Tokens: Prompt: {tok.get('prompt_tokens')} | Output: {tok.get('completion_tokens')} | Speed: {tok.get('tokens_per_second')} t/s | Utilization: {tok.get('context_utilization_pct')}%")
        print(f"🎯 Evaluation: Groundedness: {ev.get('groundedness_score')}/5.0 ({ev.get('groundedness_pct')}%) | Hallucination Risk: {ev.get('hallucination_risk')} | Avg Sim: {ev.get('avg_similarity_score')}")
        print(f"🛡️ Security: Injection Check: {'Passed' if sec.get('is_safe') else 'FLAGGED'} | Threat Level: {sec.get('threat_level')}")

        print("\n=== Citations & Sources ===")
        for s in res.get("sources", []):
            page_info = f", Page {s['page']}" if s.get("page") else ""
            row_info = f", Row {s['row']}" if s.get("row") else ""
            print(f"- [{s['source']}{page_info}{row_info}] Similarity: {s['score']}")
            print(f"  Snippet: {s['text_preview']}\n")

    elif args.command == "chat":
        print_banner()
        stats = pipeline.get_stats()
        print(f"Vector Store Status: {stats.get('total_vectors', 0)} vectors indexed from {len(stats.get('sources', []))} document(s).")
        print("Type 'exit' or 'quit' to end. Type '!stats' for index info.\n")

        while True:
            try:
                user_input = input("\nYou > ").strip()
                if not user_input:
                    continue
                if user_input.lower() in {"exit", "quit"}:
                    print("Goodbye!")
                    break
                if user_input == "!stats":
                    print(pipeline.get_stats())
                    continue

                res = pipeline.query(user_input)
                print(f"\nModel ({res.get('provider')} / {res.get('model')}) >")
                print(res.get("answer"))

                lat = res.get("latency", {})
                tok = res.get("tokens", {})
                ev = res.get("evaluation", {})
                print(f"\n[Telemetry: ⏱️ {lat.get('total_latency_ms')}ms | 🪙 {tok.get('tokens_per_second')} t/s | 🎯 Groundedness: {ev.get('groundedness_pct')}% | Risk: {ev.get('hallucination_risk')}]")

                print("\n[Sources Retrieved]:")
                for s in res.get("sources", []):
                    p = f" (Page {s['page']})" if s.get('page') else ""
                    print(f" * {s['source']}{p} | Score: {s['score']}")

            except KeyboardInterrupt:
                print("\nExiting...")
                break

    elif args.command == "stats":
        stats = pipeline.get_stats()
        print("\n=== FAISS Vector Store Statistics ===")
        for k, v in stats.items():
            print(f"{k}: {v}")

    elif args.command == "reset":
        confirm = input("Are you sure you want to delete all FAISS vectors? (y/N): ")
        if confirm.lower() == "y":
            pipeline.reset_index()
            print("FAISS index has been reset.")


if __name__ == "__main__":
    main()
