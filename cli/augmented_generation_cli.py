import argparse

from lib.augmented_generation import citations_command, question_command, rag_command, summarize_command


def main():
    parser = argparse.ArgumentParser(
        description="Retrieval Augmented Generation CLI")
    subparsers = parser.add_subparsers(
        dest="command", help="Available commands")

    rag_parser = subparsers.add_parser(
        "rag", help="Perform RAG (search + generate answer)"
    )
    rag_parser.add_argument("query", type=str, help="Search query for RAG")

    # Add a new summarize command to the cli/augmented_generation_cli.py script. It should accept a required query positional argument and an optional --limit argument that defaults to 5.
    summarize_parser = subparsers.add_parser(
        "summarize", help="Summarize a given text"
    )
    summarize_parser.add_argument("query", type=str, help="Text to summarize")
    summarize_parser.add_argument(
        "--limit", type=int, default=5, help="Maximum number of sentences in the summary (default: 5)"
    )

    # Add a new citations command to the cli/augmented_generation_cli.py script. It should accept a required query positional argument and an optional --limit argument that defaults to 5.
    citations_parser = subparsers.add_parser(
        "citations", help="Generate citations for a given query"
    )
    citations_parser.add_argument("query", type=str, help="Query for generating citations")
    citations_parser.add_argument(
        "--limit", type=int, default=5, help="Maximum number of citations to generate (default: 5)"
    )

    # Add a new question command to the cli/augmented_generation_cli.py script. It should accept a required question positional argument and an optional --limit argument that defaults to 5.
    question_parser = subparsers.add_parser(
        "question", help="Ask a question"
    )
    question_parser.add_argument("query", type=str, help="Question to ask")
    question_parser.add_argument(
        "--limit", type=int, default=5, help="Maximum number of results to display (default: 5)"
    )


    args = parser.parse_args()

    match args.command:
        case "rag":
            result = rag_command(args.query)
            print("Search Results:")
            for document in result["search_results"]:
                print(f"  - {document['title']}")
            print()
            print("RAG Response:")
            print(result["answer"])
        case "summarize":
            result = summarize_command(args.query, limit=args.limit)
            print("Search Results:")
            for document in result["search_results"]:
                print(f"  - {document['title']}")
            print()
            print("LLM Summary:")
            print(result["summary"])
        case "citations":
            result = citations_command(args.query, limit=args.limit)
            print("Search Results:")
            for document in result["search_results"]:
                print(f"  - {document['title']}")
            print()
            print("LLM Answers:")
            print(result["citations"])
        case "question":
            result = question_command(args.query, limit=args.limit)
            print("Search Results:")
            for document in result["search_results"]:
                print(f"  - {document['title']}")
            print()
            print("Answer:")
            print(result["question"])

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
