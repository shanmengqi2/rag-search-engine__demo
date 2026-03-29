import argparse


from lib.multimodal_search import image_search_command, verify_image_embedding

def main() -> None:
    parser = argparse.ArgumentParser(description="Multimodal Search CLI")
    subparsers = parser.add_subparsers(dest="commands", help="Available commands")

    verify_image_embedding_parser = subparsers.add_parser(
        "verify_image_embedding", help="Verify the image embedding process"
    )
    # required positional argument for the image path
    # sample, uv run cli/multimodal_search_cli.py verify_image_embedding 'data/paddington.jpeg'
    verify_image_embedding_parser.add_argument("image", help="Path to the image file to verify embedding")

    # image_search command
    image_search_parser = subparsers.add_parser(
        "image_search", help="Search documents based on an image"
    )
    # required positional argument for the image path
    image_search_parser.add_argument("image", help="Path to the image file to search with")

    args = parser.parse_args()
    

    match args.commands:
        case "verify_image_embedding":
          verify_image_embedding(args.image)
        case "image_search":
          results = image_search_command(args.image)
          '''
          print format:
          1. Paddington (similarity: 0.722)
   Deep in the rainforests of Peru, a young bear lives peacefully with his Aunt Lucy and Uncle Pastuzo,...
          '''
          for idx, result in enumerate(results, start=1):
              print(f"{idx}. {result['title']} (similarity: {result['similarity_score']:.3f})")
              print(f"   {result['document'][:200]}...")  # Print the first 200 characters of the document
              print()

if __name__ == "__main__":
    main()