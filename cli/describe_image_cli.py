import argparse
import mimetypes

from lib.describe_image import describe_image_command

def main() -> None:
    parser = argparse.ArgumentParser(description="Describe an image based on a text query")
    parser.add_argument("--image", required=True, help="Path to the image file")
    parser.add_argument("--query", required=True, help="Text query to rewrite based on the image")
    args = parser.parse_args()

    
    mime, _ = mimetypes.guess_type(args.image)
    mime = mime or "image/jpeg"
    describe_image_command(args.image, args.query, mime)

if __name__ == "__main__":
    main()