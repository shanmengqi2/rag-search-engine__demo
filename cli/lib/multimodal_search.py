from PIL import Image
import numpy as np
from sentence_transformers import SentenceTransformer

from lib.search_utils import load_movies

class MultimodalSearch:
    def __init__(self, model_name="clip-ViT-B-32", documents: list[dict] = []) -> None:
        self.model = SentenceTransformer(model_name)
        self.documents = documents
        # self.texts in this format f"{doc['title']}: {doc['description']}"
        self.texts = [f"{doc['title']}: {doc['description']}" for doc in documents]
        self.text_embeddings = self.model.encode(self.texts, show_progress_bar=True)

    def embed_image(self, image_path):
        image = Image.open(image_path).convert("RGB")
        return self.model.encode([image])[0]
    
    def search_with_image(self, image_path) -> list[dict]:
        image_embedding = self.embed_image(image_path)
        similarities = []
        for emb in self.text_embeddings:
            similarities.append(cosine_similarity(image_embedding, emb))
        results = []
        for idx, score in enumerate(similarities):
            result = {
                "title": self.documents[idx]["title"],
                "document": self.documents[idx]["description"],
                "similarity_score": score,
            }
            results.append(result)
        return sorted(results, key=lambda x: x["similarity_score"], reverse=True)[:5]

def verify_image_embedding(image_path):
    search = MultimodalSearch()
    embedding = search.embed_image(image_path)
    print(f"Embedding shape: {embedding.shape[0]} dimensions")

def image_search_command(image_path):
    documents = load_movies() # Ensure movies are loaded before initializing MultimodalSearch
    search = MultimodalSearch(documents=documents)
    results = search.search_with_image(image_path)
    return results

def cosine_similarity(vec1, vec2):
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return dot_product / (norm1 * norm2)