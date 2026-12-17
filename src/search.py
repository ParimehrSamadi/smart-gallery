
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


MODEL_NAME = "alphaedge-ai/clip-ViT-B-32-multilingual-v1-fa-16384"

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INDEX_PATH = PROJECT_ROOT / "embeddings" / "faiss.index"
IMAGE_PATHS_FILE = PROJECT_ROOT / "embeddings" / "files.txt"

text_model = SentenceTransformer(MODEL_NAME)

if not INDEX_PATH.exists():
    raise FileNotFoundError(f"FAISS index not found: {INDEX_PATH}")

if not IMAGE_PATHS_FILE.exists():
    raise FileNotFoundError(f"Image paths file not found: {IMAGE_PATHS_FILE}")

index = faiss.read_index(str(INDEX_PATH))

with open(IMAGE_PATHS_FILE, "r", encoding="utf-8") as file:
    image_paths = [line.strip() for line in file if line.strip()]

if index.ntotal != len(image_paths):
    raise ValueError("FAISS index and image paths have different sizes.")

if index.d == 0:
    raise ValueError("FAISS index has an invalid embedding dimension.")


def search_images(query, top_k=5):
    # اعتبارسنجی کوئری
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    if index.ntotal == 0:
        return []

    # Convert text into embedding
    query_embedding = text_model.encode(
        [query.strip()],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embedding = np.ascontiguousarray(
        query_embedding,
        dtype=np.float32
    )

    # Check embedding dimensions
    if query_embedding.shape[1] != index.d:
        raise ValueError(
            f"Embedding dimension mismatch: "
            f"text={query_embedding.shape[1]}, image={index.d}"
        )

    # Search 
    k = min(top_k, index.ntotal)

    scores, indices = index.search(query_embedding, k)

    # تبدیل اندیس به مسیر تصویر
    results = []

    for score, image_index in zip(scores[0], indices[0]):

        if image_index == -1:
            continue

        results.append({
            "image_path": image_paths[int(image_index)],
            "similarity": float(score)
        })

    return results

# تست

if __name__ == "__main__":

    query = str(input('موضوع موردنظرتون رو بنویسین: '))

    results = search_images(query, top_k=5)

    print("\nSearch results:")

    for result in results:
        print("Image:", result["image_path"])
        print("Similarity:", result["similarity"])
        print("-" * 30)