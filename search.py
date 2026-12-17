
import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "alphaedge-ai/clip-ViT-B-32-multilingual-v1-fa-16384"

print("Loading Persian text model...")

model = SentenceTransformer(MODEL_NAME)

print("Model loaded successfully!")

# Two Persian test sentences
sentences = [
    "یک ماشین قرمز در خیابان",
    "یک گربه سفید روی مبل"
]

print("\nConverting Persian texts to embeddings...")

embeddings = model.encode(
    sentences,
    convert_to_numpy=True,
    normalize_embeddings=True
)

print("\nResults:")
print("Number of sentences:", len(sentences))
print("Embedding shape:", embeddings.shape)
print("Embedding dimension:", embeddings.shape[1])

# Check that embeddings are valid
print("\nChecking embeddings...")

print("All values are finite:", np.isfinite(embeddings).all())
print("First embedding norm:", np.linalg.norm(embeddings[0]))
print("Second embedding norm:", np.linalg.norm(embeddings[1]))

# Calculate cosine similarity between the two texts
similarity = np.dot(embeddings[0], embeddings[1])

print("\nSimilarity between the two sentences:", similarity)

print("\nTest completed!")
