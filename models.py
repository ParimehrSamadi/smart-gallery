from sentence_transformers import SentenceTransformer

print("downloading image model...")
SentenceTransformer("clip-ViT-B-32").save("models/clip-image")

print("downloading text model...")
SentenceTransformer("sentence-transformers/clip-ViT-B-32-multilingual-v1").save("models/clip-text")

print("done")