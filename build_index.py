import os
import numpy as np
from PIL import Image
from sentence_transformers import SentenceTransformer
import faiss

# مسیر پوشه تصاویر
IMAGE_FOLDER = "images"

# مسیر ذخیره خروجی‌ها
OUTPUT_FOLDER = "embeddings"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# بارگذاری مدل هوش مصنوعی
model = SentenceTransformer("clip-ViT-B-32")

# جمع‌آوری تصاویر
image_paths = []

for filename in os.listdir(IMAGE_FOLDER):
    if filename.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".jfif")):
        image_paths.append(os.path.join(IMAGE_FOLDER, filename))

print("Number of images:", len(image_paths))

# استخراج ویژگی تصاویر
embeddings = []

for path in image_paths:
    try:
        image = Image.open(path).convert("RGB")

        embedding = model.encode(
            image,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        embeddings.append(embedding)

        print("Processed:", path)

    except Exception as e:
        print("Error:", path, e)

# تبدیل بردارها به آرایه NumPy
embeddings = np.array(embeddings, dtype="float32")

# ساخت ایندکس FAISS
dimension = embeddings.shape[1]

index = faiss.IndexFlatIP(dimension)
index.add(embeddings)

# ذخیره بردارهای تصاویر
np.save("embeddings/image_vectors.npy", embeddings)

# ذخیره ایندکس FAISS
faiss.write_index(index, "embeddings/faiss.index")

# ذخیره مسیر تصاویر در فایل متنی
with open("embeddings/files.txt", "w", encoding="utf-8") as f:
    for path in image_paths:
        f.write(path + "\n")

print("All files saved successfully!")

print("Index created successfully!")
print("Total indexed images:", index.ntotal)