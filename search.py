
import torch
import numpy as np

from multilingual_clip import pt_multilingual_clip
from transformers import AutoTokenizer


MODEL_NAME = "alphaedge-ai/clip-ViT-B-32-multilingual-v1-fa-16384"


class TextSearch:

    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        print("Loading M-CLIP text encoder...")

        self.model = pt_multilingual_clip.MultilingualCLIP.from_pretrained(
            MODEL_NAME
        ).to(self.device)

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

        self.model.eval()

        print("Text encoder loaded successfully!")

    def encode_text(self, text):

        if not text or not text.strip():
            raise ValueError("Search text cannot be empty.")

        with torch.no_grad():
            embedding = self.model.forward(
                [text],
                self.tokenizer
            )

        embedding = embedding.detach().cpu().numpy().astype(np.float32)

        return embedding


if __name__ == "__main__":

    searcher = TextSearch()
    query = "یک سگ در حال بازی با توپ"

    embedding = searcher.encode_text(query)

    print("\nInput:", query)
    print("Embedding shape:", embedding.shape)
    print("Embedding:", embedding)
