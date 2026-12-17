
import gradio as gr
from src.search import search_images


# Function to handle text search
def run_text_search(query):

    try:
        results = search_images(query, top_k=5)

        # Prepare results for Gradio Gallery
        gallery_results = []

        for result in results:
            image_path = result["image_path"]
            similarity = result["similarity"]

            caption = f"Similarity: {similarity:.3f}"

            gallery_results.append((image_path, caption))

        return gallery_results

    except Exception as e:
        raise gr.Error(str(e))


# Create text search interface
def create_search_tab():

    with gr.Column():

        gr.Markdown("## Persian Text-to-Image Search")

        query_input = gr.Textbox(
            label="Search Query",
            placeholder="مثلاً: یک گربه سفید روی مبل",
            lines=2
        )

        search_button = gr.Button(
            "Search",
            variant="primary"
        )

        results_gallery = gr.Gallery(
            label="Search Results",
            columns=3,
            height=500,
            object_fit="contain"
        )

        search_button.click(
            fn=run_text_search,
            inputs=query_input,
            outputs=results_gallery
        )
