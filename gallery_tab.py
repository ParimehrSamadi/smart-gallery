import gradio as gr
import os

IMAGE_FOLDER = "images"

def create_gallery():

    image_paths = []

    for file in os.listdir(IMAGE_FOLDER):
        if file.lower().endswith((".jpg", ".jpeg", ".png")):
            image_paths.append(
                os.path.join(IMAGE_FOLDER, file)
            )

    with gr.Column():
        gr.Markdown("## Image Gallery")

        gr.Markdown(
            f"Total Images: {len(image_paths)}"
        )

        gr.Gallery(
            value=image_paths,
            label="Dataset Images",
            columns=4,
            height=500,
            object_fit="contain"
        )