import gradio as gr
from gallery_tab import create_gallery

with gr.Blocks() as demo:
    create_gallery()

demo.launch()