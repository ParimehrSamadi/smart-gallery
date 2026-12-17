
from pathlib import Path
import gradio as gr

from gallery_tab import create_gallery
from search_tab import create_search_tab



PROJECT_DIR = Path(__file__).resolve().parent
CSS_PATH = PROJECT_DIR / "style.css"

with open(CSS_PATH, "r", encoding="utf-8") as file:
    custom_css = file.read()


with gr.Blocks(
    theme=gr.themes.Soft(
        primary_hue="violet",
        secondary_hue="blue",
        neutral_hue="slate"
    ),
    css=custom_css,
    title="جست‌وجوی هوشمند تصاویر",
    elem_id="app-root"
) as demo:

    # Header
    gr.Markdown(
        """
        Smart Gallery
        """,
        elem_classes=["hero-header"]
    )

    # Gallery tab
    with gr.Tab("گالری تصاویر"):
        create_gallery()

    # Text search tab
    with gr.Tab(" جست‌وجوی متنی"):
        create_search_tab()


# اجرای برنامه
if __name__ == "__main__":
    demo.launch()
