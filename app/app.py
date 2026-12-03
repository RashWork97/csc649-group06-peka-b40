"""
The chat web page (Gradio).

Run from the project folder:  uv run app/app.py
Then open the link it prints, e.g. http://127.0.0.1:7860
"""

import sys
from pathlib import Path

# Let this file find the src/ folder
sys.path.append(str(Path(__file__).resolve().parent.parent))

import gradio as gr

from src.chatbot import answer
from ui.layout import build_demo
from ui.styles import CUSTOM_CSS, THEME



def respond(message, history):
    reply, sources = answer(message, history)
    if not sources:
        return reply
    return reply #+ "\n\n**Sources:**\n" + "\n".join(f"- {s}" for s in sources)


#gr.ChatInterface(
#    fn=respond,
#    title="PeKa B40 Health Assistant",
#    description=(
#        "*(Skim Peduli Kesihatan untuk Kumpulan B40)*\n"
#        "Find PeKa B40 panel clinics across Malaysia (address, phone number, map) "
#        "and get answers about the PeKa Sihat and Skim Perubatan MADANI programmes."
#    ),
#).launch(theme=THEME, css=CUSTOM_CSS)

demo = build_demo(respond)

if __name__ == "__main__":
    demo.launch(theme=THEME, css=CUSTOM_CSS)