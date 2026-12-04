"""
The chat web page (Gradio).

Run from the project folder:  uv run app/app.py
Then open the link it prints, e.g. http://127.0.0.1:7860

The page opens straight away and shows a loading screen while the chatbot embeds its
data in the background. The loading screen disappears by itself when it is ready.
"""

import sys
import threading
import time
from pathlib import Path

# Let this file find the src/ folder
sys.path.append(str(Path(__file__).resolve().parent.parent))

import gradio as gr

from src.chatbot import STATUS, answer, warm_up
from ui.branding import LOGO_DATA_URI
from ui.layout import build_demo
from ui.styles import CUSTOM_CSS, OVERLAY_CSS, THEME

def respond(message, history):
    if not STATUS["ready"]:  # someone typed before start-up finished
        return "I'm still getting ready. Please try again in a moment."
    reply, sources = answer(message, history)
    return reply

def loading_html() -> str:
    """HTML of the loading screen, or "" when the chatbot is ready."""
    if STATUS["ready"]:
        return ""
    if STATUS["error"]:
        return (
            f'{OVERLAY_CSS}<div class="boot-overlay"><div class="boot-card">'
            f'<h2 class="boot-error">Start-up failed</h2>'
            f'<p>{STATUS["error"]}</p><p>Check the terminal for details.</p></div></div>'
        )
    done, total = STATUS["done"], STATUS["total"]
    if total:
        # first run only: show a percentage, never the number of rows
        pct = int(100 * done / total)
        text = "Setting things up for the first time. This can take a few minutes, please keep this page open."
        bar = f'<div class="boot-bar"><div style="width:{pct}%"></div></div><p class="boot-pct">{pct}%</p>'
    else:  # loading the model / building the keyword index
        text = "Just a moment, we are getting things ready."
        bar = '<div class="boot-bar indeterminate"><div></div></div>'
    return (
        f'{OVERLAY_CSS}<div class="boot-overlay"><div class="boot-card">'
        f'<img class="boot-logo" src="{LOGO_DATA_URI}" alt="PeKa B40">'
        f'<h2>Getting the assistant ready</h2>'
        f'<p>{text}</p>{bar}</div></div>'
    )


def watch_loading():
    """Runs for every visitor who opens the page: keeps the loading screen up until ready."""
    last = None
    while not STATUS["ready"] and not STATUS["error"]:
        html = loading_html()
        if html != last:  # only send when something changed (the logo makes the HTML large)
            yield html
            last = html
        time.sleep(1)
    yield loading_html()  # "" when ready, the error screen if start-up failed

demo = build_demo(respond)

with demo:
    loading_screen = gr.HTML("")
    demo.load(watch_loading, None, loading_screen, show_progress="hidden", concurrency_limit=None)


if __name__ == "__main__":
    # Embed in the background so the page can open (and show the loading screen) right away
    threading.Thread(target=warm_up, daemon=True).start()
    demo.launch(theme=THEME, css=CUSTOM_CSS)
