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
from ui.layout import build_demo
from ui.styles import CUSTOM_CSS, THEME


def respond(message, history):
    if not STATUS["ready"]:  # someone typed before start-up finished
        return "I'm still getting ready. Please try again in a moment."
    reply, sources = answer(message, history)
    return reply


# ---------- loading screen ----------

OVERLAY_CSS = """
<style>
.boot-overlay {
  position: fixed; inset: 0; z-index: 99999;
  display: flex; align-items: center; justify-content: center;
  background: rgba(15, 23, 42, 0.92);
}
.boot-card {
  width: min(420px, 90vw); padding: 32px; border-radius: 16px; text-align: center;
  background: #ffffff; color: #0f172a; font-family: system-ui, sans-serif;
  box-shadow: 0 10px 40px rgba(0, 0, 0, 0.35);
}
.boot-card h2 { margin: 16px 0 6px; font-size: 20px; }
.boot-card p { margin: 0 0 16px; font-size: 14px; color: #475569; }
.boot-spinner {
  width: 44px; height: 44px; margin: 0 auto; border-radius: 50%;
  border: 4px solid #e2e8f0; border-top-color: #3b82f6;
  animation: boot-spin 0.9s linear infinite;
}
.boot-bar { height: 8px; border-radius: 99px; background: #e2e8f0; overflow: hidden; }
.boot-bar > div { height: 100%; background: #3b82f6; transition: width 0.4s ease; }
.boot-bar.indeterminate > div { width: 40% !important; animation: boot-slide 1.2s ease-in-out infinite; }
.boot-error { color: #b91c1c; }
@keyframes boot-spin { to { transform: rotate(360deg); } }
@keyframes boot-slide { 0% { margin-left: -40%; } 100% { margin-left: 100%; } }
</style>
"""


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
        pct = int(100 * done / total)
        bar = f'<div class="boot-bar"><div style="width:{pct}%"></div></div><p>{pct}% ({done}/{total})</p>'
    else:  # no row count yet (loading the model / building the keyword index)
        bar = '<div class="boot-bar indeterminate"><div></div></div>'
    return (
        f'{OVERLAY_CSS}<div class="boot-overlay"><div class="boot-card">'
        f'<div class="boot-spinner"></div><h2>Getting the assistant ready</h2>'
        f'<p>{STATUS["message"]}</p>{bar}</div></div>'
    )


def watch_loading():
    """Runs for every visitor who opens the page: keeps the loading screen up until ready."""
    while not STATUS["ready"] and not STATUS["error"]:
        yield loading_html()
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
