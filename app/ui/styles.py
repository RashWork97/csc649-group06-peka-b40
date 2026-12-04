"""Theme and CSS for the PeKa B40 frontend (frontend only, no chatbot logic)."""

import gradio as gr

THEME = gr.themes.Soft(
    primary_hue="blue",
    secondary_hue="sky",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Poppins"), "ui-sans-serif", "system-ui", "sans-serif"],
).set(
    body_background_fill="*neutral_200",
    block_background_fill="white",
    block_border_width="1px",
    block_border_color="*neutral_300",
)

CUSTOM_CSS = """
.gradio-container {
    max-width: 1000px !important;
    margin: auto !important;
}

.gradio-container h1 {
    text-align: left !important;
    color: #176B91 !important;
    font-weight: 700;
}
.dark .gradio-container h1 {
    color: #5BC0EB !important;
}
#brand-btn {
    font-size: 20px;
    font-weight: 700;
    justify-content: flex-start;
    background: transparent;
    border: none;
    box-shadow: none;
}

.nav-btn {
    width: 100%;
    justify-content: flex-start;
    text-align: left;
}

#brand-btn img {
    height: 55px;
    width: auto;
    margin-right: 8px;
}

#chat-input {
    background: white !important;
    border: 1.5px solid var(--neutral-500) !important;
    border-radius: 12px !important;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.12);
}

#chat-input:focus-within {
    border-color: var(--primary-600) !important;
    box-shadow: 0 0 0 3px var(--primary-200);
}

#chat-input textarea::placeholder {
    color: var(--neutral-500);
    opacity: 1;
}

.dark #chat-input {
    background: var(--neutral-800) !important;
}

"""

OVERLAY_CSS = """
<style>
/* Loading screen colours.
   Light mode: slate backdrop + white card.  Dark mode: deep navy with a blue accent. */
.boot-overlay {
  --boot-backdrop: rgba(226, 232, 240, 0.94);
  --boot-card: #ffffff;
  --boot-border: #cbd5e1;
  --boot-title: #176B91;
  --boot-text: #475569;
  --boot-track: #e2e8f0;
  --boot-accent: #2563eb;
  --boot-error: #b91c1c;
  --boot-shadow: 0 12px 40px rgba(15, 23, 42, 0.15);
}
.dark .boot-overlay {
  --boot-backdrop: rgba(8, 15, 33, 0.94);
  --boot-card: #0f1d3a;
  --boot-border: #1e3a6e;
  --boot-title: #5BC0EB;
  --boot-text: #94a3b8;
  --boot-track: #1e2d4d;
  --boot-accent: #3b82f6;
  --boot-error: #f87171;
  --boot-shadow: 0 12px 40px rgba(0, 0, 0, 0.5);
}

/* Layout */
.boot-overlay {
  position: fixed; inset: 0; z-index: 99999;
  display: flex; align-items: center; justify-content: center;
  background: var(--boot-backdrop);
  backdrop-filter: blur(6px);
}
.boot-card {
  width: min(420px, 90vw); padding: 36px 32px 32px; text-align: center;
  border-radius: 20px; border: 1px solid var(--boot-border);
  background: var(--boot-card); box-shadow: var(--boot-shadow);
}

/* Content */
.boot-logo { display: block; height: 64px; width: auto; margin: 0 auto 12px; }
.boot-card h2 { margin: 0 0 8px; font-size: 20px; font-weight: 700; color: var(--boot-title); }
.boot-card h2.boot-error { color: var(--boot-error); }
.boot-card p { margin: 0 0 20px; font-size: 14px; line-height: 1.5; color: var(--boot-text); }
.boot-card .boot-pct { margin: 10px 0 0; font-size: 13px; font-weight: 600; }

/* Progress bar */
.boot-bar { height: 8px; border-radius: 99px; background: var(--boot-track); overflow: hidden; }
.boot-bar > div { height: 100%; border-radius: 99px; background: var(--boot-accent); transition: width 0.4s ease; }
.boot-bar.indeterminate > div { width: 40% !important; animation: boot-slide 1.2s ease-in-out infinite; }
@keyframes boot-slide { 0% { margin-left: -40%; } 100% { margin-left: 100%; } }
@media (prefers-reduced-motion: reduce) { .boot-bar.indeterminate > div { animation: none; } }
</style>
"""