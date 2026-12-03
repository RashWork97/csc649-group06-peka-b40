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