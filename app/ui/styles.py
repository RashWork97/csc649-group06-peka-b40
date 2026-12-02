"""Theme and CSS for the PeKa B40 frontend (frontend only, no chatbot logic)."""

import gradio as gr

THEME = gr.themes.Soft(
    primary_hue="blue",
    secondary_hue="sky",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Poppins"), "ui-sans-serif", "system-ui", "sans-serif"],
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

"""