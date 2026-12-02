"""Page layout for the PeKa B40 frontend: left sidebar + content on the right."""

import gradio as gr

from ui.branding import LOGO_PATH
def build_demo(respond):
    with gr.Blocks(title="PeKa B40 Health Assistant") as demo:

        # ---------- LEFT: sidebar with tabs ----------
        with gr.Sidebar(position="left", open=True, width=260):
            home_btn = gr.Button("",icon=str(LOGO_PATH), elem_id="brand-btn")
            chat_btn = gr.Button("💬 Chat", elem_classes="nav-btn", variant="primary")
            about_btn = gr.Button("ℹ️ About PeKa B40", elem_classes="nav-btn")

        # ---------- RIGHT: content pages ----------
        with gr.Column(visible=True) as chat_page:
            gr.Markdown(
                "# PeKa B40 Health Assistant\n"
                "Find PeKa B40 panel clinics by name, town or state, with their "
                "address, phone number and map link. You can also ask about PeKa "
                "Sihat and Skim Perubatan MADANI: who can join, what is covered "
                "and how to apply."
            )
            gr.ChatInterface(
                fn=respond,
                textbox=gr.Textbox(
                    placeholder="Ask about PeKa B40 or panel clinics...",
                    container=False,
                    show_label=False,
                    submit_btn=True,
                    elem_id="chat-input",
                ),
)

        with gr.Column(visible=False) as about_page:
            gr.Markdown(
            "# About PeKa B40\n"
)


        # ---------- Tab switching ----------
        pages = [chat_page, about_page]
        nav_buttons = [chat_btn, about_btn]
        outputs = pages + nav_buttons

        def make_show(index):
            def show():
                page_updates = [gr.update(visible=(i == index)) for i in range(len(pages))]
                button_updates = [
                    gr.update(variant="primary" if i == index else "secondary")
                    for i in range(len(nav_buttons))
                ]
                return page_updates + button_updates
            return show

        home_btn.click(make_show(0), outputs=outputs)
        chat_btn.click(make_show(0), outputs=outputs)
        about_btn.click(make_show(1), outputs=outputs)

    return demo