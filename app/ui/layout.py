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
                        "PeKa B40 (Skim Peduli Kesihatan untuk Kumpulan B40) ialah satu inisiatif Kementerian Kesihatan Malaysia (KKM) yang diperkenalkan untuk meningkatkan akses golongan berpendapatan rendah (B40) kepada penjagaan kesihatan, terutamanya dari aspek pengesanan awal penyakit tidak berjangkit (NCD).\n\n"
            "**Kelayakan:**\n\n"
            " - Warganegara Malaysia\n"
            " - Berumur 40 tahun dan ke atas\n"
            " - Penerima Sumbangan Tunai Rahmah (STR) atau pasangan mereka\n"
            " - GOSG Infographic PeKa B40\n\n"

            "**Manfaat Skim PeKa B40**\n\n"

            "**Manfaat 1: Saringan kesihatan percuma**\n\n"
            "Saringan kesihatan percuma di klinik swasta berdaftar dengan PeKa B40 yang merangkumi:\n\n"
            " - Pengambilan sejarah kesihatan termasuk faktor risiko kesihatan\n"
            " - Saringan kesihatan mental\n"
            " - Pemeriksaan fizikal\n"
            " - Pemeriksaan klinikal payudara untuk penerima wanita, dan pemeriksaan klinikal prostat untuk penerima lelaki yang berisiko\n"
            " - Ujian darah dan ujian air kencing\n\n"

            "**Manfaat 2: Bantuan alat perubatan sehingga RM20,000**\n\n"
            "Manfaat ini melibatkan bantuan alat perubatan yang tidak diberikan subsidi oleh hospital KKM.\n\n"
            "Antara alat bantuan perubatan termasuk:\n\n"
            " - Stent untuk jantung\n"
            " - Alat sendi tiruan\n"
            " - Alat bantuan pendengaran\n"
            " - Perentak jantung\n"
            " - Prostesis dan implan untuk tulang belakang\n"
            " - Prostesis dan ortosis tulang anggota\n"
            " - Kanta mata intraokular\n"
            " - Alat terapi pernafasan dan oxygen concentrator\n"
            " - Bantuan sokongan nutrisi\n"
            " - Kerusi roda\n\n"

            "Saringan kesihatan (Manfaat 1) perlu dilakukan terlebih dahulu untuk mendapatkan manfaat ini.\n\n"

            "**Manfaat 3: Insentif melengkapkan rawatan kanser sebanyak RM1,000**\n\n"
            "Insentif ini diberikan kepada pesakit kanser dari kalangan B40 dan dipecahkan kepada dua kali pembayaran:\n\n"
            " - RM300 dibayar setelah penerima memulakan rawatan kanser\n"
            " - RM700 dibayar setelah melengkapkan rawatan kanser\n\n"

            "Pesakit perlu melengkapkan saringan kesihatan (Manfaat 1) terlebih dahulu dan kelayakan Manfaat 3 ini perlu disahkan doktor atau pakar perubatan KKM.\n\n"

            "**Manfaat 4: Insentif tambang pengangkutan**\n\n"
            "Penerima Manfaat 2 (bantuan alat perubatan) atau/dan Manfaat 3 (insentif melengkapkan rawatan kanser) sahaja akan mendapat manfaat tambang pengangkutan ini.\n\n"

            "Had maksimum bantuan yang boleh diterima:\n\n"
            " - RM500 untuk Semenanjung Malaysia\n"
            " - RM1,000 untuk Sabah/Sarawak/Labuan\n\n"

            "Jumlah insentif tambang tertakluk kepada jarak antara hospital dan rumah penerima dan pada kadar yang telah ditetapkan."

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