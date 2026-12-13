
"""
Frontend - reusable UI components for the ReviewSense AI page.
"""

import streamlit as st

GREEN = "#2e7d32"
RED = "#c62828"


def product_card(name: str, res: dict):
    """Card with the positive review ratio, pros and cons of one product."""
    with st.container(border=True):
        st.subheader(name)
        st.caption(f"{res['n']} yorum analiz edildi")
        st.markdown(f"<h2 style='color:{GREEN};margin:0'>%{res['pos_ratio'] * 100:.0f}</h2>",
                    unsafe_allow_html=True)
        st.caption("Olumlu yorum oranı")
        st.progress(res["pos_ratio"])
        st.markdown(f"<span style='color:{GREEN}'>**Avantajları**</span>", unsafe_allow_html=True)
        st.write(", ".join(res["advantages"]) or "Belirgin avantaj bulunamadı")
        st.markdown(f"<span style='color:{RED}'>**Dezavantajları**</span>", unsafe_allow_html=True)
        st.write(", ".join(res["disadvantages"]) or "Belirgin dezavantaj bulunamadı")


def comparison_report(text: str):
    """AI comparison report under the product cards."""
    st.subheader("✨ AI Karşılaştırma Raporu")
    st.write(text)
