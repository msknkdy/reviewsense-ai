
"""
Frontend - reusable UI components for the ReviewSense AI page.
"""

import pandas as pd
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


def complaint_section(name: str, res: dict):
    """Complaint topics chart and example complaint sentences for one product."""
    st.markdown(f"**{name}** · {len(res['negative_reviews'])} olumsuz yorum")
    if not res["complaints"]:
        st.write("Belirgin bir şikâyet konusu bulunamadı.")
        return
    chart = pd.DataFrame(
        {"Şikâyet payı (%)": [c["pay"] * 100 for c in res["complaints"]]},
        index=[c["konu"] for c in res["complaints"]],
    )
    st.bar_chart(chart, horizontal=True, height=220)
    for c in res["complaints"][:3]:
        with st.expander(f"{c['konu']} ({c['adet']} şikâyet)"):
            for example in c["ornekler"]:
                st.write(f"• {example}")


def ratio_chart(name_a: str, res_a: dict, name_b: str, res_b: dict):
    """Bar chart of the overall positive review ratio of both products."""
    st.subheader("Olumlu yorum oranları")
    st.bar_chart(pd.DataFrame({"Olumlu oran (%)": [res_a["pos_ratio"] * 100, res_b["pos_ratio"] * 100]},
                              index=[name_a, name_b]))


def aspect_chart(name_a: str, res_a: dict, name_b: str, res_b: dict):
    """Grouped bar chart of the positive ratio per aspect."""
    st.subheader("Özellik bazında olumlu oran (%)")
    aspects = sorted(set(res_a["aspect_scores"]) | set(res_b["aspect_scores"]))
    if not aspects:
        st.write("Grafik için yeterli özellik bilgisi yok.")
        return
    chart = pd.DataFrame({
        name_a: [res_a["aspect_scores"].get(a, float("nan")) * 100 for a in aspects],
        name_b: [res_b["aspect_scores"].get(a, float("nan")) * 100 for a in aspects],
    }, index=aspects)
    st.bar_chart(chart, stack=False)
    st.caption("Yeterli sayıda (≥3) bahsedilmeyen özellikler gösterilmez.")
