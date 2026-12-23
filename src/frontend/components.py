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
        st.caption(f"{res['n']} reviews analyzed")
        st.markdown(f"<h2 style='color:{GREEN};margin:0'>{res['pos_ratio'] * 100:.0f}%</h2>",
                    unsafe_allow_html=True)
        st.caption("Positive review ratio")
        st.progress(res["pos_ratio"])
        st.markdown(f"<span style='color:{GREEN}'>**Pros**</span>", unsafe_allow_html=True)
        st.write(", ".join(res["advantages"]) or "No clear pros found")
        st.markdown(f"<span style='color:{RED}'>**Cons**</span>", unsafe_allow_html=True)
        st.write(", ".join(res["disadvantages"]) or "No clear cons found")


def comparison_report(text: str):
    """AI comparison report under the product cards."""
    st.subheader("✨ AI Comparison Report")
    st.write(text)


def complaint_section(name: str, res: dict):
    """Complaint topics chart and example complaint sentences for one product."""
    st.markdown(f"**{name}** · {len(res['negative_reviews'])} negative reviews")
    if not res["complaints"]:
        st.write("No clear complaint topic found.")
        return
    chart = pd.DataFrame(
        {"Share of complaints (%)": [c["pay"] * 100 for c in res["complaints"]]},
        index=[c["konu"] for c in res["complaints"]],
    )
    st.bar_chart(chart, horizontal=True, height=220)
    for c in res["complaints"][:3]:
        with st.expander(f"{c['konu']} ({c['adet']} complaints)"):
            for example in c["ornekler"]:
                st.write(f"• {example}")


def ratio_chart(name_a: str, res_a: dict, name_b: str, res_b: dict):
    """Bar chart of the overall positive review ratio of both products."""
    st.subheader("Positive review ratios")
    st.bar_chart(pd.DataFrame({"Positive ratio (%)": [res_a["pos_ratio"] * 100, res_b["pos_ratio"] * 100]},
                              index=[name_a, name_b]))


def aspect_chart(name_a: str, res_a: dict, name_b: str, res_b: dict):
    """Grouped bar chart of the positive ratio per aspect."""
    st.subheader("Positive ratio by aspect (%)")
    aspects = sorted(set(res_a["aspect_scores"]) | set(res_b["aspect_scores"]))
    if not aspects:
        st.write("Not enough aspect data for a chart.")
        return
    chart = pd.DataFrame({
        name_a: [res_a["aspect_scores"].get(a, float("nan")) * 100 for a in aspects],
        name_b: [res_b["aspect_scores"].get(a, float("nan")) * 100 for a in aspects],
    }, index=aspects)
    st.bar_chart(chart, stack=False)
    st.caption("Aspects mentioned fewer than 3 times are not shown.")
