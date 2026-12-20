
"""
ReviewSense AI - Streamlit app (frontend).
Run from the project root:  streamlit run src/frontend/app.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]   # project root
sys.path.insert(0, str(ROOT / "src"))        # make core/, backend/ and frontend/ importable

import streamlit as st  # noqa: E402

from backend.review_service import InvalidReviewFileError, list_products, load_reviews  # noqa: E402

SAMPLE_CSV = ROOT / "data" / "ornek_yorumlar.csv"

st.set_page_config(page_title="ReviewSense AI", page_icon="🛍️", layout="centered")
st.title("🛍️ ReviewSense AI")
st.caption("AI-Powered Shopping Assistant")


# --------- Data input ---------
st.sidebar.header("Yorumlar")
uploaded = st.sidebar.file_uploader("CSV yükle (sütunlar: urun, yorum)", type="csv")
try:
    df = load_reviews(uploaded if uploaded else SAMPLE_CSV)
except InvalidReviewFileError as e:
    st.error(f"CSV dosyası okunamadı. Dosyada 'urun' ve 'yorum' sütunları olmalı. ({e})")
    st.stop()
if not uploaded:
    st.sidebar.info("Örnek veri kullanılıyor.")

products = list_products(df)
if len(products) < 2:
    st.error("Karşılaştırma için CSV'de en az 2 farklı ürün olmalı.")
    st.stop()

col_a, col_b = st.columns(2)
name_a = col_a.selectbox("1. ürün", products, index=0)
name_b = col_b.selectbox("2. ürün", products, index=1)
if name_a == name_b:
    st.warning("Karşılaştırma için iki farklı ürün seçin.")
    st.stop()
