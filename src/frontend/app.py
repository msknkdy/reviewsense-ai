
"""
ReviewSense AI - Streamlit app (frontend).
Run from the project root:  streamlit run src/frontend/app.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]   # project root
sys.path.insert(0, str(ROOT / "src"))        # make core/, backend/ and frontend/ importable

import streamlit as st  # noqa: E402

from backend.model_service import ModelNotFoundError, load_classifier  # noqa: E402
from backend.review_service import (  # noqa: E402
    InvalidReviewFileError, compare_products, list_products, load_reviews)
from frontend import components as ui  # noqa: E402

MODEL_DIR = ROOT / "reviewsense-model"
SAMPLE_CSV = ROOT / "data" / "ornek_yorumlar.csv"

st.set_page_config(page_title="ReviewSense AI", page_icon="🛍️", layout="centered")
st.title("🛍️ ReviewSense AI")
st.caption("AI-Powered Shopping Assistant")


@st.cache_resource
def get_classifier():
    return load_classifier(MODEL_DIR)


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

# --------- Analysis ---------
try:
    classify = get_classifier()
except ModelNotFoundError:
    st.error("Model bulunamadı. Önce src/core/train.py ile modeli eğitin ve "
             "reviewsense-model klasörünü proje kök klasörüne koyun.")
    st.stop()

with st.spinner("Yorumlar analiz ediliyor..."):
    result = compare_products(df, name_a, name_b, classify)
res_a, res_b = result["a"], result["b"]

# --------- Product cards and report ---------
st.divider()
for col, name, res in zip(st.columns(2), [name_a, name_b], [res_a, res_b]):
    with col:
        ui.product_card(name, res)
ui.comparison_report(result["report"])

# --------- Complaint analysis ---------
st.divider()
st.subheader("🔍 Şikâyet Analizi")
for col, name, res in zip(st.columns(2), [name_a, name_b], [res_a, res_b]):
    with col:
        ui.complaint_section(name, res)

# --------- Comparison charts ---------
st.divider()
ui.ratio_chart(name_a, res_a, name_b, res_b)
ui.aspect_chart(name_a, res_a, name_b, res_b)
