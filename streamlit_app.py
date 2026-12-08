import cv2
import numpy as np
import streamlit as st

import ikan_ukur as ik
from hias import latar_css

st.set_page_config(page_title="UkurIkan", page_icon="🐟", layout="centered")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Baloo+2:wght@700&family=Nunito+Sans:wght@400;700&display=swap');
.stApp {background: linear-gradient(180deg,#1479B8 0%,#0A4A78 30%,#062A4A 65%,#031A30 100%) fixed;}
.stApp p, .stApp label {font-family:'Nunito Sans',sans-serif;}
.hero {text-align:center; padding:8px 0 4px;}
.hero h1 {font-family:'Baloo 2',sans-serif; font-size:3.2rem; color:#fff; margin:0; padding:0;}
.ruler {height:22px; margin:6px 0 18px; border-top:3px solid #FFB02E;
  background:repeating-linear-gradient(90deg,#FFB02E 0 2px,transparent 2px 50px) 0 0/100% 18px no-repeat,
             repeating-linear-gradient(90deg,#9FD8FF 0 1px,transparent 1px 10px) 0 0/100% 9px no-repeat;}
.hasil {background:#F4FBFF; color:#062A4A; border-radius:24px; padding:18px; text-align:center; margin:12px 0;}
.hasil b {font-family:'Baloo 2',sans-serif; font-size:4rem; line-height:1.1; display:block;}
</style>
<div class="hero"><h1>🐟 UkurIkan</h1>
<p>Ukur panjang ikan hasil tangkapan dari foto, dalam sentimeter.</p></div>
<div class="ruler"></div>
""", unsafe_allow_html=True)

st.markdown(latar_css(), unsafe_allow_html=True)

mode = st.radio("📏 Cara menentukan skala",
                ["Otomatis dari penggaris", "Skala tetap (tanpa penggaris)"])
skala = None
if mode.startswith("Skala"):
    skala = st.number_input("Piksel per cm", min_value=1.0, value=61.0, step=0.5,
                            help="Hanya akurat jika jarak kamera sama seperti saat kalibrasi.")

berkas = st.file_uploader("📷 Unggah foto ikan di alas biru", type=["jpg", "jpeg", "png"])

if berkas is None:
    st.info("Letakkan satu ikan di alas biru, jangan sampai menyentuh tepi foto, lalu unggah fotonya.")
    st.stop()

im = cv2.imdecode(np.frombuffer(berkas.getvalue(), np.uint8), cv2.IMREAD_COLOR)
if im is None:
    st.error("Foto tidak bisa dibaca. Coba file JPG atau PNG lain.")
    st.stop()
im = ik.samakan_ukuran(im)

with st.spinner("Mengukur ikan..."):
    hasil, info = ik.ukur_ikan(im, ppc=skala)

if hasil is None:
    st.image(im, channels="BGR")
    if info is None and skala is None:
        st.error("Penggaris tidak terbaca. Foto ulang dengan penggaris terlihat utuh, atau pilih skala tetap.")
    else:
        st.error("Ikan tidak terdeteksi. Pastikan alas biru dan ikan tidak menyentuh tepi foto.")
    st.stop()

st.markdown(f'<div class="hasil">Panjang total ikan<b>{hasil["panjang_cm"]:.1f} cm</b></div>',
            unsafe_allow_html=True)
a, b = st.columns(2)
a.metric("Lebar", f'{hasil["lebar_cm"]:.1f} cm')
b.metric("Skala", f'{hasil["ppc"]:.1f} px/cm')
st.image(ik.gambar_hasil(im, hasil, info), caption="Hijau: area ikan. Merah: garis panjang.")
