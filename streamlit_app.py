import base64
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

import ikan_ukur as ik

st.set_page_config(page_title="UkurIkan", page_icon="🐟", layout="wide")
ASET = Path(__file__).with_name("assets")
HALAMAN = ["Beranda", "Ukur Ikan", "Cara Kerja", "Tentang"]


def cari(nama):
    for ext in ("png", "jpg", "jpeg"):
        f = ASET / f"{nama}.{ext}"
        if f.exists():
            return f
    return None


def pindah(h):
    st.session_state.halaman = h


latar = "linear-gradient(180deg,#1479B8,#062A4A 55%,#031A30)"
f = cari("latar")
if f:
    data = base64.b64encode(f.read_bytes()).decode()
    jenis = "png" if f.suffix == ".png" else "jpeg"
    latar = f"linear-gradient(rgba(3,26,48,.7),rgba(3,26,48,.9)),url(data:image/{jenis};base64,{data}) center/cover"

st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Baloo+2:wght@700&display=swap');
.stApp {{background:{latar}; background-attachment:fixed;}}
[data-testid='stHeader'] {{background:transparent;}}
h1,h2,h3 {{font-family:'Baloo 2',sans-serif !important;}}
.judul {{font:700 clamp(2.4rem,6vw,4.2rem)/1.1 'Baloo 2',sans-serif; margin:2rem 0 1rem;}}
.hasil {{background:#F4FBFF; color:#062A4A; border-radius:24px; padding:18px; text-align:center; margin:12px 0;}}
.hasil b {{font:700 4rem/1.1 'Baloo 2',sans-serif; display:block;}}
.kaki {{border-top:1px solid #3A6C92; margin-top:3rem; padding-top:1rem; text-align:center;}}
</style>""", unsafe_allow_html=True)

st.session_state.setdefault("halaman", HALAMAN[0])
for kolom, h in zip(st.columns(len(HALAMAN)), HALAMAN):
    kolom.button(h, key="nav_" + h, on_click=pindah, args=(h,), use_container_width=True,
                 type="primary" if st.session_state.halaman == h else "secondary")


def beranda():
    kiri, kanan = st.columns([3, 2])
    with kiri:
        st.markdown('<div class="judul">Ukur ikan tangkapan dari satu foto</div>', unsafe_allow_html=True)
        st.write("UkurIkan membaca penggaris, memisahkan ikan dari alas biru, lalu menghitung panjangnya dalam cm.")
        st.button("Mulai mengukur", type="primary", on_click=pindah, args=("Ukur Ikan",))
        st.button("Lihat cara kerjanya", on_click=pindah, args=("Cara Kerja",))
    with kanan:
        simbol = cari("simbol")
        if simbol:
            st.image(str(simbol))
        else:
            st.markdown('<div style="font-size:9rem;text-align:center">🐟</div>', unsafe_allow_html=True)
    st.subheader("Bagaimana aplikasi ini bekerja")
    langkah = [("📷 Foto", "Letakkan ikan dan penggaris di alas biru, lalu foto dari atas."),
               ("⬆️ Unggah", "Buka halaman Ukur Ikan dan unggah fotonya."),
               ("📏 Hasil", "Baca panjang ikan dalam cm dan periksa gambar deteksinya.")]
    for kolom, (j, t) in zip(st.columns(3), langkah):
        with kolom.container(border=True):
            st.markdown(f"### {j}")
            st.write(t)


def cara_kerja():
    st.header("Cara kerja")
    for j, t in [("1. Samakan ukuran", "Sisi terpanjang foto diubah menjadi 2576 piksel."),
                 ("2. Cari skala", "Tanda milimeter pada penggaris menentukan jumlah piksel per cm."),
                 ("3. Pisahkan ikan", "Warna alas biru dan area penggaris dibuang."),
                 ("4. Hitung panjang", "Panjang diukur sepanjang sumbu utama bentuk ikan, lalu dibagi skala.")]:
        with st.expander(j, expanded=True):
            st.write(t)
    st.button("Coba sekarang", type="primary", on_click=pindah, args=("Ukur Ikan",))


def tentang():
    st.header("Tentang")
    st.write("Proyek tugas pengolahan citra digital untuk mengukur panjang ikan hasil tangkapan.")
    st.subheader("Batasan")
    st.write("Ikan harus berada di alas biru dan tidak menyentuh tepi foto. Ikan yang menempel atau "
             "melengkung bisa terukur kurang tepat. Skala tetap hanya cocok jika jarak kamera sama.")


def ukur():
    st.header("Ukur ikan")
    mode = st.radio("📏 Cara menentukan skala",
                    ["Otomatis dari penggaris", "Skala tetap (tanpa penggaris)"])
    skala = None
    if mode.startswith("Skala"):
        skala = st.number_input("Piksel per cm", min_value=1.0, value=61.0, step=0.5,
                                help="Hanya akurat jika jarak kamera sama seperti saat kalibrasi.")

    berkas = st.file_uploader("📷 Unggah foto ikan di alas biru", type=["jpg", "jpeg", "png"])

    if berkas is None:
        st.info("Letakkan satu ikan di alas biru, jangan sampai menyentuh tepi foto, lalu unggah fotonya.")
        return

    im = cv2.imdecode(np.frombuffer(berkas.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        st.error("Foto tidak bisa dibaca. Coba file JPG atau PNG lain.")
        return
    im = ik.samakan_ukuran(im)

    with st.spinner("Mengukur ikan..."):
        hasil, info = ik.ukur_ikan(im, ppc=skala)

    if hasil is None:
        st.image(im, channels="BGR")
        if info is None and skala is None:
            st.error("Penggaris tidak terbaca. Foto ulang dengan penggaris terlihat utuh, atau pilih skala tetap.")
        else:
            st.error("Ikan tidak terdeteksi. Pastikan alas biru dan ikan tidak menyentuh tepi foto.")
        return

    st.markdown(f'<div class="hasil">Panjang total ikan<b>{hasil["panjang_cm"]:.1f} cm</b></div>',
                unsafe_allow_html=True)
    a, b = st.columns(2)
    a.metric("Lebar", f'{hasil["lebar_cm"]:.1f} cm')
    b.metric("Skala", f'{hasil["ppc"]:.1f} px/cm')
    st.image(ik.gambar_hasil(im, hasil, info), caption="Hijau: area ikan. Merah: garis panjang.")

{"Beranda": beranda, "Ukur Ikan": ukur, "Cara Kerja": cara_kerja, "Tentang": tentang}[st.session_state.halaman]()
st.markdown('<div class="kaki">🐟 UkurIkan. Pengukuran panjang ikan dari foto.</div>', unsafe_allow_html=True)
