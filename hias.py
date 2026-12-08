"""Latar bawah laut: ilustrasi SVG buatan sendiri. Taruh latar.jpg berlisensi untuk menggantinya."""
import base64
from pathlib import Path


def _ikan(x, y, s, warna, arah=1):
    return (f'<g transform="translate({x} {y}) scale({s*arah} {s})">'
            f'<path d="M-35 0Q0-30 40 0Q0 30-35 0L-60-20V20Z" fill="{warna}"/>'
            '<path d="M-5-14Q5 0-5 14" stroke="#fff" stroke-width="6" fill="none"/>'
            '<circle cx="22" cy="-5" r="4" fill="#031A30"/></g>')


def _karang(x, warna, s=1):
    return (f'<g transform="translate({x} 900) scale({s})" stroke="{warna}" stroke-width="14" '
            'fill="none" stroke-linecap="round">'
            '<path d="M0 0V-130M0-50Q-45-65-45-120M0-80Q45-95 40-160M-45-90L-70-110"/></g>')


def _svg():
    isi = ('<defs><linearGradient id="a" x1="0" y1="0" x2="0" y2="1">'
           '<stop offset="0" stop-color="#1B8CC4"/><stop offset=".4" stop-color="#0A4A78"/>'
           '<stop offset="1" stop-color="#031A30"/></linearGradient></defs>'
           '<rect width="1600" height="900" fill="url(#a)"/>'
           '<path d="M760 0L420 900H560ZM800 0L760 900H880ZM850 0L1120 900H1260Z" fill="#fff" opacity=".06"/>')
    for f in [(140, 230, 1.1, "#FFB02E"), (260, 470, .7, "#4FC3F7"), (110, 650, .9, "#FF8A3D"),
              (1450, 200, 1.2, "#4FC3F7", -1), (1360, 480, .8, "#FFD15C", -1), (1500, 660, 1, "#FF8A3D", -1)]:
        isi += _ikan(*f)
    for x, y, r in [(80, 120, 8), (320, 300, 5), (200, 560, 11), (1300, 320, 7), (1520, 390, 12), (1240, 130, 4)]:
        isi += f'<circle cx="{x}" cy="{y}" r="{r}" fill="none" stroke="#BDE9FF" stroke-width="2" opacity=".7"/>'
    for x, w, s in [(60, "#E85D75", 1.3), (180, "#1FA68A", .9), (300, "#FF8A3D", .7),
                    (1300, "#1FA68A", .8), (1420, "#FF8A3D", 1), (1540, "#E85D75", 1.4)]:
        isi += _karang(x, w, s)
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 900">{isi}</svg>'


def latar_css():
    foto = Path(__file__).with_name("latar.jpg")
    data, jenis = (foto.read_bytes(), "jpeg") if foto.exists() else (_svg().encode(), "svg+xml")
    url = f"data:image/{jenis};base64,{base64.b64encode(data).decode()}"
    return ("<style>.stApp {background:#031A30 url('" + url + "') center/cover fixed;}"
            "[data-testid='stMainBlockContainer'] {background:rgba(3,26,48,.78); border-radius:28px;"
            "margin-top:3.5rem; margin-bottom:2rem; padding:2rem;}"
            "[data-testid='stHeader'] {background:transparent;}</style>")
