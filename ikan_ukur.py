"""ikan_ukur.py - fungsi inti pengukuran panjang ikan dari foto (versi otomatis).

Alur:
 1. foto diperkecil ke ukuran acuan (sisi terpanjang 2576 px)
 2. cari penggaris otomatis (sumbu + skala dari tanda milimeter)
 3. segmentasi ikan (buang alas biru, penggaris, kain di luar nampan)
 4. skeleton + panjang total -> cm
Dipakai di notebook Colab dan di aplikasi (Gradio).
"""
import heapq
import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import map_coordinates
from skimage.morphology import skeletonize

REF = 2576  # sisi terpanjang foto setelah diperkecil


# ---------- 0. Baca & samakan ukuran foto ----------
def baca_foto(path):
    """Baca foto lalu perkecil supaya sisi terpanjang = 2576 px (konsisten untuk semua foto)."""
    im = cv2.imread(path)
    if im is None:
        raise FileNotFoundError(path)
    return samakan_ukuran(im)


def samakan_ukuran(im):
    h, w = im.shape[:2]
    s = REF / max(h, w)
    if abs(s - 1) < 0.01:
        return im
    return cv2.resize(im, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


# ---------- 1. Warna & area nampan ----------
def mask_latar_biru(im):
    """True di piksel alas biru."""
    H, S, V = cv2.split(cv2.cvtColor(im, cv2.COLOR_BGR2HSV))
    return (H > 90) & (H < 135) & (S > 150) & (V > 135)


def bukan_biru_bersih(im, buang_genangan=True):
    """Mask 'bukan biru' yang sudah dibersihkan: di luar nampan dibuang, (opsional) genangan putih dibuang."""
    h, w = im.shape[:2]
    biru = mask_latar_biru(im)
    nb = ~biru

    # (a) batasi ke kotak nampan = kotak semua area biru yang besar (kain gelap di tepi terbuang)
    b = cv2.morphologyEx(biru.astype(np.uint8), cv2.MORPH_OPEN, np.ones((31, 31), np.uint8))
    lab, k = ndi.label(b)
    if k > 0:
        ukuran = ndi.sum(b, lab, range(1, k + 1))
        besar = [i + 1 for i, u in enumerate(ukuran) if u >= 50000]
        if besar:
            ys, xs = np.nonzero(np.isin(lab, besar))
            x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
            luar = np.ones((h, w), bool)
            luar[y0:y1 + 1, x0:x1 + 1] = False
            nb[luar] = False

    if not buang_genangan:
        return nb

    # (b) buang genangan putih kebiruan yang kompak (bukan badan ikan yang memanjang)
    H, S, V = cv2.split(cv2.cvtColor(im, cv2.COLOR_BGR2HSV))
    pucat = ((H > 95) & (H < 140) & (S > 12) & (S <= 150) & (V >= 190)).astype(np.uint8)
    pucat = cv2.morphologyEx(pucat, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    lab, k = ndi.label(pucat)
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        bh, bw = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        luas = (lab[sl] == i).sum()
        if luas > 6000 and max(bh, bw) / max(1, min(bh, bw)) < 2.5 and luas / (bh * bw) > 0.45:
            nb[sl][lab[sl] == i] = False
    return nb


# ---------- 2. Penggaris: sumbu & skala ----------
def _puncak_kolom(g, y0, y1, prior=(45, 80)):
    seg = g[y0:y1, :].astype(np.float32)
    seg = seg - cv2.blur(seg, (1, 21))
    seg = cv2.blur(seg, (3, 1))
    N = seg.shape[0]
    F = np.abs(np.fft.rfft(seg * np.hanning(N)[:, None], n=N * 4, axis=0))
    fr = np.fft.rfftfreq(N * 4)
    per = 1 / fr[1:]
    idx = np.nonzero((per > prior[0] / 10) & (per < prior[1] / 10))[0] + 1
    sub = F[idx, :]
    return sub.max(0) / (np.median(sub, 0) + 1e-6)


def cari_sumbu_penggaris(im):
    """Cari sumbu penggaris dari pola tanda milimeter (periodik). Return dua titik pada sumbu."""
    h, w = im.shape[:2]
    land = w > h
    kerja = im.transpose(1, 0, 2) if land else im
    H, W = kerja.shape[:2]
    g = cv2.cvtColor(kerja, cv2.COLOR_BGR2GRAY)
    pts = []
    for y0 in range(250, H - 650, 300):
        r = cv2.blur(_puncak_kolom(g, y0, y0 + 400).reshape(1, -1), (1, 9)).ravel()
        x1 = int(np.argmax(r))
        r2 = r.copy()
        r2[max(0, x1 - 90):x1 + 90] = 0
        m = np.zeros_like(r2)
        m[max(0, x1 - 300):min(W, x1 + 300)] = r2[max(0, x1 - 300):min(W, x1 + 300)]
        x2 = int(np.argmax(m))
        pts.append((y0 + 200, (x1 + x2) / 2))
    pts = np.array(pts)
    terbaik = None
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            a = (pts[j, 1] - pts[i, 1]) / (pts[j, 0] - pts[i, 0])
            if abs(a) > 0.15:
                continue
            b = pts[i, 1] - a * pts[i, 0]
            inl = np.abs(pts[:, 1] - (a * pts[:, 0] + b)) < 25
            if terbaik is None or inl.sum() > terbaik[0]:
                terbaik = (inl.sum(), inl)
    inl = terbaik[1]
    a, b = np.polyfit(pts[inl, 0], pts[inl, 1], 1)
    ya, yb = 300, H - 400
    pa, pb = np.array([a * ya + b, ya]), np.array([a * yb + b, yb])
    if land:
        pa, pb = pa[::-1], pb[::-1]
    return pa, pb


def skala_dari_tanda(im, p_awal, p_akhir, prior=(40, 90), setengah=130):
    """Skala (px per cm) dari periode tanda milimeter di sepanjang penggaris."""
    p_awal, p_akhir = np.array(p_awal, float), np.array(p_akhir, float)
    d = p_akhir - p_awal
    L = np.linalg.norm(d)
    u = d / L
    n = np.array([-u[1], u[0]])
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    s = np.arange(0.08 * L, 0.92 * L, 1.0)
    t = np.arange(-setengah, setengah + 1, 1.0)
    S, T = np.meshgrid(s, t, indexing="ij")
    X = p_awal[0] + S * u[0] + T * n[0]
    Y = p_awal[1] + S * u[1] + T * n[1]
    patch = map_coordinates(g, [Y, X], order=1, mode="nearest")
    hasil = []
    for j in range(1, patch.shape[1] - 1):
        col = patch[:, j - 1:j + 2].mean(1)
        col = col - cv2.GaussianBlur(col.reshape(-1, 1), (1, 0), sigmaX=10).ravel()
        N = len(col)
        F = np.abs(np.fft.rfft(col * np.hanning(N), n=N * 8))
        fr = np.fft.rfftfreq(N * 8)
        idx = np.nonzero((1 / fr[1:] > prior[0] / 10) & (1 / fr[1:] < prior[1] / 10))[0] + 1
        k = idx[np.argmax(F[idx])]
        hasil.append((F[k] / (np.median(F[idx]) + 1e-6), 1 / fr[k]))
    hasil.sort(reverse=True)
    skala = float(np.median([x[1] for x in hasil[:15]])) * 10
    kekuatan = float(np.mean([x[0] for x in hasil[:15]]))
    return skala, kekuatan


def kalibrasi_otomatis(im, nb=None):
    """Temukan penggaris & skalanya. Return dict(p0, p1, u, ppc) atau None."""
    if nb is None:
        nb = bukan_biru_bersih(im)
    pa, pb = cari_sumbu_penggaris(im)
    L = np.linalg.norm(pb - pa)
    u = (pb - pa) / L
    s = np.arange(-300, L + 300, 1.0)
    X, Y = pa[0] + s * u[0], pa[1] + s * u[1]
    h, w = im.shape[:2]
    ok = (X >= 0) & (X < w) & (Y >= 0) & (Y < h)
    v = np.zeros(len(s), bool)
    v[ok] = nb[Y[ok].astype(int), X[ok].astype(int)]
    v = ndi.binary_closing(v, np.ones(15))
    lab, k = ndi.label(v)
    if k == 0:
        return None
    ukuran = ndi.sum(v, lab, range(1, k + 1))
    r = np.nonzero(lab == (np.argmax(ukuran) + 1))[0]
    q0, q1 = pa + u * s[r[0]], pa + u * s[r[-1]]
    ppc, kekuatan = skala_dari_tanda(im, q0, q1)
    # foto tanpa penggaris: pola tanda lemah (<12), dengan penggaris biasanya >17
    if kekuatan < 12 or not (20 <= (s[r[-1]] - s[r[0]]) / ppc <= 40):
        return None
    return dict(p0=q0, p1=q1, u=u, ppc=ppc, kekuatan=kekuatan,
                panjang_penggaris_cm=(s[r[-1]] - s[r[0]]) / ppc)


# ---------- 3. Segmentasi ikan ----------
def segmentasi_ikan(im, nb, p0=None, u=None, ppc=None, luas_min=60000):
    """Mask ikan. Kalau info penggaris ada (p0, u, ppc), area penggaris dibuang dulu."""
    h, w = im.shape[:2]
    fg = nb.astype(np.uint8)
    if p0 is not None:
        n = np.array([-u[1], u[0]])
        yy, xx = np.mgrid[0:h, 0:w]
        rel = np.stack([xx, yy], -1) - p0
        al, pp = rel @ u, rel @ n
        penggaris = (np.abs(pp) < ppc * 1.6 + 12) & (al > -ppc * 0.6) & (al < ppc * 34)
        fg[penggaris] = 0
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    lab, k = ndi.label(fg)
    n_vec = None if p0 is None else np.array([-u[1], u[0]])

    def dekat_penggaris(xs, ys):
        if p0 is None:
            return True
        P = np.stack([xs, ys], 1) - p0
        return np.abs(P @ n_vec).min() <= ppc * 6

    # (1) cara biasa: komponen besar, tidak menyentuh tepi foto, dekat penggaris
    terbaik = None
    for i in range(1, k + 1):
        ys, xs = np.nonzero(lab == i)
        if len(ys) < luas_min:
            continue
        if ys.min() <= 2 or xs.min() <= 2 or ys.max() >= h - 3 or xs.max() >= w - 3:
            continue
        if not dekat_penggaris(xs, ys):
            continue
        if terbaik is None or len(ys) > terbaik[1]:
            terbaik = (i, len(ys))
    if terbaik is not None:
        return ndi.binary_fill_holes(lab == terbaik[0]).astype(np.uint8)

    # (2) ikan menempel ikan lain / tepi: potong sambungan tipis dengan opening, ambil inti terdekat penggaris
    for r in (31, 45, 61):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r))
        inti_semua = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)
        lab2, k2 = ndi.label(inti_semua)
        kandidat = None
        for i in range(1, k2 + 1):
            ys, xs = np.nonzero(lab2 == i)
            if len(ys) < luas_min * 0.5:
                continue
            if ys.min() <= 2 or xs.min() <= 2 or ys.max() >= h - 3 or xs.max() >= w - 3:
                continue
            if not dekat_penggaris(xs, ys):
                continue
            if kandidat is None or len(ys) > kandidat[1]:
                kandidat = (i, len(ys))
        if kandidat is None:
            continue
        inti = (lab2 == kandidat[0]).astype(np.uint8)
        # kembalikan bagian tipis (sirip) di sekitar inti
        pulih = cv2.dilate(inti, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r + 90, r + 90))) & fg
        lab3, _ = ndi.label(pulih)
        ys, xs = np.nonzero(inti)
        mask = (lab3 == lab3[ys[len(ys) // 2], xs[len(ys) // 2]]).astype(np.uint8)
        ys, xs = np.nonzero(mask)
        if ys.min() > 2 and xs.min() > 2 and ys.max() < h - 3 and xs.max() < w - 3:
            return ndi.binary_fill_holes(mask).astype(np.uint8)
    return None


# ---------- 4. Skeleton & panjang ----------
def _jalur_terpanjang(sk):
    ys, xs = np.nonzero(sk)
    titik = set(zip(ys.tolist(), xs.tolist()))

    def tetangga(p):
        y, x = p
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if (dy or dx) and (y + dy, x + dx) in titik:
                    yield (y + dy, x + dx), (1.414 if dy and dx else 1.0)

    def dijkstra(s):
        d, prev, q = {s: 0}, {}, [(0, s)]
        while q:
            dd, u = heapq.heappop(q)
            if dd > d[u]:
                continue
            for v, wgt in tetangga(u):
                if dd + wgt < d.get(v, 1e18):
                    d[v] = dd + wgt
                    prev[v] = u
                    heapq.heappush(q, (dd + wgt, v))
        return d, prev

    d, _ = dijkstra(next(iter(titik)))
    a = max(d, key=d.get)
    d, prev = dijkstra(a)
    b = max(d, key=d.get)
    jalur = [b]
    while jalur[-1] != a:
        jalur.append(prev[jalur[-1]])
    return d[b], jalur


def ukur_dari_mask(mask, ppc):
    ys, xs = np.nonzero(mask)
    pts = np.stack([xs, ys], 1).astype(float)
    mu = pts.mean(0)
    _, vek = np.linalg.eigh(np.cov((pts - mu).T))
    sumbu = vek[:, -1]
    proj = (pts - mu) @ sumbu
    sk = skeletonize(mask > 0)
    pj_skel, jalur = _jalur_terpanjang(sk)
    return dict(
        mask=mask, ppc=ppc,
        panjang_cm=(proj.max() - proj.min()) / ppc,
        lebar_cm=np.ptp((pts - mu) @ vek[:, 0]) / ppc,
        panjang_skeleton_cm=pj_skel / ppc,
        ujung_a=mu + sumbu * proj.min(), ujung_b=mu + sumbu * proj.max(),
        jalur_skeleton=jalur)


def ukur_ikan(im, ppc=None):
    """Ukur ikan pada foto (sudah disamakan ukurannya).

    ppc=None  -> skala dihitung otomatis dari penggaris di foto.
    ppc=angka -> pakai skala tetap (foto tanpa penggaris). Kalau ada penggaris di foto,
                 penggaris tetap dideteksi supaya tidak mengganggu mask.
    Return (hasil, info_penggaris); hasil=None kalau ikan tidak ketemu.
    """
    nb_kalib = bukan_biru_bersih(im, buang_genangan=False)   # untuk cari penggaris
    nb = bukan_biru_bersih(im, buang_genangan=True)          # untuk segmentasi ikan
    info = None
    try:
        info = kalibrasi_otomatis(im, nb_kalib)
    except Exception:
        info = None
    if info is not None and ppc is None:
        ppc_pakai = info["ppc"]
    else:
        ppc_pakai = ppc
    if ppc_pakai is None:
        return None, info
    if info is not None:
        mask = segmentasi_ikan(im, nb, info["p0"], info["u"], info["ppc"])
    else:
        mask = segmentasi_ikan(im, nb)
    if mask is None:
        return None, info
    return ukur_dari_mask(mask, ppc_pakai), info


def gambar_hasil(im, hasil, info=None):
    vis = im.copy()
    m = hasil["mask"] > 0
    vis[m] = (0.5 * vis[m] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
    cv2.line(vis, tuple(int(v) for v in hasil["ujung_a"]), tuple(int(v) for v in hasil["ujung_b"]), (0, 0, 255), 6)
    if info is not None:
        cv2.line(vis, tuple(int(v) for v in info["p0"]), tuple(int(v) for v in info["p1"]), (255, 0, 255), 5)
    return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
