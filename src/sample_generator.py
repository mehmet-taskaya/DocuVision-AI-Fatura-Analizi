"""
Sentetik ve Bozulmuş (Gürültülü / Eğik / Gölgeli) Fiş & Fatura Görüntü Üreticisi.

Bu modül, OpenCV görüntü işleme pipeline'ının (Deskewing, CLAHE, Bilateral Denoising,
Adaptive Thresholding ve ROI tespiti) yeteneklerini canlı olarak test etmek için
kontrollü bozulmalara sahip örnek doküman görüntüleri üretir.
"""

from typing import List, Tuple
import cv2
import numpy as np


def _add_realistic_degradation(
    canvas_rgb: np.ndarray,
    skew_angle: float = -5.5,
    noise_sigma: float = 12.0,
    add_shadow: bool = True,
) -> np.ndarray:
    """
    Temiz doküman görüntüsüne gerçekçi kamera çekimi bozulmaları ekler:
    1. Aydınlatma gradyanı / gölge efekti (CLAHE ve Adaptive Threshold'u test etmek için)
    2. Kamera açısı eğriliği / rotasyon (Deskewing algoritmasını test etmek için)
    3. Sensör gürültüsü / Gaussian Noise (Bilateral filtreyi test etmek için)
    """
    img = canvas_rgb.astype(np.float32)
    h, w = img.shape[:2]

    # 1. Eğik aydınlatma / gölge gradyanı
    if add_shadow:
        x_grid, y_grid = np.meshgrid(np.linspace(0.78, 1.04, w), np.linspace(0.82, 1.02, h))
        illumination = (x_grid * y_grid)[..., np.newaxis]
        img = np.clip(img * illumination, 0, 255)

    # 2. Rotasyon / Eğrilik (Skew)
    if abs(skew_angle) > 0.1:
        center = (w // 2, h // 2)
        rot_mat = cv2.getRotationMatrix2D(center, skew_angle, 1.0)
        img = cv2.warpAffine(
            img.astype(np.uint8),
            rot_mat,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(238, 236, 230),
        ).astype(np.float32)

    # 3. Gauss Sensör Gürültüsü
    if noise_sigma > 0:
        rng = np.random.default_rng(42)
        noise = rng.normal(0, noise_sigma, img.shape).astype(np.float32)
        img = np.clip(img + noise, 0, 255)

    return img.astype(np.uint8)


def generate_sample_receipt(
    preset: str = "cafe_receipt",
    skew_angle: float = -5.5,
    noise_level: float = 10.0,
    add_shadow: bool = True,
) -> np.ndarray:
    """
    Seçilen şablona göre (`cafe_receipt` veya `hardware_invoice`) sentetik
    doküman görüntüsü (RGB numpy array) üretir.
    """
    width, height = 640, 860
    # Hafif kırık beyaz termal kağıt tonu
    canvas = np.full((height, width, 3), (247, 245, 240), dtype=np.uint8)

    font = cv2.FONT_HERSHEY_SIMPLEX
    dark = (28, 28, 32)
    muted = (85, 85, 95)

    if preset == "hardware_invoice":
        title = "TEKNOHUB BILISIM & ELEKTRONIK"
        subtitle = "E-ARSIV FATURA / AR-GE DONANIM"
        meta_lines = [
            "Tarih: 30.11.2026   Saat: 14:45",
            "Fatura No: THB-2026-009841",
            "Musteri: AI & Vision Hackathon Ekibi",
        ]
        items: List[Tuple[str, str, str]] = [
            ("Raspberry Pi 5 8GB Board", "2 x 3450.00", "6900.00 TL"),
            ("IMX219 8MP Kamera Modulu", "2 x  850.00", "1700.00 TL"),
            ("64GB Industrial MicroSD", "2 x  450.00", " 900.00 TL"),
            ("USB-C 27W Guc Adaptoru", "2 x  550.00", "1100.00 TL"),
        ]
        subtotal_str = "ARA TOPLAM :    8833.33 TL"
        tax_str = "KDV (%20)  :    1766.67 TL"
        total_str = "GENEL TOPLAM:  10600.00 TL"
        payment_str = "ODEME: KURUMSAL KREDI KARTI"
    else:
        title = "GREENROAST COFFEE & BAKERY"
        subtitle = "PERAKENDE SATIS FISI"
        meta_lines = [
            "Tarih: 30.11.2026   Saat: 11:20",
            "Fis No: #0482   Kasa: POS-02",
            "Adres: Teknopark Bulvari No:14",
        ]
        items = [
            ("Filtre Kahve (Large)", "3 x  95.00", " 285.00 TL"),
            ("Avokadolu Kruvasan", "2 x 165.00", " 330.00 TL"),
            ("San Sebastian Cheesecake", "2 x 190.00", " 380.00 TL"),
            ("Dogal Maden Suyu", "3 x  35.00", " 105.00 TL"),
        ]
        subtotal_str = "ARA TOPLAM :    1000.00 TL"
        tax_str = "KDV (%10)  :     100.00 TL"
        total_str = "GENEL TOPLAM:   1100.00 TL"
        payment_str = "ODEME: KREDI KARTI (TEMASSIZ)"

    # Çerçeve
    cv2.rectangle(canvas, (35, 35), (width - 35, height - 35), (200, 198, 190), 2)

    # Başlık
    cv2.putText(canvas, title, (75, 95), font, 0.85, dark, 2, cv2.LINE_AA)
    cv2.putText(canvas, subtitle, (150, 130), font, 0.58, muted, 1, cv2.LINE_AA)
    cv2.line(canvas, (65, 152), (width - 65, 152), muted, 1)

    # Meta bilgiler
    y = 190
    for line in meta_lines:
        cv2.putText(canvas, line, (70, y), font, 0.54, dark, 1, cv2.LINE_AA)
        y += 32

    cv2.line(canvas, (65, y), (width - 65, y), muted, 1)
    y += 38

    # Tablo Başlığı
    cv2.putText(canvas, "URUN / KALEM", (70, y), font, 0.55, dark, 2, cv2.LINE_AA)
    cv2.putText(canvas, "TUTAR", (width - 175, y), font, 0.55, dark, 2, cv2.LINE_AA)
    y += 20
    cv2.line(canvas, (65, y), (width - 65, y), muted, 1)
    y += 38

    # Ürün Kalemleri
    for name, qty_price, total in items:
        cv2.putText(canvas, name, (70, y), font, 0.56, dark, 1, cv2.LINE_AA)
        cv2.putText(canvas, total, (width - 190, y), font, 0.56, dark, 2, cv2.LINE_AA)
        y += 26
        cv2.putText(canvas, f"   ({qty_price})", (70, y), font, 0.48, muted, 1, cv2.LINE_AA)
        y += 38

    cv2.line(canvas, (65, y), (width - 65, y), dark, 2)
    y += 42

    # Toplamlar
    cv2.putText(canvas, subtotal_str, (190, y), font, 0.60, dark, 1, cv2.LINE_AA)
    y += 34
    cv2.putText(canvas, tax_str, (190, y), font, 0.60, dark, 1, cv2.LINE_AA)
    y += 40
    cv2.putText(canvas, total_str, (165, y), font, 0.72, dark, 2, cv2.LINE_AA)
    y += 45

    cv2.line(canvas, (65, y), (width - 65, y), muted, 1)
    y += 36
    cv2.putText(canvas, payment_str, (70, y), font, 0.55, dark, 1, cv2.LINE_AA)
    y += 40
    cv2.putText(canvas, "MALI DEGERI YOKTUR - DEMO DOKUMANI", (115, y), font, 0.50, muted, 1, cv2.LINE_AA)

    return _add_realistic_degradation(
        canvas,
        skew_angle=skew_angle,
        noise_sigma=noise_level,
        add_shadow=add_shadow,
    )
