"""
OpenCV Tabanlı Doküman Görüntü İşleme Pipeline'ı (Computer Vision Module).

Bu modül, ham doküman/fiş görüntülerini LLM/VLM ve OCR sistemlerinin
daha yüksek doğrulukla okuyabileceği hale getirmek için klasik görüntü işleme
tekniklerini uygular:
1. Gri tonlama & CLAHE (Kontrast Sınırlı Adaptif Histogram Eşitleme)
2. Kenar koruyucu gürültü azaltma (Bilateral Filter / Gaussian Blur)
3. Otomatik eğrilik açısı hesaplama ve düzeltme (Deskewing)
4. Adaptif eşikleme (Adaptive Gaussian Thresholding)
5. Morfolojik işlemlerle metin bölgelerini (ROI / Bounding Box) tespit etme
6. Görüntü kalite metrikleri (Laplacian keskinlik skoru, kontrast, SNR tahmini)
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import cv2
import numpy as np


@dataclass
class ProcessingConfig:
    """Görüntü işleme pipeline parametreleri."""
    apply_clahe: bool = True
    clahe_clip_limit: float = 2.5
    denoise_strength: int = 9
    adaptive_block_size: int = 21
    adaptive_c: int = 10
    auto_deskew: bool = True
    min_box_area: int = 150


@dataclass
class BoundingBox:
    """Tespit edilen metin/içerik bloğu koordinatları."""
    x: int
    y: int
    w: int
    h: int
    area: int


@dataclass
class VisionPipelineResult:
    """Görüntü işleme pipeline çıktısı ve ara katman görselleri."""
    original_rgb: np.ndarray
    grayscale: np.ndarray
    enhanced_clahe: np.ndarray
    denoised: np.ndarray
    deskewed_rgb: np.ndarray
    binary_threshold: np.ndarray
    roi_overlay_rgb: np.ndarray
    detected_boxes: List[BoundingBox] = field(default_factory=list)
    skew_angle: float = 0.0
    metrics: Dict[str, float] = field(default_factory=dict)


class DocumentVisionPipeline:
    """Doküman ve fiş görüntüleri için uçtan uca OpenCV işleme sınıfı."""

    def __init__(self, config: ProcessingConfig | None = None) -> None:
        self.config = config or ProcessingConfig()

    @staticmethod
    def compute_image_metrics(gray_img: np.ndarray, enhanced_img: np.ndarray) -> Dict[str, float]:
        """
        Görüntü kalite metriklerini hesaplar:
        - Keskinlik (Laplacian Variance): Bulanıklık tespiti için kullanılır.
        - RMS Kontrast: Piksel yoğunluklarının standart sapması.
        - Parlaklık Ortalaması: 0-255 arası ortalama parlaklık.
        """
        sharpness_raw = float(cv2.Laplacian(gray_img, cv2.CV_64F).var())
        sharpness_enhanced = float(cv2.Laplacian(enhanced_img, cv2.CV_64F).var())
        contrast_raw = float(np.std(gray_img))
        contrast_enhanced = float(np.std(enhanced_img))
        brightness = float(np.mean(gray_img))

        return {
            "sharpness_raw": round(sharpness_raw, 2),
            "sharpness_enhanced": round(sharpness_enhanced, 2),
            "contrast_raw": round(contrast_raw, 2),
            "contrast_enhanced": round(contrast_enhanced, 2),
            "mean_brightness": round(brightness, 2),
        }

    @staticmethod
    def estimate_skew_angle(binary_inv: np.ndarray) -> float:
        """
        Probabilistic Hough Line Transform (cv2.HoughLinesP) ve morfolojik
        metin satırı birleştirme kullanarak dokümanın eğrilik açısını (derece)
        yüksek hassasiyetle tahmin eder.
        """
        img_h, img_w = binary_inv.shape[:2]
        margin_x, margin_y = int(img_w * 0.08), int(img_h * 0.06)
        cropped = binary_inv[margin_y : img_h - margin_y, margin_x : img_w - margin_x]

        # Metin karakterlerini yatay satırlar halinde birleştir
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3))
        connected = cv2.dilate(cropped, kernel, iterations=1)
        edges = cv2.Canny(connected, 50, 150, apertureSize=3)

        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180.0,
            threshold=60,
            minLineLength=int(cropped.shape[1] * 0.25),
            maxLineGap=20,
        )

        angles: List[float] = []
        if lines is not None:
            for x1, y1, x2, y2 in lines.reshape(-1, 4):
                if x2 == x1:
                    continue
                angle_deg = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
                if -30.0 <= angle_deg <= 30.0:
                    angles.append(angle_deg)

        if not angles:
            return 0.0

        median_angle = float(np.median(angles))
        return round(median_angle, 2) if abs(median_angle) >= 0.3 else 0.0

    @staticmethod
    def rotate_image(image: np.ndarray, angle: float, border_value: Tuple[int, ...] | int = 255) -> np.ndarray:
        """Görüntüyü verilen açı kadar merkez etrafında döndürür."""
        if abs(angle) < 0.4:
            return image.copy()
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(
            image,
            rot_mat,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=border_value,
        )

    def detect_text_regions(
        self, binary_threshold: np.ndarray, base_rgb: np.ndarray
    ) -> Tuple[np.ndarray, List[BoundingBox]]:
        """
        İkili (binary) görüntü üzerinde morfolojik genişletme (dilation) uygulayarak
        kelime/satır bazlı metin bölgelerini (ROI) tespit eder ve görselleştirir.
        """
        overlay = base_rgb.copy()
        binary_inv = cv2.bitwise_not(binary_threshold)
        img_h, img_w = binary_threshold.shape[:2]

        # Çok uzun yatay ayırıcı çizgileri ve dış çerçeveyi temizle
        horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (int(img_w * 0.45), 1))
        horiz_lines = cv2.morphologyEx(binary_inv, cv2.MORPH_OPEN, horiz_kernel)
        cleaned_inv = cv2.subtract(binary_inv, horiz_lines)

        # Yatayda kelimeleri birleştirmek için dikdörtgen yapısal eleman
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (16, 4))
        dilated = cv2.dilate(cleaned_inv, kernel, iterations=1)

        contours, _ = cv2.findContours(dilated, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        raw_boxes: List[BoundingBox] = []
        max_area = (img_h * img_w) * 0.18

        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            area = w * h
            aspect_ratio = w / float(max(h, 1))
            # Kenar çerçevelerini ve çok küçük/büyük gürültüleri filtrele
            if area < self.config.min_box_area or area > max_area:
                continue
            if h < 10 or h > img_h * 0.15 or aspect_ratio < 0.8:
                continue
            if x < 15 or y < 15 or (x + w) > (img_w - 15) or (y + h) > (img_h - 15):
                continue
            raw_boxes.append(BoundingBox(x=x, y=y, w=w, h=h, area=area))

        # İç içe geçen kutuları filtrele ve yukarıdan aşağıya sırala
        raw_boxes.sort(key=lambda b: b.area, reverse=True)
        boxes: List[BoundingBox] = []
        for candidate in raw_boxes:
            is_inside = False
            for kept in boxes:
                if (
                    candidate.x >= kept.x - 3
                    and candidate.y >= kept.y - 3
                    and (candidate.x + candidate.w) <= (kept.x + kept.w + 3)
                    and (candidate.y + candidate.h) <= (kept.y + kept.h + 3)
                ):
                    is_inside = True
                    break
            if not is_inside:
                boxes.append(candidate)

        boxes.sort(key=lambda b: (b.y // 18, b.x))

        for idx, box in enumerate(boxes):
            # Yeşil/Turkuaz kutu ve sıra numarası çizimi
            cv2.rectangle(overlay, (box.x, box.y), (box.x + box.w, box.y + box.h), (16, 185, 129), 2)
            cv2.putText(
                overlay,
                f"#{idx + 1}",
                (box.x, max(14, box.y - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (220, 38, 38),
                1,
                cv2.LINE_AA,
            )

        return overlay, boxes

    def process(self, image_rgb: np.ndarray) -> VisionPipelineResult:
        """
        RGB formatındaki numpy görüntüsünü alır ve tüm görüntü işleme
        adımlarını sırasıyla çalıştırarak sonuçları döndürür.
        """
        if image_rgb.ndim == 2:
            original_rgb = cv2.cvtColor(image_rgb, cv2.COLOR_GRAY2RGB)
        elif image_rgb.shape[2] == 4:
            original_rgb = cv2.cvtColor(image_rgb, cv2.COLOR_RGBA2RGB)
        else:
            original_rgb = image_rgb.copy()

        # 1. Gri Tonlama (Grayscale)
        gray = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2GRAY)

        # 2. CLAHE ile Lokal Kontrast İyileştirme
        if self.config.apply_clahe:
            clahe = cv2.createCLAHE(
                clipLimit=self.config.clahe_clip_limit,
                tileGridSize=(8, 8),
            )
            enhanced = clahe.apply(gray)
        else:
            enhanced = gray.copy()

        # 3. Kenar Koruyucu Gürültü Azaltma (Bilateral Filter)
        d = max(3, int(self.config.denoise_strength))
        denoised = cv2.bilateralFilter(enhanced, d=d, sigmaColor=55, sigmaSpace=55)

        # 4. Eğrilik Açısı Tahmini ve Deskewing
        block_size = self.config.adaptive_block_size
        if block_size % 2 == 0:
            block_size += 1
        block_size = max(3, block_size)

        prelim_thresh = cv2.adaptiveThreshold(
            denoised,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block_size,
            self.config.adaptive_c,
        )
        prelim_inv = cv2.bitwise_not(prelim_thresh)

        skew_angle = 0.0
        if self.config.auto_deskew:
            skew_angle = self.estimate_skew_angle(prelim_inv)

        if abs(skew_angle) >= 0.4:
            deskewed_rgb = self.rotate_image(original_rgb, skew_angle, border_value=(255, 255, 255))
            deskewed_denoised = self.rotate_image(denoised, skew_angle, border_value=255)
        else:
            deskewed_rgb = original_rgb.copy()
            deskewed_denoised = denoised.copy()

        # 5. Adaptif Eşikleme (Adaptive Gaussian Thresholding)
        binary_threshold = cv2.adaptiveThreshold(
            deskewed_denoised,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block_size,
            self.config.adaptive_c,
        )

        # 6. Metin Bölgelerini (ROI) Tespit Etme
        roi_overlay_rgb, detected_boxes = self.detect_text_regions(binary_threshold, deskewed_rgb)

        # 7. Görüntü Kalite Metrikleri
        metrics = self.compute_image_metrics(gray, deskewed_denoised)
        metrics["detected_text_blocks"] = float(len(detected_boxes))
        metrics["skew_angle_deg"] = skew_angle

        return VisionPipelineResult(
            original_rgb=original_rgb,
            grayscale=gray,
            enhanced_clahe=enhanced,
            denoised=denoised,
            deskewed_rgb=deskewed_rgb,
            binary_threshold=binary_threshold,
            roi_overlay_rgb=roi_overlay_rgb,
            detected_boxes=detected_boxes,
            skew_angle=skew_angle,
            metrics=metrics,
        )
