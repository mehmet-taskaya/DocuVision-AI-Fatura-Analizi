"""
Komut Satırı (CLI) Demo ve Görsel Çıktı Üretici.

Bu script, sentetik eğik/gürültülü bir fiş üretir, OpenCV pipeline'ından geçirir,
4 aşamalı karşılaştırma görselini `assets/pipeline_showcase.png` olarak kaydeder ve
Gemini LLM (veya Demo Modu) yapılandırılmış JSON çıktısını ekrana basar.
"""

from pathlib import Path
import cv2
import numpy as np

from src.sample_generator import generate_sample_receipt
from src.vision_pipeline import DocumentVisionPipeline, ProcessingConfig
from src.llm_analyzer import GeminiDocumentAnalyzer


def build_showcase_banner() -> None:
    assets_dir = Path("assets")
    assets_dir.mkdir(exist_ok=True)

    print("[1/4] Sentetik eğik ve gürültülü test fişi üretiliyor...")
    raw_rgb = generate_sample_receipt(
        preset="hardware_invoice",
        skew_angle=-6.5,
        noise_level=11.0,
        add_shadow=True,
    )

    print("[2/4] OpenCV Görüntü İşleme Pipeline'ı çalıştırılıyor...")
    pipeline = DocumentVisionPipeline(
        ProcessingConfig(
            apply_clahe=True,
            clahe_clip_limit=2.5,
            denoise_strength=9,
            auto_deskew=True,
            min_box_area=140,
        )
    )
    res = pipeline.process(raw_rgb)
    print(f"      -> Tespit edilen eğrilik açısı: {res.skew_angle}°")
    print(f"      -> Tespit edilen metin bloğu (ROI) sayısı: {len(res.detected_boxes)}")
    print(f"      -> Keskinlik (Ham -> İşlenmiş): {res.metrics['sharpness_raw']} -> {res.metrics['sharpness_enhanced']}")

    # 4 aşamayı yan yana tek bir vitrin görselinde birleştir
    binary_rgb = cv2.cvtColor(res.binary_threshold, cv2.COLOR_GRAY2RGB)
    panels = [
        ("1. Raw (Skewed & Noisy)", res.original_rgb),
        ("2. CLAHE + Deskewed", res.deskewed_rgb),
        ("3. Adaptive Threshold", binary_rgb),
        (f"4. ROI Detection ({len(res.detected_boxes)} Boxes)", res.roi_overlay_rgb),
    ]

    labeled_panels = []
    for title, img in panels:
        panel = img.copy()
        # Üst başlık şeridi
        header = np.full((48, panel.shape[1], 3), (24, 24, 27), dtype=np.uint8)
        cv2.putText(
            header,
            title,
            (18, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        combined = np.vstack([header, panel])
        labeled_panels.append(combined)

    showcase_rgb = np.hstack(labeled_panels)
    # Küçültülmüş yüksek kaliteli banner kaydet
    scale = 0.55
    resized_rgb = cv2.resize(
        showcase_rgb,
        (int(showcase_rgb.shape[1] * scale), int(showcase_rgb.shape[0] * scale)),
        interpolation=cv2.INTER_AREA,
    )
    showcase_bgr = cv2.cvtColor(resized_rgb, cv2.COLOR_RGB2BGR)
    out_path = assets_dir / "pipeline_showcase.png"
    cv2.imwrite(str(out_path), showcase_bgr)
    print(f"[3/4] Görsel pipeline vitrin dosyası kaydedildi: {out_path}")

    print("[4/4] LLM Yapılandırılmış Veri Çıkarımı (Structured JSON) çalıştırılıyor...")
    analyzer = GeminiDocumentAnalyzer()
    analysis = analyzer.analyze_document(
        processed_rgb=res.deskewed_rgb,
        vision_metrics=res.metrics,
        sample_preset_id="hardware_invoice",
    )
    print("\n--- ÇIKARILAN YAPILANDIRILMIŞ JSON VERİSİ ---")
    print(analysis.model_dump_json(indent=2))


if __name__ == "__main__":
    build_showcase_banner()
