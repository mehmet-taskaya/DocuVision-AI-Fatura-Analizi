"""
DocuVision AI Birim Testleri (Unittest & Pytest Uyumlu).

OpenCV görüntü işleme pipeline'ının, eğrilik düzeltmenin (deskewing),
metin bloğu (ROI) tespitinin ve LLM veri şemalarının doğruluğunu test eder.
"""

import unittest
import numpy as np
from src.sample_generator import generate_sample_receipt
from src.vision_pipeline import DocumentVisionPipeline, ProcessingConfig
from src.llm_analyzer import GeminiDocumentAnalyzer, DocumentAnalysisResult


class TestDocuVisionPipeline(unittest.TestCase):
    """Uçtan uca Görüntü İşleme ve LLM modülü birim testleri."""

    def test_sample_receipt_generation(self) -> None:
        """Sentetik fiş üreticisinin doğru boyut ve tipte RGB görüntü ürettiğini doğrular."""
        img = generate_sample_receipt(preset="cafe_receipt", skew_angle=-5.0, noise_level=8.0)
        self.assertIsInstance(img, np.ndarray)
        self.assertEqual(img.ndim, 3)
        self.assertEqual(img.shape, (860, 640, 3))
        self.assertEqual(img.dtype, np.uint8)

    def test_opencv_vision_pipeline_execution(self) -> None:
        """OpenCV pipeline'ının tüm ara katmanları, ROI kutularını ve metrikleri ürettiğini doğrular."""
        raw_img = generate_sample_receipt(preset="hardware_invoice", skew_angle=-6.0, noise_level=10.0)
        config = ProcessingConfig(apply_clahe=True, auto_deskew=True, min_box_area=120)
        pipeline = DocumentVisionPipeline(config=config)
        result = pipeline.process(raw_img)

        self.assertEqual(result.original_rgb.shape, raw_img.shape)
        self.assertEqual(result.grayscale.ndim, 2)
        self.assertEqual(result.binary_threshold.ndim, 2)
        self.assertGreater(len(result.detected_boxes), 10, "En az 10 metin bloğu (ROI) tespit edilmeli")
        self.assertIn("sharpness_enhanced", result.metrics)
        self.assertIn("contrast_enhanced", result.metrics)
        self.assertGreater(abs(result.skew_angle), 3.0, "Eğrilik açısı doğru tespit edilmeli")

    def test_llm_analyzer_structured_output_fallback(self) -> None:
        """API anahtarı olmadığında bile LLM analizörünün geçerli veri modeli döndürdüğünü doğrular."""
        raw_img = generate_sample_receipt(preset="cafe_receipt")
        pipeline = DocumentVisionPipeline()
        cv_res = pipeline.process(raw_img)

        analyzer = GeminiDocumentAnalyzer(api_key="")
        self.assertFalse(analyzer.is_configured)

        analysis = analyzer.analyze_document(
            processed_rgb=cv_res.deskewed_rgb,
            vision_metrics=cv_res.metrics,
            sample_preset_id="cafe_receipt",
        )
        self.assertIsInstance(analysis, DocumentAnalysisResult)
        self.assertEqual(analysis.total_amount, 1100.00)
        self.assertEqual(len(analysis.items), 4)

        answer = analyzer.ask_question(
            processed_rgb=cv_res.deskewed_rgb,
            analysis_result=analysis,
            user_question="En pahalı ürün hangisi?",
        )
        self.assertIn("San Sebastian Cheesecake", answer)


if __name__ == "__main__":
    unittest.main()
