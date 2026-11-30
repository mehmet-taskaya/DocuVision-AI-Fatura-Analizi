"""
Google Gemini Multimodal LLM / VLM Doküman Analiz ve Soru-Cevap Modülü.
"""

import json
import os
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional
import numpy as np
from PIL import Image


@dataclass
class ReceiptItem:
    """Fiş veya faturadaki tek bir ürün/hizmet satırı."""
    name: str
    unit_price: float
    total_price: float
    quantity: float = 1.0
    category: str = "Genel"


@dataclass
class DocumentAnalysisResult:
    """LLM tarafından dokümandan çıkarılan yapılandırılmış veri şeması."""
    merchant_name: str
    document_type: str
    date: str
    subtotal: float
    tax_amount: float
    total_amount: float
    expense_category: str
    confidence_score: float
    executive_summary: str
    time: Optional[str] = None
    currency: str = "TRY"
    items: List[ReceiptItem] = field(default_factory=list)
    payment_method: str = "Belirtilmemiş"
    anomaly_notes: List[str] = field(default_factory=list)

    def model_dump(self) -> Dict[str, Any]:
        return asdict(self)

    def model_dump_json(self, indent: int = 2) -> str:
        return json.dumps(asdict(self), indent=indent, ensure_ascii=False)

    @classmethod
    def model_validate(cls, data: Dict[str, Any]) -> "DocumentAnalysisResult":
        raw_items = data.get("items", [])
        parsed_items = [
            ReceiptItem(
                name=str(item.get("name", "Ürün")),
                quantity=float(item.get("quantity", 1.0) or 1.0),
                unit_price=float(item.get("unit_price", 0.0) or 0.0),
                total_price=float(item.get("total_price", 0.0) or 0.0),
                category=str(item.get("category", "Genel")),
            )
            for item in raw_items
            if isinstance(item, dict)
        ]
        return cls(
            merchant_name=str(data.get("merchant_name", "Bilinmeyen İşletme")),
            document_type=str(data.get("document_type", "Fiş / Fatura")),
            date=str(data.get("date", "Belirtilmemiş")),
            time=data.get("time"),
            currency=str(data.get("currency", "TRY")),
            items=parsed_items,
            subtotal=float(data.get("subtotal", 0.0) or 0.0),
            tax_amount=float(data.get("tax_amount", 0.0) or 0.0),
            total_amount=float(data.get("total_amount", 0.0) or 0.0),
            payment_method=str(data.get("payment_method", "Belirtilmemiş")),
            expense_category=str(data.get("expense_category", "Genel")),
            confidence_score=float(data.get("confidence_score", 0.95) or 0.95),
            anomaly_notes=[str(x) for x in data.get("anomaly_notes", [])],
            executive_summary=str(data.get("executive_summary", "")),
        )


def _extract_json_dict(raw_text: str) -> Dict[str, Any]:
    """Model yanıtından (markdown ```json ... ``` bloğu dahil) güvenli JSON sözlüğü çıkarır."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


class GeminiDocumentAnalyzer:
    """Google Gemini API tabanlı Multimodal Doküman Analizörü."""

    def __init__(self, api_key: Optional[str] = None, model_name: Optional[str] = None) -> None:
        self.api_key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
        if self.api_key == "your_gemini_api_key_here":
            self.api_key = ""
        self.model_name = model_name or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key and len(self.api_key) > 10)

    def _create_client(self):
        """v1beta API sürümü ile Gemini istemcisi oluşturur."""
        from google import genai
        return genai.Client(
            api_key=self.api_key,
            http_options={"api_version": "v1beta"},
        )

    def analyze_document(
        self,
        processed_rgb: np.ndarray,
        vision_metrics: Optional[Dict[str, float]] = None,
        sample_preset_id: Optional[str] = None,
    ) -> DocumentAnalysisResult:
        """
        İşlenmiş doküman görüntüsünü Gemini VLM ile analiz eder ve
        `DocumentAnalysisResult` döndürür.
        """
        if not self.is_configured:
            return self._get_demo_analysis(vision_metrics=vision_metrics, preset_id=sample_preset_id)

        client = self._create_client()
        pil_image = Image.fromarray(processed_rgb)

        prompt = (
            "Verilen fiş veya fatura görüntüsünü incele ve SADECE geçerli bir JSON objesi döndür. "
            "JSON formatı tam olarak şu alanları içermelidir:\n"
            "{\n"
            '  "merchant_name": "Mağaza veya kurum adı",\n'
            '  "document_type": "Fiş veya Fatura türü",\n'
            '  "date": "Tarih",\n'
            '  "time": "Saat",\n'
            '  "currency": "TRY",\n'
            '  "items": [\n'
            '    {"name": "Ürün adı", "quantity": 1, "unit_price": 100.0, "total_price": 100.0, "category": "Kategori"}\n'
            "  ],\n"
            '  "subtotal": 100.0,\n'
            '  "tax_amount": 10.0,\n'
            '  "total_amount": 110.0,\n'
            '  "payment_method": "Ödeme yöntemi",\n'
            '  "expense_category": "Ana harcama kategorisi (Yeme-İçme, Donanım, Market vb.)",\n'
            '  "confidence_score": 0.95,\n'
            '  "anomaly_notes": ["Kalem toplamları genel toplamla uyuşuyor mu kontrol notu (Türkçe)"],\n'
            '  "executive_summary": "Dokümanın 1 cümlelik Türkçe özeti"\n'
            "}\n"
            "Sadece JSON döndür, başka açıklama yazma."
        )

        response = client.models.generate_content(
            model=self.model_name,
            contents=[pil_image, prompt],
        )

        data = _extract_json_dict(response.text or "{}")
        return DocumentAnalysisResult.model_validate(data)

    def ask_question(
        self,
        processed_rgb: np.ndarray,
        analysis_result: DocumentAnalysisResult,
        user_question: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        """Doküman görüntüsü ve çıkarılan JSON verisi üzerinde kullanıcı sorusunu yanıtlar."""
        if not self.is_configured:
            return self._get_demo_answer(analysis_result, user_question)

        client = self._create_client()
        pil_image = Image.fromarray(processed_rgb)
        structured_json = analysis_result.model_dump_json(indent=2)

        prompt = (
            "Sen akıllı bir doküman analiz asistanısın. "
            f"Fişten çıkarılan veriler şunlardır:\n{structured_json}\n\n"
            f"Kullanıcı Sorusu: {user_question}\n\n"
            "Lütfen soruyu doğrudan, kısa, net ve Türkçe olarak yanıtla."
        )

        response = client.models.generate_content(
            model=self.model_name,
            contents=[pil_image, prompt],
        )
        return response.text or "Yanıt üretilemedi."

    @staticmethod
    def _get_demo_analysis(
        vision_metrics: Optional[Dict[str, float]] = None,
        preset_id: Optional[str] = None,
    ) -> DocumentAnalysisResult:
        skew = vision_metrics.get("skew_angle_deg", 0.0) if vision_metrics else 0.0
        blocks = int(vision_metrics.get("detected_text_blocks", 0)) if vision_metrics else 0

        if preset_id == "hardware_invoice":
            return DocumentAnalysisResult(
                merchant_name="TEKNOHUB BİLİŞİM & ELEKTRONİK A.Ş.",
                document_type="E-Arşiv Donanım Faturası",
                date="30.11.2026",
                time="14:45",
                currency="TRY",
                items=[
                    ReceiptItem("Raspberry Pi 5 8GB Geliştirme Kartı", 3450.00, 6900.00, 2, "Gömülü Sistemler"),
                    ReceiptItem("IMX219 8MP Geniş Açılı Kamera Modülü", 850.00, 1700.00, 2, "Görüntü Sensörü"),
                    ReceiptItem("64GB Endüstriyel MicroSDXC Kart", 450.00, 900.00, 2, "Depolama"),
                    ReceiptItem("USB-C 27W Resmi Güç Adaptörü", 550.00, 1100.00, 2, "Aksesuar"),
                ],
                subtotal=8833.33,
                tax_amount=1766.67,
                total_amount=10600.00,
                payment_method="Kurumsal Kredi Kartı",
                expense_category="Ar-Ge & Donanım",
                confidence_score=0.96,
                anomaly_notes=[
                    "Matematiksel doğrulama başarılı: 4 kalemin toplamı (10.600,00 TRY) genel toplamla eşleşiyor.",
                    f"OpenCV Ön İşleme: {skew}° eğrilik düzeltildi ve {blocks} metin bloğu tespit edildi.",
                ],
                executive_summary="TeknoHub Bilişim'den 10.600,00 TRY tutarında Raspberry Pi 5 ve kamera modülü donanım alışverişi.",
            )

        return DocumentAnalysisResult(
            merchant_name="GREENROAST COFFEE & BAKERY",
            document_type="Perakende Satış Fişi",
            date="30.11.2026",
            time="11:20",
            currency="TRY",
            items=[
                ReceiptItem("Filtre Kahve (Large)", 95.00, 285.00, 3, "İçecek"),
                ReceiptItem("Avokadolu Kruvasan Sandviç", 165.00, 330.00, 2, "Gıda"),
                ReceiptItem("San Sebastian Cheesecake", 190.00, 380.00, 2, "Tatlı"),
                ReceiptItem("Doğal Maden Suyu", 35.00, 105.00, 3, "İçecek"),
            ],
            subtotal=1000.00,
            tax_amount=100.00,
            total_amount=1100.00,
            payment_method="Kredi Kartı (Temassız)",
            expense_category="Yeme-İçme",
            confidence_score=0.95,
            anomaly_notes=[
                "Matematiksel doğrulama başarılı: Kalem toplamları (1.100,00 TRY) genel toplamla birebir örtüşüyor.",
                f"OpenCV Ön İşleme: {skew}° eğrilik giderildi, {blocks} metin bölgesi tespit edildi.",
            ],
            executive_summary="GreenRoast Coffee & Bakery'den 1.100,00 TRY tutarında yiyecek ve içecek harcaması.",
        )

    @staticmethod
    def _get_demo_answer(analysis: DocumentAnalysisResult, question: str) -> str:
        q_lower = question.lower()
        items_sorted = sorted(analysis.items, key=lambda x: x.total_price, reverse=True)
        most_expensive = items_sorted[0] if items_sorted else None

        if any(k in q_lower for k in ["en pahalı", "en yüksek", "maksimum", "en çok"]):
            if most_expensive:
                return (
                    f"En yüksek tutarlı kalem **{most_expensive.name}** ürünüdür "
                    f"(Toplam: **{most_expensive.total_price:.2f} {analysis.currency}**)."
                )
        if any(k in q_lower for k in ["kdv", "vergi", "tax", "ara toplam"]):
            return (
                f"KDV hariç ara toplam **{analysis.subtotal:.2f} {analysis.currency}**, "
                f"KDV tutarı ise **{analysis.tax_amount:.2f} {analysis.currency}**'dir."
            )
        if any(k in q_lower for k in ["toplam", "ne kadar", "tutar", "fiyat"]):
            return (
                f"**{analysis.merchant_name}** fişinin genel toplamı "
                f"**{analysis.total_amount:.2f} {analysis.currency}**'dir."
            )
        return (
            f"**{analysis.merchant_name}** ({analysis.date}) fişinde toplam **{len(analysis.items)} kalem** ürün "
            f"bulunmaktadır ve genel toplam **{analysis.total_amount:.2f} {analysis.currency}**'dir."
        )
