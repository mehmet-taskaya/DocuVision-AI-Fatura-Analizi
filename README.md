# 🔍 DocuVision AI: OpenCV Computer Vision & Gemini LLM Document Intelligence

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![OpenCV](https://img.shields.io/badge/Computer_Vision-OpenCV-green?logo=opencv)
![Google Gemini](https://img.shields.io/badge/Multimodal_LLM-Google_Gemini-orange?logo=google)
![Pydantic](https://img.shields.io/badge/Structured_Outputs-Pydantic_v2-red)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-ff4b4b?logo=streamlit)

**DocuVision AI**, gürültülü, eğik çekilmiş ve düzensiz aydınlatmaya sahip fiziksel dokümanları, fişleri ve faturaları önce **klasik görüntü işleme (OpenCV)** algoritmalarıyla iyileştiren; ardından **Multimodal Büyük Dil Modelleri (Google Gemini VLM)** ve **Pydantic Structured Outputs** kullanarak tip güvenli JSON verisine dönüştüren uçtan uca bir yapay zeka projesidir.


## 🖼️ Görüntü İşleme Hattı (OpenCV Pipeline Vitrin Çıktısı)

![DocuVision OpenCV Pipeline](assets/pipeline_showcase.png)

---

## 🏗️ Sistem Mimarisi (Architecture)

```mermaid
flowchart LR
    A["📷 Ham Doküman Görüntüsü\n(Eğik, Gölgeli, Gürültülü)"] --> B["1️⃣ Gri Tonlama & CLAHE\n(Lokal Kontrast Eşitleme)"]
    B --> C["2️⃣ Bilateral Filter\n(Kenar Koruyucu Gürültü Silme)"]
    C --> D["3️⃣ Otomatik Deskewing\n(minAreaRect + WarpAffine)"]
    D --> E["4️⃣ Adaptif Gauss Eşikleme\n& Morfolojik ROI Tespiti"]
    D --> F["🧠 Google Gemini VLM\n(Multimodal LLM)"]
    E --> G["📊 Görüntü Kalite Metrikleri\n(Laplacian Keskinlik & Kontrast)"]
    G --> F
    F --> H["📦 Pydantic Structured JSON\n(Kalemler, KDV, Toplam, Anomali)"]
    H --> I["💬 Dokümanla Soru-Cevap\n(Grounded Visual Q&A)"]
```

---

## ✨ Temel Özellikler

### 1. 👁️ Klasik Görüntü İşleme (`src/vision_pipeline.py`)
- **CLAHE (Contrast Limited Adaptive Histogram Equalization):** Termal fişlerdeki gölge ve düşük kontrast sorunlarını lokal histogram eşitleme ile çözer.
- **Kenar Koruyucu Gürültü Azaltma (`cv2.bilateralFilter`):** Harf ve rakamların keskin kenarlarını bulandırmadan arka plan sensör gürültüsünü temizler.
- **Otomatik Eğrilik Açısı Tahmini ve Düzeltme (Deskewing):** Morfolojik dilatasyonla birleştirilen metin blokları üzerinde `cv2.minAreaRect` kullanarak medyan eğim açısını hesaplar ve `cv2.warpAffine` ile dokümanı otomatik düzeltir.
- **Adaptif Eşikleme & Metin Bloğu (ROI) Tespiti:** `cv2.adaptiveThreshold` ve `cv2.findContours` ile doküman üzerindeki metin satırlarını kutucuklar (`BoundingBox`) içine alır.
- **Sayısal Görüntü Kalite Metrikleri:** İşlem öncesi ve sonrası **Laplacian Varyansı (Keskinlik)** ve **RMS Kontrast** artışını hesaplar.

### 2. 🧠 Multimodal LLM & Yapılandırılmış Çıktı (`src/llm_analyzer.py`)
- **Tip Güvenli JSON Çıkarımı (Pydantic v2 + Gemini Structured Outputs):** Serbest metin yerine doğrudan `DocumentAnalysisResult` şemasına uygun JSON üretir (`merchant_name`, `date`, `items`, `subtotal`, `tax_amount`, `total_amount`, `expense_category`, `confidence_score`).
- **Otomatik Matematiksel Doğrulama & Anomali Tespiti:** Kalemlerin `miktar × birim fiyat` toplamlarının genel toplamla tutarlılığını denetler.
- **Grounded Visual Q&A (Dokümanla Sohbet):** Kullanıcının doküman hakkındaki doğal dil sorularını hem görüntüyü hem de çıkarılan JSON tablosunu bağlam olarak kullanarak yanıtlar.
- **Akıllı Demo Modu (Offline Fallback):** Repoyu klonlayan biri henüz `GEMINI_API_KEY` tanımlamamış olsa bile sentetik test fişleriyle tüm görüntü işleme ve soru-cevap akışını kesintisiz deneyimleyebilir.

---

## 📂 Proje Dizin Yapısı

```text
├── app.py                     # Streamlit İnteraktif Web Arayüzü
├── cli_demo.py                # Terminal demo scripti ve vitrin görseli üretici
├── requirements.txt           # Python bağımlılıkları
├── .env.example               # Örnek ortam değişkenleri şablonu
├── assets/
│   └── pipeline_showcase.png  # 4 aşamalı OpenCV görüntü işleme karşılaştırma çıktısı
├── src/
│   ├── __init__.py
│   ├── vision_pipeline.py     # OpenCV görüntü işleme sınıfı ve kalite metrikleri
│   ├── llm_analyzer.py        # Google Gemini VLM + Pydantic Structured Output & Chat
│   └── sample_generator.py    # Eğik, gölgeli ve gürültülü sentetik fiş/fatura üretici
└── tests/
    └── test_pipeline.py       # Pytest birim testleri
```

---

## 🚀 Kurulum ve Çalıştırma

### 1. Repoyu Klonlayın ve Bağımlılıkları Yükleyin

```bash
git clone https://github.com/KULLANICI_ADINIZ/docuvision-ai.git
cd docuvision-ai

python -m venv .venv
# Windows için:
.venv\Scripts\activate
# Linux / macOS için:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. (Opsiyonel) Google Gemini API Anahtarınızı Tanımlayın

`.env.example` dosyasını `.env` olarak kopyalayın ve [Google AI Studio](https://aistudio.google.com/) üzerinden aldığınız API anahtarını ekleyin (veya doğrudan Streamlit sol menüsünden girin):

```bash
cp .env.example .env
```

> **Not:** API anahtarı girmezseniz uygulama otomatik olarak **Akıllı Demo Modunda** çalışır.

### 3. İnteraktif Web Arayüzünü Başlatın

```bash
streamlit run app.py
```

### 4. CLI Demo ve Birim Testlerini Çalıştırın

```bash
# 4 aşamalı OpenCV vitrin görselini ve örnek JSON çıktısını üretir:
python cli_demo.py

# Birim testlerini çalıştırır:
pytest -v
```

---

## 📦 Örnek LLM Yapılandırılmış JSON Çıktısı

```json
{
  "merchant_name": "TEKNOHUB BİLİŞİM & ELEKTRONİK A.Ş.",
  "document_type": "E-Arşiv Donanım Faturası",
  "date": "2026-11-30",
  "time": "14:45",
  "currency": "TRY",
  "items": [
    {
      "name": "Raspberry Pi 5 8GB Geliştirme Kartı",
      "quantity": 2.0,
      "unit_price": 3450.0,
      "total_price": 6900.0,
      "category": "Gömülü Sistemler"
    },
    {
      "name": "IMX219 8MP Geniş Açılı Kamera Modülü",
      "quantity": 2.0,
      "unit_price": 850.0,
      "total_price": 1700.0,
      "category": "Görüntü Sensörü"
    }
  ],
  "subtotal": 8833.33,
  "tax_amount": 1766.67,
  "total_amount": 10600.0,
  "payment_method": "Kurumsal Kredi Kartı",
  "expense_category": "Ar-Ge & Donanım",
  "confidence_score": 0.96,
  "anomaly_notes": [
    "Matematiksel doğrulama başarılı: 4 kalemin toplamı (10.600,00 TRY) genel toplamla eşleşiyor."
  ]
}
```
