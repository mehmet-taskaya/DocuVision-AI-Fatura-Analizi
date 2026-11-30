"""
DocuVision AI - Sadeleştirilmiş Streamlit Web Uygulaması.

1. Adım: OpenCV ile Görüntü İyileştirme, Eğrilik Düzeltme ve Metin Kutulama
2. Adım: Google Gemini LLM ile Fiş/Fatura Tablosu Çıkarma
3. Adım: Fiş Hakkında Soru-Cevap (Chat)
"""

import importlib
import os
import sys
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
from dotenv import load_dotenv

import src.llm_analyzer
import src.vision_pipeline
importlib.reload(src.llm_analyzer)
importlib.reload(src.vision_pipeline)

from src.vision_pipeline import DocumentVisionPipeline, ProcessingConfig
from src.llm_analyzer import GeminiDocumentAnalyzer, DocumentAnalysisResult
from src.sample_generator import generate_sample_receipt

load_dotenv()

st.set_page_config(
    page_title="DocuVision AI | Görüntü İşleme & LLM",
    page_icon="🧾",
    layout="wide",
)


def main() -> None:
    if "analysis_result" not in st.session_state:
        st.session_state.analysis_result = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "last_key" not in st.session_state:
        st.session_state.last_key = ""

    # --- BAŞLIK ---
    st.title("🧾 DocuVision AI: Akıllı Fiş & Fatura Analizörü")
    st.caption("Görüntü İşleme (OpenCV) ile yamuk/gürültülü fişleri düzeltir, Büyük Dil Modeli (Google Gemini) ile tabloya çevirir.")

    # --- SOL MENÜ (SADELEŞTİRİLMİŞ) ---
    with st.sidebar:
        st.header("1. Fiş / Fatura Seç")
        source_choice = st.radio(
            "Kaynak",
            options=[
                "📷 Kamera ile Anlık Tara (PC / Mobil)",
                "📁 Fotoğraf Yükle (Galeriden / PC'den)",
                "☕ Örnek Kafe Fişi",
                "💻 Örnek Donanım Faturası",
            ],
            index=2,
        )

        sim_skew = -6.0
        if source_choice in ["☕ Örnek Kafe Fişi", "💻 Örnek Donanım Faturası"]:
            sim_skew = st.slider(
                "Test İçin Fişi Yamult (Derece)",
                min_value=-12.0,
                max_value=12.0,
                value=-6.0,
                step=1.0,
                help="OpenCV'nin yamuk çekilmiş fotoğrafı nasıl otomatik düzelttiğini görmek için açıyı değiştirin.",
            )

        st.divider()
        st.header("2. Gemini API Durumu")
        env_key = os.getenv("GEMINI_API_KEY", "").strip()
        if env_key == "your_gemini_api_key_here":
            env_key = ""

        api_key = st.text_input(
            "Gemini API Key (Opsiyonel)",
            value=env_key,
            type="password",
            help=".env dosyasından otomatik okunur. Boş bırakılırsa Demo Modu çalışır.",
        )

        analyzer = GeminiDocumentAnalyzer(api_key=api_key)
        if analyzer.is_configured:
            st.success("✅ Gemini API Bağlı")
        else:
            st.info("ℹ️ Demo Modu Aktif (API Key olmadan da tüm özellikleri deneyebilirsiniz)")

    # --- GÖRÜNTÜYÜ HAZIRLA ---
    if source_choice == "☕ Örnek Kafe Fişi":
        preset_id = "cafe_receipt"
        raw_image = generate_sample_receipt(preset=preset_id, skew_angle=sim_skew, noise_level=9.0)
        current_key = f"cafe_{sim_skew}"
    elif source_choice == "💻 Örnek Donanım Faturası":
        preset_id = "hardware_invoice"
        raw_image = generate_sample_receipt(preset=preset_id, skew_angle=sim_skew, noise_level=9.0)
        current_key = f"hw_{sim_skew}"
    elif source_choice == "📷 Kamera ile Anlık Tara (PC / Mobil)":
        preset_id = "camera"
        st.subheader("📷 Kamera ile Anlık Fiş / Fatura Tarama")
        st.caption("Fişi kameraya yaklaştırın ve **'Take Photo'** butonuna basın. (Mobilde arka kamerayı seçebilirsiniz)")
        camera_photo = st.camera_input("Fiş veya Faturayı Kameraya Gösterin")
        if camera_photo is None:
            st.info("👆 Analizi başlatmak için yukarıdaki kamera ekranından fotoğraf çekin.")
            return
        raw_image = np.array(Image.open(camera_photo).convert("RGB"))
        current_key = f"cam_{camera_photo.size}_{hash(camera_photo.getvalue())}"
    else:
        preset_id = "custom"
        uploaded = st.file_uploader("Fiş veya Fatura Fotoğrafı Yükleyin (JPG / PNG)", type=["jpg", "jpeg", "png", "webp"])
        if uploaded is None:
            st.info("👈 Başlamak için yukarıdan bir fiş fotoğrafı yükleyin veya sol menüden kamera/örnek fiş seçin.")
            return
        raw_image = np.array(Image.open(uploaded).convert("RGB"))
        current_key = f"upload_{uploaded.name}_{uploaded.size}"

    # --- 1. ADIM: OPENCV GÖRÜNTÜ İŞLEME ---
    pipeline = DocumentVisionPipeline(ProcessingConfig())
    cv_result = pipeline.process(raw_image)

    # Fiş değiştiyse otomatik analiz et
    if st.session_state.last_key != current_key or st.session_state.analysis_result is None:
        st.session_state.last_key = current_key
        st.session_state.chat_history = []
        with st.spinner("Yapay zeka fişi okuyor..."):
            try:
                st.session_state.analysis_result = analyzer.analyze_document(
                    processed_rgb=cv_result.deskewed_rgb,
                    vision_metrics=cv_result.metrics,
                    sample_preset_id=preset_id,
                )
            except Exception as e:
                st.warning(f"Canlı API yanıtında hata oluştu, Demo verisi gösteriliyor ({e})")
                st.session_state.analysis_result = analyzer._get_demo_analysis(
                    vision_metrics=cv_result.metrics,
                    preset_id=preset_id,
                )

    st.subheader("1️⃣ Görüntü İşleme (OpenCV)")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**Ham Fotoğraf (Yamuk & Gölgeli)**")
        st.image(cv_result.original_rgb, use_container_width=True)
    with col2:
        st.markdown(f"**Otomatik Düzeltilmiş ({cv_result.skew_angle:+.1f}° Döndürüldü)**")
        st.image(cv_result.deskewed_rgb, use_container_width=True)
    with col3:
        st.markdown(f"**Tespit Edilen Yazı Alanları ({len(cv_result.detected_boxes)} Kutu)**")
        st.image(cv_result.roi_overlay_rgb, use_container_width=True)

    st.divider()

    # --- 2. ADIM: LLM FİŞ ANALİZ SONUÇLARI ---
    st.subheader("2️⃣ Yapay Zeka (LLM) Tarafından Okunan Fiş Bilgileri")

    if st.button("🔄 Fişi Yeniden Analiz Et", type="primary"):
        with st.spinner("Gemini LLM ile analiz ediliyor..."):
            try:
                st.session_state.analysis_result = analyzer.analyze_document(
                    processed_rgb=cv_result.deskewed_rgb,
                    vision_metrics=cv_result.metrics,
                    sample_preset_id=preset_id,
                )
            except Exception as e:
                st.warning(f"API Uyarısı: {e}")

    result: DocumentAnalysisResult | None = st.session_state.analysis_result
    if result:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("🏢 İşletme", result.merchant_name)
        m2.metric("📅 Tarih", result.date)
        m3.metric("💳 Genel Toplam", f"{result.total_amount:.2f} {result.currency}")
        m4.metric("🏷️ Kategori", result.expense_category)

        st.success(f"**Özet:** {result.executive_summary}")

        # Ürün Tablosu
        items_df = pd.DataFrame([
            {
                "Ürün / Hizmet": item.name,
                "Adet": item.quantity,
                "Birim Fiyat": f"{item.unit_price:.2f} {result.currency}",
                "Toplam": f"{item.total_price:.2f} {result.currency}",
                "Kategori": item.category,
            }
            for item in result.items
        ])
        st.dataframe(items_df, use_container_width=True, hide_index=True)

        # İndirme Butonları
        d1, d2 = st.columns(2)
        d1.download_button(
            "📥 JSON Olarak İndir",
            data=result.model_dump_json(indent=2),
            file_name="fis_analizi.json",
            mime="application/json",
            use_container_width=True,
        )
        d2.download_button(
            "📊 Excel (CSV) Olarak İndir",
            data=items_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="fis_kalemleri.csv",
            mime="text/csv",
            use_container_width=True,
        )

    st.divider()

    # --- 3. ADIM: FİŞE SORU SOR ---
    st.subheader("3️⃣ Fiş Hakkında Soru Sor (Chat)")
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    question = st.chat_input("Örn: 'Bu fişteki en pahalı ürün hangisi?' veya 'KDV tutarı ne kadar?'")
    if question and result:
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Yanıtlanıyor..."):
                try:
                    answer = analyzer.ask_question(
                        processed_rgb=cv_result.deskewed_rgb,
                        analysis_result=result,
                        user_question=question,
                        chat_history=st.session_state.chat_history,
                    )
                except Exception:
                    answer = analyzer._get_demo_answer(result, question)
                st.markdown(answer)
                st.session_state.chat_history.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    from streamlit.runtime import exists

    if exists():
        main()
    else:
        from streamlit.web import cli as stcli

        sys.argv = ["streamlit", "run", os.path.abspath(__file__)]
        sys.exit(stcli.main())
