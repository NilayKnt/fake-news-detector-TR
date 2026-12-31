# 🔎 Yalan Haber Kontrolü

Türkçe iddia/haber metinlerini mevcut doğrulama arşiviyle eşleştiren, makine öğrenmesi modeliyle metin örüntüsü olasılığı üreten ve isteğe bağlı olarak **Groq (LLM)** ile kaynaklara dayalı özet açıklama sunan Streamlit web uygulaması.

## ✨ Özellikler

- **Benzer Doğrulama Araması:** Girilen iddiayı arşivdeki kayıtlarla karşılaştırır, benzerlik skoruna göre filtreleyip sıralar.
- **Model Tahmini:** Metnin yazım örüntülerine göre "yanlış" olasılık skoru ve karar eşiği (`threshold`) gösterir.
- **LLM Destekli Açıklama (Opsiyonel):** `GROQ_API_KEY` tanımlandığında eşleşen kaynakları özetleyen bir değerlendirme üretir.
- **Model Başarısı Paneli:** Zaman testi Macro-F1, sabit baseline karşılaştırması, 5 katlı CV, karışıklık matrisi ve sınıflandırma raporunu sunar.

## 📁 Proje Yapısı

```text
├── app.py              # Streamlit arayüzü
├── data.py             # Veri yükleme ve temizleme
├── model.py            # Model kurulumu ve değerlendirme
├── search.py           # Benzer iddia arama modülü
├── llm.py              # Groq LLM açıklama modülü (opsiyonel)
├── requirements.txt    # Python bağımlılıkları
├── .gitignore
└── README.md