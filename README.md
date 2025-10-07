# 🧠 Hafta 3 - LLM Model Performance Analyzer

Bu proje, **GPT-2**, **BERT** ve **T5** modellerini kullanarak aynı metin üzerinde farklı görevlerde (metin üretimi, duygu analizi, özetleme) performans karşılaştırması yapar.  
Amaç, modellerin **çalışma süresi**, **bellek kullanımı** ve **çıktı kalitesi** açısından farklarını gözlemlemektir.

---

## 🚀 Proje Amacı

Bu proje ile:

- LLM (Large Language Model) modellerinin farklı görevlerdeki performanslarını analiz ettim.
- Her modelin görevine uygun performansını ölçtüm.
- Gerçek dünya kullanımında hangi modelin hangi görev için uygun olduğunu inceledim.

---

## 🧩 Kullanılan Modeller

| Model     | Görev              | Açıklama                                         |
| --------- | ------------------ | ------------------------------------------------ |
| **GPT-2** | Text Generation    | Yaratıcı metin üretimi için kullanılır.          |
| **BERT**  | Sentiment Analysis | Metindeki duyguyu analiz eder (pozitif/negatif). |
| **T5**    | Summarization      | Uzun metinleri özetler.                          |

---

## ⚙️ Kurulum ve Çalıştırma

1. **Sanal ortam oluşturun (opsiyonel ama önerilir):**

   ```bash
   python -m venv venv
   venv\Scripts\activate      # Windows
   # ya da Mac/Linux:
   # source venv/bin/activate
   ```

2. **Bağımlılıkları yükleyin:**

pip install -r requirements.txt

3. **Programı çalıştırın:**

python sentiment_analysis.py

3. **Çıktı örneği:**

python sentiment_analysis.py

## 🤖 Model Performance Analyzer

Test Text: Artificial Intelligence is transforming the world...

📊 GPT-2 Results: Time=18.8s, Memory=0.05GB
📊 BERT Results: Time=1.10s, Memory=0.01GB
📊 T5 Results: Time=3.43s, Memory=0.02GB

## 📊 Dosya Yapısı

hafta3_model_performance/
├── sentiment_analysis.py # Ana Python dosyası
├── requirements.txt # Bağımlılıklar
├── rapor.txt # Kısa rapor (analiz yazısı)
└── README.md # Bu belge

## 📋 İçerik

1. Python Dosyası (zehra_karagul_hafta3.py)

   - Modelleri yükler ve test eder.
   - Süre, bellek ve sonuçları ölçer.

2. Rapor (report.txt)
   - Modellerin performansını yorumlar.
   - Hangi modelin hangi görevde daha iyi olduğunu belirtir.

## 📚 Kullanılan Kütüphaneler

torch → Derin öğrenme altyapısı (PyTorch)
transformers → Hugging Face modellerini yönetmek için
psutil → Bellek kullanımı ölçümü
time → Çalışma süresi hesaplama
