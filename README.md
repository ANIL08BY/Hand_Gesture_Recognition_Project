# ✋ Hand Gesture Recognition Project (10 Classes)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://anil-hand-gesture-recognition.streamlit.app/)
[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-ffcc00)](https://huggingface.co/Anl08By/Hand_Gesture_Recognition_Project/tree/main)
[![GitHub Repo](https://img.shields.io/badge/GitHub-Repository-181717?logo=github)](https://github.com/ANIL08BY/Hand_Gesture_Recognition_Project)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras%20CNN-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)

Kızılötesi ve kamera tabanlı el hareketi görüntülerini **10 farklı sınıfa** ayıran düşük parametreli **Evrişimli Sinir Ağı (CNN)** modeli ve insan-bilgisayar etkileşimi (HCI) için geliştirilmiş gerçek zamanlı el hareketi tanıma uygulaması.

---

## 🔗 Canlı Bağlantılar

- **🚀 Canlı Web Uygulaması (Streamlit):** [https://anil-hand-gesture-recognition.streamlit.app/](https://anil-hand-gesture-recognition.streamlit.app/)
- **🤗 Model Ağırlıkları (Hugging Face Hub):** [https://huggingface.co/Anl08By/Hand_Gesture_Recognition_Project/tree/main](https://huggingface.co/Anl08By/Hand_Gesture_Recognition_Project/tree/main)
- **💻 Kaynak Kodlar (GitHub):** [https://github.com/ANIL08BY/Hand_Gesture_Recognition_Project](https://github.com/ANIL08BY/Hand_Gesture_Recognition_Project)

---

## 📌 Proje Özeti ve Öne Çıkan Özellikler

- **Veri Seti ve Tekilleştirme:** Kaggle `gti-upm/leapgestrecog` veri setindeki 10 katılımcıya ait toplam **20.000 tekil el görüntüsü** (sınıf başına dengeli 2.000 örnek) tekilleştirilerek katmanlı (`stratify=y`) **%80 eğitim (16.000) / %20 test (4.000)** biçiminde ayrılmıştır.
- **Tek Kanallı Gri Tonlama Optimizasyonu:** Şekil ve silüet odaklı el hareketlerinde renk kanalları ek bilgi taşımadığı için görüntüler `(128, 128, 1)` boyutunda gri tonlamalı tensörlere dönüştürülmüş ve `[0, 1]` aralığına normalize edilmiştir. Böylece bellek tüketimi 3 kat azaltılmıştır.
- **Hafif ve Genelleme Gücü Yüksek CNN Mimarisi:** `Conv2D(32 -> 64 -> 128)` + `BatchNormalization` + `MaxPooling2D` katmanlarının ardından klasik `Flatten` yerine **`GlobalAveragePooling2D`** ve **`Dropout(0.3)`** kullanılarak parametre patlaması önlenmiş; `EarlyStopping` ve `ReduceLROnPlateau` ile desteklenmiştir.
- **Web Kamerası Uyumlu Otsu Maskeleme:** Standart RGB web kamerası karelerindeki arka plan karmaşasını eğitim verisinin yüksek kontrastlı yapısına yaklaştırmak amacıyla **Gri Tonlama + Gaussian Blur + Otsu İkili Eşikleme (`THRESH_OTSU`)** ön işleme modu entegre edilmiştir.

---

## 🖐️ Tanınan 10 El Hareketi Sınıfı ve Etkileşim Komutları

| Sınıf Kodu | El Hareketi | Örnek HCI / Arayüz Komutu |
| :--- | :--- | :--- |
| `01_palm` | ✋ Açık Avuç İçi | Durdur / Seçimi Onayla |
| `02_l` | 👆 L İşareti | Köşe / Mod Değiştir |
| `03_fist` | ✊ Yumruk | Nesneyi Tut / Sürükle |
| `04_fist_moved` | 👊 Hareketli Yumruk | Taşıma / Kaydırma Hareketi |
| `05_thumb` | 👍 Başparmak | Beğen / Onay Ver |
| `06_index` | 👈 İşaret Parmağı | İmleç Yönlendir / Seç |
| `07_ok` | 👌 Tamam (OK) İşareti | İşlemi Tamamla / Doğrula |
| `08_palm_moved` | 👋 Hareketli Avuç | Sayfa Geç / Temizle |
| `09_c` | 🤏 C Formu | Yakınlaştır / Kavrama Ayarı |
| `10_down` | 👇 Aşağı İşaret | Aşağı Kaydır / Sesi Kıs |

---

## 🗂️ Proje Dizin Yapısı

```text
Hand_Gesture_Recognition_Project/
├── Hand_Gesture_Recognition_Project_Solution.ipynb  # Veri ön işleme, CNN eğitimi ve hata matrisi analizi
├── app.py                                           # Hugging Face entegrasyonlu Streamlit web arayüzü
├── requirements.txt                                 # Python paket bağımlılıkları
├── .gitignore                                       # Git takip dışı dosya kuralları
└── README.md                                        # Proje dokümantasyonu
```

> **Not:** Eğitilen `hand_gesture_cnn.keras` / `.h5` modelleri ve `hand_gesture_metadata.joblib` sınıf sözlüğü [Hugging Face Hub](https://huggingface.co/Anl08By/Hand_Gesture_Recognition_Project/tree/main) üzerinden otomatik indirilir.

---

## ⚙️ Kurulum ve Yerel Çalıştırma

1. **Depoyu klonlayın:**
   ```bash
   git clone https://github.com/ANIL08BY/Hand_Gesture_Recognition_Project.git
   cd Hand_Gesture_Recognition_Project
   ```

2. **Gerekli paketleri kurun:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Streamlit arayüzünü başlatın:**
   ```bash
   streamlit run app.py
   ```