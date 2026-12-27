import os
import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from huggingface_hub import hf_hub_download, list_repo_files
from tensorflow.keras.models import load_model

# Sayfa yapılandırması
st.set_page_config(
    page_title="El Hareketi Tanıma Sistemi",
    page_icon="✋",
    layout="wide"
)

# Hugging Face Model Hub depo kimliği
HF_REPO_ID = "Anl08By/Hand_Gesture_Recognition_Project"
LOCAL_MODEL_DIR = "saved_models_hand_gesture"

# Ham sınıf kodlarını anlamlı Türkçe arayüz etiketlerine ve örnek komut karşılıklarına eşleyen sözlük
GESTURE_DISPLAY_INFO = {
    "01_palm": ("✋ Açık Avuç İçi", "Durdur / Seçimi Onayla"),
    "02_l": ("👆 'L' Parmak Formu", "Köşe / Mod Değiştir"),
    "03_fist": ("✊ Kapalı Yumruk", "Nesneyi Tut / Sürükle"),
    "04_fist_moved": ("👊 Hareketli Yumruk", "Taşıma / Kaydırma Eylemi"),
    "05_thumb": ("👍 Başparmak İşareti", "Onay / Ses Artır"),
    "06_index": ("☝️ İşaret Parmağı", "İmleç Yönlendirme / Tek Seçim"),
    "07_ok": ("👌 Tamam (OK) İşareti", "İşlemi Tamamla / Doğrula"),
    "08_palm_moved": ("👋 Hareketli Açık El", "Sayfa Geçişi / Temizle"),
    "09_c": ("🤏 'C' Harfi Formu", "Yakınlaştırma / Kavrama Ayarı"),
    "10_down": ("👇 Aşağı Yön İşareti", "Aşağı Kaydır / Sesi Azalt")
}


def resolve_artifact_path(filename):
    """Önce yerel klasöre, ardından Hugging Face alt klasörüne, son olarak kök dizin ve tüm depo ağacına bakar."""
    local_candidate = os.path.join(LOCAL_MODEL_DIR, filename)
    if os.path.exists(local_candidate):
        return local_candidate

    # 1. Klasör olarak sürükle-bırak yüklemelerinde oluşan alt klasör yolu (örn. saved_models_face_mask/dosya)
    try:
        return hf_hub_download(repo_id=HF_REPO_ID, filename=f"{LOCAL_MODEL_DIR}/{filename}")
    except Exception:
        pass

    # 2. Doğrudan kök dizin yolu
    try:
        return hf_hub_download(repo_id=HF_REPO_ID, filename=filename)
    except Exception:
        pass

    # 3. Farklı isimli veya iç içe alt klasör varsa depo dosya listesini tarayarak bul
    repo_files = list_repo_files(repo_id=HF_REPO_ID)
    for rfile in repo_files:
        if rfile == filename or rfile.endswith(f"/{filename}"):
            return hf_hub_download(repo_id=HF_REPO_ID, filename=rfile)

    return hf_hub_download(repo_id=HF_REPO_ID, filename=f"{LOCAL_MODEL_DIR}/{filename}")


@st.cache_resource(show_spinner="CNN el hareketi modeli Hugging Face Hub üzerinden yükleniyor...")
def load_gesture_pipeline():
    """Eğitilen 10 sınıflı CNN modelini ve sınıf/boyut meta verilerini yükler."""
    default_names = sorted(list(GESTURE_DISPLAY_INFO.keys()))
    default_meta = {
        "gesture_names": default_names,
        "idx_to_label": {i: name for i, name in enumerate(default_names)},
        "input_shape": (128, 128, 1),
        "rescale_factor": 1.0 / 255.0
    }

    try:
        meta_path = resolve_artifact_path("hand_gesture_metadata.joblib")
        metadata = joblib.load(meta_path)
    except Exception:
        metadata = default_meta

    try:
        model_path = resolve_artifact_path("hand_gesture_cnn.keras")
        cnn_model = load_model(model_path, compile=False)
    except Exception:
        model_path = resolve_artifact_path("hand_gesture_cnn.h5")
        cnn_model = load_model(model_path, compile=False)

    return cnn_model, metadata


def preprocess_hand_image(image_rgb, img_dim, mode, invert_otsu):
    """Görüntüyü seçilen moda göre (doğrudan gri tonlama veya Otsu el maskesi) (1, 128, 128, 1) tensörüne çevirir."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

    if mode == "Web Kamerası Modu (Gaussian Blur + Otsu Maskeleme)":
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        thresh_flag = (cv2.THRESH_BINARY_INV if invert_otsu else cv2.THRESH_BINARY) + cv2.THRESH_OTSU
        _, processed_gray = cv2.threshold(blurred, 0, 255, thresh_flag)
    else:
        processed_gray = gray

    resized = cv2.resize(processed_gray, (img_dim, img_dim))
    normalized = resized.astype(np.float32) / 255.0
    tensor = np.expand_dims(normalized, axis=(0, -1))
    return tensor, resized


def format_gesture_label(raw_code):
    """Ham veri seti etiketini anlamlı Türkçe ad ve komut açıklamasıyla döndürür."""
    if raw_code in GESTURE_DISPLAY_INFO:
        tr_title, action_desc = GESTURE_DISPLAY_INFO[raw_code]
        return tr_title, action_desc
    return raw_code, "El Hareketi Sınıfı"


gesture_model, gesture_meta = load_gesture_pipeline()
input_shape = gesture_meta.get("input_shape", (128, 128, 1))
img_dim = int(input_shape[0])
raw_idx_to_label = gesture_meta.get("idx_to_label", {i: k for i, k in enumerate(sorted(GESTURE_DISPLAY_INFO.keys()))})
idx_to_label = {int(k): v for k, v in raw_idx_to_label.items()}

# Yan menü ayarları
with st.sidebar:
    st.header("⚙️ Ön İşleme Ayarları")
    preprocess_mode = st.radio(
        "Görüntü Türü / Ön İşleme",
        [
            "Kızılötesi / Veri Seti Görseli (Doğrudan Gri Tonlama)",
            "Web Kamerası Modu (Gaussian Blur + Otsu Maskeleme)"
        ],
        help="LeapGestRecog benzeri koyu arka planlı görüntülerde ilk seçeneği; normal oda ışığındaki kamera fotoğraflarında Otsu maskelemeyi seçin."
    )
    invert_mask = False
    if preprocess_mode == "Web Kamerası Modu (Gaussian Blur + Otsu Maskeleme)":
        invert_mask = st.checkbox(
            "Açık Renkli Arka Plan (Maskeyi Ters Çevir)",
            value=True,
            help="Beyaz/açık duvar önünde çekilen fotoğraflarda elin beyaz, arka planın siyah olması için işaretleyin."
        )

    if "test_accuracy" in gesture_meta:
        st.markdown("---")
        st.caption(f"**Test Kümesi Doğruluğu:** `%{gesture_meta['test_accuracy'] * 100:.2f}`")
    st.markdown("---")
    st.markdown(f"**Model Deposu:** [Hugging Face Hub](https://huggingface.co/{HF_REPO_ID})")

# Ana başlık
st.title("✋ Derin Öğrenme ile El Hareketi Tanıma (10 Sınıf)")
st.markdown(
    "Bu uygulama, **LeapGestRecog** veri seti üzerinde eğitilmiş düşük parametreli **CNN** mimarisini "
    "kullanarak el hareketi görüntülerini 10 farklı sınıfa ayırır ve insan-bilgisayar etkileşimi (HCI) "
    "komut karşılıklarıyla birlikte olasılık dağılımını sunar."
)

tab_upload, tab_camera = st.tabs(["🖼️ El Görseli Yükle", "📷 Web Kamerası ile Çek"])
hand_pil = None

with tab_upload:
    uploaded_hand = st.file_uploader(
        "El hareketi görüntüsü yükleyin (PNG, JPG, JPEG)",
        type=["png", "jpg", "jpeg"]
    )
    if uploaded_hand is not None:
        hand_pil = Image.open(uploaded_hand).convert("RGB")

with tab_camera:
    cam_hand = st.camera_input("Elinizi kadraja yerleştirip fotoğraf çekin")
    if cam_hand is not None:
        hand_pil = Image.open(cam_hand).convert("RGB")

if hand_pil is not None:
    hand_rgb = np.array(hand_pil)
    input_tensor, preview_128 = preprocess_hand_image(hand_rgb, img_dim, preprocess_mode, invert_mask)

    probs = gesture_model.predict(input_tensor, verbose=0)[0]
    best_idx = int(np.argmax(probs))
    best_code = idx_to_label[best_idx]
    best_title, best_action = format_gesture_label(best_code)
    best_conf = float(probs[best_idx]) * 100.0

    col_img1, col_img2, col_pred = st.columns([1.1, 1.1, 1.5])
    with col_img1:
        st.subheader("Yüklenen Görüntü")
        st.image(hand_rgb, use_container_width=True)
    with col_img2:
        st.subheader(f"Model Girdisi ({img_dim}x{img_dim} Gri)")
        st.image(preview_128, clamp=True, use_container_width=True)
    with col_pred:
        st.subheader("Tahmin Sonucu")
        st.success(f"### {best_title}")
        st.metric("Güven Skoru", f"%{best_conf:.2f}")
        st.write(f"**Veri Seti Sınıf Kodu:** `{best_code}`")
        st.write(f"**Örnek Komut Karşılığı:** {best_action}")

    # 10 sınıfın olasılık tablosu ve çubuk grafiği
    rows = []
    for cls_idx in range(len(probs)):
        code = idx_to_label.get(cls_idx, f"class_{cls_idx}")
        tr_name, action_text = format_gesture_label(code)
        rows.append({
            "Hareket Sınıfı": f"{tr_name} ({code})",
            "Komut Anlamı": action_text,
            "Olasılık (%)": round(float(probs[cls_idx]) * 100.0, 2)
        })

    prob_df = pd.DataFrame(rows).sort_values(by="Olasılık (%)", ascending=False).reset_index(drop=True)

    st.subheader("📊 Sınıf Olasılık Dağılımı")
    st.bar_chart(prob_df.set_index("Hareket Sınıfı")[["Olasılık (%)"]])
    st.dataframe(prob_df, use_container_width=True, hide_index=True)
else:
    st.info("Tahmin üretmek için yukarıdan bir el hareketi görseli yükleyin veya kamerayla çekim yapın.")
