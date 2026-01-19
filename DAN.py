import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

#  TẢI MÔ HÌNH
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("sodo.h5")
    return model

model = load_model()

#  DANH SÁCH LỚP
class_names = [
    'bacterial_leaf_blight',
    'brown_spot',
    'healthy',
    'leaf_blast',
    'leaf_scald'
]

class_names_vi = [
    'Bệnh bạc lá (Bacterial Leaf Blight)',
    'Bệnh đốm nâu (Brown Spot)',
    'Lá khỏe mạnh (Healthy)',
    'Bệnh đạo ôn (Leaf Blast)',
    'Bệnh khô vằn (Leaf Scald)'
]

#  CẤU HÌNH GIAO DIỆN
st.set_page_config(page_title="Rice Leaf Disease Detection 🌾", layout="centered")
st.title("🌾 HỆ THỐNG NHẬN DIỆN BỆNH TRÊN LÁ LÚA")
st.markdown("")

#  HÀM DỰ ĐOÁN
def predict_image(img):
    img = img.resize((256, 256))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)
    idx = np.argmax(predictions)
    confidence = float(np.max(predictions))

    return class_names[idx], class_names_vi[idx], confidence, predictions[0]


# =====================================
#  CHỌN NGUỒN ẢNH
option = st.radio(
    "Chọn phương thức nhập ảnh:",
    ("📁 Tải ảnh từ máy", "📷 Chụp ảnh bằng webcam"),
    horizontal=True
)

image = None

# Tải ảnh
if option == "📁 Tải ảnh từ máy":
    uploaded = st.file_uploader("Tải ảnh lá lúa:", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        image = Image.open(uploaded)

# Webcam
elif option == "📷 Chụp ảnh bằng webcam":
    captured = st.camera_input("Chụp ảnh lá lúa:")
    if captured is not None:
        image = Image.open(captured)

#  HIỂN THỊ + DỰ ĐOÁN
if image is not None:
    st.image(image, caption="Ảnh đã chọn", use_column_width=True)

    label_en, label_vi, confidence, probs = predict_image(image)

    st.success(f"🌾 **Kết quả dự đoán:** {label_vi}")
    st.info(f"🎯 **Độ tin cậy:** {confidence*100:.2f}%")

    #  BIỂU ĐỒ XÁC SUẤT
    st.subheader("📊 Xác suất dự đoán theo từng lớp bệnh")

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(class_names_vi, probs,
                  color=['#5DADE2' if c != label_vi else '#58D68D'
                         for c in class_names_vi])

    plt.xticks(rotation=20, ha='right')
    plt.ylabel("Xác suất")
    plt.title("Biểu đồ phân bố xác suất")

    for i, value in enumerate(probs):
        ax.text(i, value + 0.02, f"{value*100:.1f}%", ha='center', fontsize=9)

    st.pyplot(fig)

    #  THÔNG TIN BỆNH
    st.subheader("📖 Thông tin bệnh:")

    disease_info = {
        'bacterial_leaf_blight': "🌿 **Bệnh bạc lá:** gây cháy vàng và khô mép lá do vi khuẩn *Xanthomonas oryzae*.",
        'brown_spot': "🍂 **Bệnh đốm nâu:** xuất hiện đốm tròn nâu, gây giảm quang hợp.",
        'healthy': "🍀 **Lá khỏe mạnh:** màu xanh tươi, không có vết bệnh.",
        'leaf_blast': "🔥 **Bệnh đạo ôn:** có vết hình thoi, lan rộng làm chết lá.",
        'leaf_scald': "🌾 **Bệnh khô vằn:** xuất hiện vệt cháy không đều tại mép lá."
    }

    st.write(disease_info[label_en])

else:
    st.warning("⬆️ Hãy tải ảnh hoặc chụp ảnh để bắt đầu phân tích.")
