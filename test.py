import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from tkinter import Tk, filedialog
from PIL import Image
import matplotlib.pyplot as plt

#  TẢI MÔ HÌNH ĐÃ HUẤN LUYỆN
model = tf.keras.models.load_model("sodo.h5")

classes_en = [
    'bacterial_leaf_blight',
    'brown_spot',
    'healthy',
    'leaf_blast',
    'leaf_scald'
]

classes_vi = [
    'Bệnh bạc lá (Bacterial Leaf Blight)',
    'Bệnh đốm nâu (Brown Spot)',
    'Lá khỏe mạnh (Healthy)',
    'Bệnh đạo ôn (Leaf Blast)',
    'Bệnh khô vằn (Leaf Scald)'
]

#  CHỌN ẢNH TỪ MÁY
Tk().withdraw()
img_path = filedialog.askopenfilename(
    title="Chọn ảnh lá lúa cần dự đoán",
    filetypes=[("Image files", "*.jpg *.jpeg *.png")]
)

if not img_path:
    print(" Bạn chưa chọn ảnh nào!")
    exit()

#  TIỀN XỬ LÝ ẢNH
IMG_SIZE = 256

img = Image.open(img_path)
img_resized = img.resize((IMG_SIZE, IMG_SIZE))
x = np.array(img_resized) / 255.0
x = np.expand_dims(x, axis=0)

#  DỰ ĐOÁN
pred = model.predict(x)
class_idx = np.argmax(pred)
confidence = pred[0][class_idx] * 100

pred_class_vi = classes_vi[class_idx]

#  IN KẾT QUẢ
print(f" Ảnh: {img_path}")
print(f" Kết quả: {pred_class_vi}")
print(f" Độ tin cậy: {confidence:.2f}%")

#  HIỂN THỊ ẢNH + BIỂU ĐỒ
plt.figure(figsize=(11, 5))

# --- CỘT 1: ẢNH GỐC ---
plt.subplot(1, 2, 1)
plt.imshow(img)
plt.axis("off")
plt.title(
    f"{pred_class_vi}\nĐộ tin cậy: {confidence:.2f}%",
    fontsize=11, color="green"
)

# --- CỘT 2: BIỂU ĐỒ XÁC SUẤT ---
plt.subplot(1, 2, 2)
bars = plt.bar(classes_vi, pred[0],
               color=['#5DADE2' if i != class_idx else '#58D68D'
                      for i in range(len(classes_vi))])
plt.xticks(rotation=30, ha='right', fontsize=9)
plt.ylabel("Xác suất dự đoán", fontsize=10)
plt.title("Phân bố xác suất theo từng lớp", fontsize=11)

# Hiển thị phần trăm trên từng cột
for bar, val in zip(bars, pred[0]):
    plt.text(bar.get_x() + bar.get_width()/2,
             val,
             f"{val*100:.1f}%",
             ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.show()
