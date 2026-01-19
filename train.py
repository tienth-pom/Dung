import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
import time

# THÔNG SỐ CƠ BẢN
IMG_SIZE = 256
BATCH_SIZE = 32
EPOCHS = 1000

train_dir = "dataset/train"
val_dir = "dataset/val"

# TĂNG CƯỜNG DỮ LIỆU
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    zoom_range=0.2,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_data = train_datagen.flow_from_directory(
    train_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

val_data = val_datagen.flow_from_directory(
    val_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

# MẶC ĐỊNH MÔ HÌNH MOBILE NET V2
base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)
base_model.trainable = False  # đóng băng các lớp đầu

# XÂY DỰNG MÔ HÌNH
model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dropout(0.3),
    Dense(128, activation='relu'),
    Dense(5, activation='softmax')
])

model.compile(
    optimizer=Adam(1e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# HUẤN LUYỆN + ĐO THỜI GIAN
start = time.time()
history = model.fit(
    train_data,
    epochs=EPOCHS,
    validation_data=val_data
)
end = time.time()

print(f" Thời gian huấn luyện: {(end - start)/60:.2f} phút")

# LƯU MÔ HÌNH
model.save("sodo.h5")
print(" Đã lưu mô hình sodo.h5")

# VẼ BIỂU ĐỒ KẾT QUẢ
plt.figure(figsize=(10,5))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title("Độ chính xác huấn luyện và kiểm thử")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.savefig("training_result.png")
plt.show()
