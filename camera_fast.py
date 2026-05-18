import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image
from torchvision import transforms
import time

# 1. Load model ONNX INT8
session = ort.InferenceSession("mobilenetv2_int8.onnx", providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name

# 2. Load tên lớp
with open("imagenet_classes.txt", "r", encoding="utf-8") as f:
    class_names = [line.strip() for line in f.readlines()]

# 3. Tiền xử lý giống hệt training
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

def predict(frame):
    # Chuyển BGR -> RGB -> PIL
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    # Tiền xử lý
    input_tensor = preprocess(pil_img).unsqueeze(0).numpy()
    # Suy luận
    outputs = session.run(None, {input_name: input_tensor})
    pred_id = int(np.argmax(outputs[0]))
    confidence = float(outputs[0][0][pred_id])
    return class_names[pred_id], confidence

# 4. Mở webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Không mở được webcam")
    exit()

# Tùy chọn: giảm độ phân giải để tăng FPS
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("Camera tự suy luận. Nhấn 'q' để thoát.")
last_time = time.time()
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Phân loại
    class_name, conf = predict(frame)

    # Tính FPS
    current_time = time.time()
    fps = 1 / (current_time - last_time + 1e-6)
    last_time = current_time

    # Hiển thị kết quả
    label = f"{class_name} ({conf:.2f})"
    cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("Camera Nhan dien do vat (Fast)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()