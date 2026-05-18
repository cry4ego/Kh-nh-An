import cv2
import requests
import numpy as np
from torchvision import transforms
from PIL import Image
import io

# URL của server FastAPI
API_URL = "http://localhost:8000/predict"

# Preprocessing giống hệt server (Resize(256) -> CenterCrop(224) -> ToTensor -> Normalize)
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# Hàm tiền xử lý ảnh từ frame OpenCV (BGR) và gửi lên server
def classify_frame(frame):
    # Chuyển BGR sang RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    # Convert sang PIL Image
    pil_img = Image.fromarray(rgb)
    # Tiền xử lý (lấy tensor)
    img_tensor = preprocess(pil_img)
    # Chuyển tensor về ảnh PIL để encode gửi đi (có thể gửi thẳng tensor nhưng multipart yêu cầu file)
    # Cách nhanh: encode ảnh gốc thành JPEG rồi gửi, server sẽ tự preprocess lại.
    # Để tránh sai khác, ta sẽ gửi ảnh PIL đã resize/crop theo đúng pipeline, nhưng cần đảm bảo server nhận đúng định dạng.
    # Server cũng preprocess từ file upload (Resize(256), CenterCrop(224), ToTensor, Normalize),
    # nên chỉ cần gửi ảnh gốc (chưa crop), server sẽ làm phần còn lại.
    # Tuy nhiên, để đồng bộ, ta sẽ gửi frame gốc (đã resize nhẹ nếu muốn tối ưu), server sẽ xử lý.
    
    # Encode frame gốc thành JPEG
    _, img_encoded = cv2.imencode('.jpg', frame)
    # Gửi POST
    files = {'file': ('frame.jpg', img_encoded.tobytes(), 'image/jpeg')}
    try:
        resp = requests.post(API_URL, files=files, timeout=1)
        if resp.status_code == 200:
            data = resp.json()
            return data['class_id'], data['confidence']
        else:
            return None, None
    except Exception as e:
        print(f"Lỗi gửi request: {e}")
        return None, None

# Mở webcam (0 là camera mặc định)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Không mở được webcam")
    exit()

print("Đang chạy... Nhấn 'q' để thoát.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Gửi frame đi phân loại
    class_id, conf = classify_frame(frame)
    if class_id is not None:
        label = f"Class: {class_id} ({conf:.2f})"
    else:
        label = "Đang xử lý..."

    # Hiển thị lên frame
    cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow("Camera - Nhan dien do vat", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()