from fastapi import FastAPI, File, UploadFile
from PIL import Image
import numpy as np
import onnxruntime as ort
import io
from torchvision import transforms

app = FastAPI()

# Load model ONNX INT8
session = ort.InferenceSession("mobilenetv2_int8.onnx", providers=["CPUExecutionProvider"])

def preprocess_image(file_bytes):
    image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    return transform(image).unsqueeze(0).numpy()

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    input_data = preprocess_image(await file.read())
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: input_data})
    pred_id = int(np.argmax(outputs[0]))
    confidence = float(outputs[0][0][pred_id])
    return {"class_id": pred_id, "confidence": confidence}