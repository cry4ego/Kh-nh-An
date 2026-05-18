import torch
import torchvision

model = torchvision.models.mobilenet_v2(weights="MobileNet_V2_Weights.IMAGENET1K_V1")
model.eval()

dummy_input = torch.randn(1, 3, 224, 224)

torch.onnx.export(
    model,
    dummy_input,
    "mobilenetv2_fp32.onnx",
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    opset_version=18,  # Opset 18 vẫn hoạt động tốt với exporter cũ
    dynamo=False       # Quan trọng: dùng backend TorchScript cũ
)

print(" Đã xuất mobilenetv2_fp32.onnx")