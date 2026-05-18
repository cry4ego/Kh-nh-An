from onnxruntime.quantization import quantize_dynamic, QuantType

quantize_dynamic(
    "mobilenetv2_fp32.onnx",
    "mobilenetv2_int8.onnx",
    weight_type=QuantType.QInt8
)

print("Đã lượng tử hóa thành mobilenetv2_int8.onnx")