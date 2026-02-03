import onnx
from insightface.model_zoo import get_model
model = get_model('arcface_r100_v1', download=True)
model.export_onnx('arcface_r100.onnx')
