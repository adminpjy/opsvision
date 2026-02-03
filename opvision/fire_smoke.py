from typing import Optional, Dict
import os, cv2, numpy as np
import onnxruntime as ort

class FireSmokeClassifier:
    """一件事：整帧火焰/烟雾分类（常开）"""
    def __init__(self, onnx_path: Optional[str], device: str = 'cpu', thr: float = 0.7):
        self.enabled = bool(onnx_path and os.path.isfile(onnx_path))
        self.thr = thr
        if not self.enabled:
            self.sess = None; self.size = 224; self.labels = []
            return
        provs = (["CUDAExecutionProvider","CPUExecutionProvider"]
                 if device=='cuda' and "CUDAExecutionProvider" in ort.get_available_providers()
                 else ["CPUExecutionProvider"])
        self.sess = ort.InferenceSession(onnx_path, providers=provs)
        self.inp = self.sess.get_inputs()[0].name
        shp = self.sess.get_inputs()[0].shape
        self.size = int(shp[-1]) if isinstance(shp[-1], int) else 224
        outdim = self.sess.get_outputs()[0].shape[-1]
        base = ['Fire Needed Action','Normal Conditions','Smoky Environment']
        self.labels = base[:outdim]

    def predict(self, bgr) -> Optional[Dict]:
        if not self.enabled: 
            return None
        img = cv2.resize(bgr, (self.size, self.size))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)/255.0
        img = img.transpose(2,0,1)[None]
        y = self.sess.run(None, {self.inp: img})[0][0]
        if (y<0).any() or (y>1).any():
            ex = np.exp(y - np.max(y)); prob = ex/np.sum(ex)
        else:
            prob = y
        k = int(np.argmax(prob))
        return {'label': self.labels[k], 'prob': float(prob[k])}
