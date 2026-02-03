"""
AdaFace ONNX inference helper.

Expected model: /workspace/modesl/adaface_ir50.onnx (default from user).
Input: aligned RGB/BGR face crop 112x112, float32.
Output: L2-normalized embedding (512 dim for ir50).
"""

import os
from typing import Optional
import numpy as np
import onnxruntime as ort


class AdaFaceONNX:
    def __init__(self, model_path: str = "/workspace/modesl/adaface_ir50.onnx", providers: Optional[list] = None):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"AdaFace ONNX not found: {model_path}")
        sess_opts = ort.SessionOptions()
        # 默认优先 GPU，再回退 CPU
        if providers is None:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.session = ort.InferenceSession(model_path, sess_options=sess_opts, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    @staticmethod
    def preprocess(img: np.ndarray) -> np.ndarray:
        """
        img: 112x112, BGR or RGB uint8
        returns: (1,3,112,112) float32 normalized
        """
        if img.dtype != np.float32:
            img = img.astype(np.float32)
        # BGR->RGB if needed (assume input BGR from cv2)
        img = img[..., ::-1]
        img = img / 255.0
        img = (img - 0.5) / 0.5
        img = np.transpose(img, (2, 0, 1))  # HWC->CHW
        return np.expand_dims(img, axis=0).astype(np.float32)

    def embed(self, aligned_face_bgr: np.ndarray) -> Optional[np.ndarray]:
        if aligned_face_bgr is None:
            return None
        inp = self.preprocess(aligned_face_bgr)
        feat = self.session.run([self.output_name], {self.input_name: inp})[0]
        if feat is None:
            return None
        feat = feat.reshape(-1)
        norm = np.linalg.norm(feat) + 1e-9
        return feat / norm
