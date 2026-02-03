from typing import Optional, Dict
import os
import numpy as np
import cv2
import config
import onnxruntime as ort
from insightface.app import FaceAnalysis
from insightface.utils.face_align import norm_crop


def _l2_normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(v)
    if n < eps:
        return v.astype(np.float32)
    return (v / n).astype(np.float32)


class AdaFaceONNX:
    """AdaFace ONNX embedding extractor.

    Assumptions (match enroll_adaface_pg.py):
    - input: 1x3x112x112
    - RGB
    - float32 normalized with (img - 127.5) / 128.0
    - output: 1xD embedding
    """
    def __init__(self, model_path: str, providers=None):
        model_path = config.ADAFACE_MODEL_PATH
        if not model_path or not os.path.exists(model_path):
            raise FileNotFoundError(f"AdaFace ONNX not found: {model_path}")
        if providers is None:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.sess = ort.InferenceSession(model_path, providers=providers)
        self.in_name = self.sess.get_inputs()[0].name
        self.out_name = self.sess.get_outputs()[0].name

    @staticmethod
    def preprocess(face_bgr_112: np.ndarray) -> np.ndarray:
        img = cv2.cvtColor(face_bgr_112, cv2.COLOR_BGR2RGB).astype(np.float32)
        img = (img - 127.5) / 128.0
        img = np.transpose(img, (2, 0, 1))  # CHW
        img = np.expand_dims(img, 0)        # NCHW
        return img

    def embed(self, face_bgr_112: np.ndarray) -> np.ndarray:
        inp = self.preprocess(face_bgr_112)
        emb = self.sess.run([self.out_name], {self.in_name: inp})[0]
        emb = np.asarray(emb, dtype=np.float32).reshape(-1)
        return _l2_normalize(emb)


class FaceExtractor:
    """在人框 ROI 内做人脸检测（取最大脸），返回相对坐标与 AdaFace embedding。

    返回:
      {
        'xyxy': (x1,y1,x2,y2),   # 在 person ROI 内的坐标
        'embedding': np.ndarray, # AdaFace 单位向量
        'det_score': float
      }
    """
    def __init__(self, device: str = 'cpu', adaface_model_path: Optional[str] = None):
        if device != 'cuda':
            raise ValueError("FaceExtractor必须在CUDA设备上运行")

        # 只用于“检测+关键点”，不要用它的 face.normed_embedding（那是 ArcFace）
        self.det = FaceAnalysis(name='buffalo_l',root="/workspace/insightface")
        det_size = int(getattr(config, 'FACE_DET_SIZE', 640))
        self.det.prepare(ctx_id=0, det_size=(det_size, det_size))

        # AdaFace ONNX 路径：优先参数，其次环境变量，其次 config
        if adaface_model_path is None:
            adaface_model_path = os.environ.get('ADAFACE_MODEL_PATH', None)
        if adaface_model_path is None:
            adaface_model_path = getattr(config, 'ADAFACE_MODEL_PATH', None)

        self.embedder = AdaFaceONNX(adaface_model_path)

        self.min_det_score = float(getattr(config, 'FACE_DETECT_CONF', 0.6))
        self.min_face_size = int(getattr(config, 'MIN_FACE_SIZE', 80))

    def detect_face(self, person_roi_bgr) -> Optional[Dict]:
        faces = self.det.get(person_roi_bgr)
        if not faces:
            return None

        # 取最大脸
        face = max(faces, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))

        # 质量门控
        det_score = float(getattr(face, 'det_score', 0.0))
        x1, y1, x2, y2 = [int(v) for v in face.bbox]
        w, h = x2 - x1, y2 - y1

        if det_score < self.min_det_score:
            return None
        if w < self.min_face_size or h < self.min_face_size:
            return None
        if getattr(face, 'kps', None) is None:
            return None

        # 5点对齐 -> 112x112
        aligned_112 = norm_crop(person_roi_bgr, face.kps, image_size=112)

        # AdaFace embedding（与入库一致）
        emb = self.embedder.embed(aligned_112)

        return {
            'xyxy': (x1, y1, x2, y2),
            'embedding': emb,
            'det_score': det_score,
        }
