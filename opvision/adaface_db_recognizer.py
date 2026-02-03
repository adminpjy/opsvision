# """
# Standalone AdaFace ONNX + DB 向量比对（不改现有 ArcFace 流程）。

# 功能：
# - 从 PostgreSQL 读取人脸向量（假定向量已由 AdaFace 生成，表结构与原 ArcFace 相同：t_worker_face_vector(worker_id, vector)）
# - 使用 FaceAnalysis 做检测/对齐，AdaFace ONNX 做特征抽取
# - 在视频帧（RTSP 或本地视频）上进行识别与可视化
# """

# import os
# import time
# import numpy as np
# import cv2
# import psycopg2
# from typing import List, Dict, Tuple, Optional
# from insightface.app import FaceAnalysis
# from insightface.utils import face_align

# import config
# from opvision.adaface_onnx import AdaFaceONNX


# class AdaFaceDBRecognizer:
#     def __init__(self,
#                  model_path: str = "/workspace/modesl/adaface_ir50.onnx",
#                  det_size: int = 640):
#         # 检测 + 关键点
#         self.det_app = FaceAnalysis(name="buffalo_l")
#         self.det_app.prepare(ctx_id=0 if config.USE_CUDA else -1, det_size=(det_size, det_size))
#         # AdaFace 推理
#         self.embedder = AdaFaceONNX(model_path=model_path)
#         # 底库
#         self.names, self.feats = self._load_from_db()

#     # ---- DB 与向量处理 ----
#     def _load_from_db(self) -> Tuple[List[str], Optional[np.ndarray]]:
#         names, feats = [], []
#         try:
#             conn = psycopg2.connect(
#                 host=config.DB_HOST,
#                 port=config.DB_PORT,
#                 dbname=config.DB_NAME,
#                 user=config.DB_USER,
#                 password=config.DB_PASSWORD
#             )
#             cur = conn.cursor()
#             cur.execute("SELECT worker_id, vector FROM t_worker_face_vector")
#             rows = cur.fetchall()
#             for worker_id, vector_str in rows:
#                 if vector_str:
#                     try:
#                         if isinstance(vector_str, str):
#                             vector = np.fromstring(vector_str.strip('[]'), dtype=float, sep=',')
#                         else:
#                             vector = np.array(vector_str, dtype=np.float32)
#                         vector = vector.astype(np.float32)
#                         norm = np.linalg.norm(vector)
#                         if norm > 1e-6:
#                             vector = vector / norm
#                             names.append(worker_id)
#                             feats.append(vector)
#                     except Exception as e:
#                         print(f"[AdaFaceDBRecognizer] 解析向量失败 worker_id={worker_id}: {e}")
#         except Exception as e:
#             print(f"[AdaFaceDBRecognizer] 连接数据库失败: {e}")
#         if feats:
#             feats = np.vstack(feats)
#             return names, feats
#         return [], None

#     # ---- 识别主流程 ----
#     def process_frame(self, frame) -> Tuple[np.ndarray, List[Dict]]:
#         if frame is None:
#             return frame, []
#         h, w = frame.shape[:2]
#         faces = self.det_app.get(frame)
#         results: List[Dict] = []
#         if not faces:
#             return frame, results

#         for f in faces:
#             x1, y1, x2, y2 = [int(v) for v in f.bbox]
#             if f.det_score < config.FACE_DETECT_CONF:
#                 continue
#             if (x2 - x1) < config.MIN_FACE_SIZE or (y2 - y1) < config.MIN_FACE_SIZE:
#                 continue
#             if f.kps is None:
#                 continue
#             aligned = face_align.norm_crop(frame, f.kps, image_size=112)
#             emb = self.embedder.embed(aligned)
#             if emb is None or self.feats is None:
#                 pid, sim = "unknown", 0.0
#             else:
#                 pid, sim = self._identify(emb)

#             # 可视化
#             color = (0, 255, 0) if pid != "unknown" else (0, 0, 255)
#             label = f"{pid} {sim:.2f}"
#             cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
#             cv2.putText(frame, label, (x1, max(0, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
#             results.append({"id": pid, "sim": round(sim, 3), "bbox": [x1, y1, x2, y2], "det": float(f.det_score)})
#         return frame, results

#     def _identify(self, emb: np.ndarray) -> Tuple[str, float]:
#         sims = np.dot(self.feats, emb)
#         if sims.size == 0:
#             return "unknown", 0.0
#         if sims.size >= 2:
#             top2 = np.argsort(sims)[-2:]
#             best, second = top2[-1], top2[-2]
#             if sims[best] - sims[second] < config.FACE_TOP2_MARGIN:
#                 return "unknown", float(sims[best])
#         best_idx = int(np.argmax(sims))
#         sim = float(sims[best_idx])
#         thr = config.FACE_SIMILARITY_THRESHOLD
#         if sim >= thr:
#             return self.names[best_idx], sim
#         return "unknown", sim


# def demo_rtsp(rtsp_url: str,
#               model_path: str = "/workspace/modesl/adaface_ir50.onnx",
#               det_size: int = 640,
#               window: str = "AdaFace RTSP"):
#     recog = AdaFaceDBRecognizer(model_path=model_path, det_size=det_size)
#     cap = cv2.VideoCapture(rtsp_url)
#     if not cap.isOpened():
#         raise RuntimeError(f"无法打开视频流: {rtsp_url}")
#     try:
#         while True:
#             ret, frame = cap.read()
#             if not ret:
#                 break
#             annotated, results = recog.process_frame(frame)
#             cv2.imshow(window, annotated)
#             if cv2.waitKey(1) & 0xFF == ord('q'):
#                 break
#     finally:
#         cap.release()
#         cv2.destroyAllWindows()


# if __name__ == "__main__":
#     import argparse
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--rtsp", required=True, help="RTSP URL 或视频文件路径")
#     ap.add_argument("--model", default="/workspace/modesl/adaface_ir50.onnx")
#     ap.add_argument("--det-size", type=int, default=640)
#     args = ap.parse_args()
#     demo_rtsp(args.rtsp, model_path=args.model, det_size=args.det_size)
