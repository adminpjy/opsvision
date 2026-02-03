# """
# Standalone AdaFace recognizer (ONNX) without改动现有代码。

# 功能：
# - 从白名单目录提取 AdaFace embedding（检测+对齐用 FaceAnalysis buffalo_l）
# - 对输入图片做同样流程，输出最相似人员与相似度

# 用法示例：
#   python -m opvision.adaface_recognizer_cli --whitelist ./whitelist --image 2.jpg \
#       --model /workspace/modesl/adaface_ir50.onnx

# 可选：--capture 把检测+识别结果图保存到 tmp/adaface_out.jpg
# """

# import argparse
# import os
# from typing import List, Tuple
# import cv2
# import numpy as np
# from insightface.app import FaceAnalysis
# from insightface.utils import face_align

# from opvision.adaface_onnx import AdaFaceONNX


# class AdaFaceRecognizerONNX:
#     def __init__(self, model_path: str, whitelist_dir: str, det_size: int = 640):
#         self.embedder = AdaFaceONNX(model_path=model_path)
#         self.det = FaceAnalysis(name="buffalo_l")
#         self.det.prepare(ctx_id=0, det_size=(det_size, det_size))
#         self.names, self.feats = self._load_whitelist(whitelist_dir)

#     def _extract_face_feat(self, img) -> Tuple[np.ndarray, dict]:
#         faces = self.det.get(img)
#         if not faces:
#             return None, {}
#         face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0]) * (f.bbox[3]-f.bbox[1]))
#         if face.kps is None:
#             return None, {}
#         aligned = face_align.norm_crop(img, face.kps, image_size=112)
#         feat = self.embedder.embed(aligned)
#         if feat is None:
#             return None, {}
#         return feat, {"bbox": face.bbox.astype(int), "kps": face.kps}

#     def _load_whitelist(self, folder: str) -> Tuple[List[str], np.ndarray]:
#         names, feats = [], []
#         for fn in os.listdir(folder):
#             if not fn.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
#                 continue
#             path = os.path.join(folder, fn)
#             img = cv2.imread(path)
#             if img is None:
#                 continue
#             feat, _ = self._extract_face_feat(img)
#             if feat is not None:
#                 names.append(os.path.splitext(fn)[0])
#                 feats.append(feat)
#         if not feats:
#             raise RuntimeError(f"白名单为空或未检测到人脸: {folder}")
#         feats = np.vstack(feats)
#         names = np.array(names)
#         uniq_names, uniq_feats = [], []
#         for uname in np.unique(names):
#             idxs = np.where(names == uname)[0]
#             mean_feat = np.mean(feats[idxs], axis=0)
#             mean_feat = mean_feat / (np.linalg.norm(mean_feat) + 1e-9)
#             uniq_names.append(uname)
#             uniq_feats.append(mean_feat)
#         return uniq_names, np.vstack(uniq_feats)

#     def identify(self, feat: np.ndarray) -> Tuple[str, float]:
#         sims = np.dot(self.feats, feat)
#         idx = int(np.argmax(sims))
#         return self.names[idx], float(sims[idx])


# def main():
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--model", default="/workspace/modesl/adaface_ir50.onnx", help="AdaFace ONNX path")
#     ap.add_argument("--whitelist", required=True, help="Whitelist image folder")
#     ap.add_argument("--image", required=True, help="Query image")
#     ap.add_argument("--det-size", type=int, default=640, help="Face detection input size")
#     ap.add_argument("--capture", help="Optional path to save annotated result")
#     args = ap.parse_args()

#     recognizer = AdaFaceRecognizerONNX(args.model, args.whitelist, det_size=args.det_size)

#     img = cv2.imread(args.image)
#     if img is None:
#         raise FileNotFoundError(f"无法读取图片: {args.image}")

#     feat, meta = recognizer._extract_face_feat(img)
#     if feat is None:
#         raise RuntimeError("未在输入图片中检测到有效人脸")

#     name, sim = recognizer.identify(feat)
#     print(f"Best match: {name}, sim={sim:.3f}")

#     if args.capture:
#         if meta.get("bbox") is not None:
#             x1,y1,x2,y2 = meta["bbox"]
#             cv2.rectangle(img, (x1,y1), (x2,y2), (0,255,0), 2)
#             cv2.putText(img, f"{name} {sim:.2f}", (x1, max(0,y1-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
#         cv2.imwrite(args.capture, img)
#         print(f"Saved annotated image to {args.capture}")


# if __name__ == "__main__":
#     main()
