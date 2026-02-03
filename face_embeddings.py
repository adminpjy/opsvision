import argparse
import os
import random
import time
from dataclasses import dataclass
from typing import List, Tuple, Optional

import cv2
import numpy as np
import psycopg2
import onnxruntime as ort

# InsightFace utilities
from insightface.app import FaceAnalysis
from insightface.utils.face_align import norm_crop
import config


work_id = 2010652712108728322
# -----------------------------
# Utils: vector formatting for pgvector
# -----------------------------
def to_pgvector_literal(vec: np.ndarray) -> str:
    # pgvector accepts: '[0.1, 0.2, ...]'
    vec = vec.astype(np.float32).reshape(-1)
    return "[" + ",".join(f"{x:.8f}" for x in vec.tolist()) + "]"


def l2_normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(v)
    if n < eps:
        return v
    return v / n


# -----------------------------
# Degradation augmentation
# -----------------------------
@dataclass
class DegradeConfig:
    # downscale factors (smaller => more degraded)
    min_scale: float = 0.45
    max_scale: float = 0.85

    # blur kernel size (odd), sigma range
    blur_prob: float = 0.8
    blur_ksizes: Tuple[int, ...] = (3, 5)
    blur_sigma_min: float = 0.2
    blur_sigma_max: float = 1.2

    # gaussian noise
    noise_prob: float = 0.9
    noise_sigma_min: float = 2.0
    noise_sigma_max: float = 10.0

    # contrast reduction (alpha < 1 reduces contrast)
    contrast_prob: float = 0.9
    contrast_alpha_min: float = 0.65
    contrast_alpha_max: float = 0.90
    contrast_beta_min: float = -10.0  # brightness shift
    contrast_beta_max: float = 10.0

    # optional jpeg compression
    jpeg_prob: float = 0.5
    jpeg_q_min: int = 40
    jpeg_q_max: int = 80


def degrade_image(img_bgr: np.ndarray, cfg: DegradeConfig, rng: random.Random) -> np.ndarray:
    """
    Input: BGR uint8
    Output: BGR uint8 degraded
    """
    out = img_bgr.copy()
    h, w = out.shape[:2]

    # 1) Downscale + upscale (simulate low-res)
    scale = rng.uniform(cfg.min_scale, cfg.max_scale)
    nh, nw = max(16, int(h * scale)), max(16, int(w * scale))
    out_small = cv2.resize(out, (nw, nh), interpolation=cv2.INTER_AREA)
    out = cv2.resize(out_small, (w, h), interpolation=cv2.INTER_LINEAR)

    # 2) Blur
    if rng.random() < cfg.blur_prob:
        k = rng.choice(cfg.blur_ksizes)
        sigma = rng.uniform(cfg.blur_sigma_min, cfg.blur_sigma_max)
        out = cv2.GaussianBlur(out, (k, k), sigmaX=sigma, sigmaY=sigma)

    # 3) Noise
    if rng.random() < cfg.noise_prob:
        sigma = rng.uniform(cfg.noise_sigma_min, cfg.noise_sigma_max)
        noise = rng.normalvariate(0, sigma)  # just to touch rng
        # generate noise map using numpy for speed
        nmap = np.random.normal(0, sigma, out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + nmap, 0, 255).astype(np.uint8)

    # 4) Lower contrast (+ small brightness shift)
    if rng.random() < cfg.contrast_prob:
        alpha = rng.uniform(cfg.contrast_alpha_min, cfg.contrast_alpha_max)
        beta = rng.uniform(cfg.contrast_beta_min, cfg.contrast_beta_max)
        out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    # 5) JPEG compression (optional)
    if rng.random() < cfg.jpeg_prob:
        q = rng.randint(cfg.jpeg_q_min, cfg.jpeg_q_max)
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), int(q)]
        ok, enc = cv2.imencode(".jpg", out, encode_param)
        if ok:
            out = cv2.imdecode(enc, cv2.IMREAD_COLOR)

    return out


# -----------------------------
# AdaFace ONNX inference
# -----------------------------
class AdaFaceONNX:
    """
    Typical AdaFace ONNX expects input: (1, 3, 112, 112), RGB, float32, normalized.
    Output: embedding (1, D)
    """
    def __init__(self, model_path: str, providers: Optional[List[str]] = None):
        if providers is None:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.sess = ort.InferenceSession(model_path, providers=providers)
        self.in_name = self.sess.get_inputs()[0].name
        self.out_name = self.sess.get_outputs()[0].name

    def preprocess(self, face_bgr_112: np.ndarray) -> np.ndarray:
        # BGR uint8 -> RGB float32
        img = cv2.cvtColor(face_bgr_112, cv2.COLOR_BGR2RGB).astype(np.float32)
        # Normalize: common ArcFace-style (img - 127.5) / 128.0
        img = (img - 127.5) / 128.0
        img = np.transpose(img, (2, 0, 1))  # CHW
        img = np.expand_dims(img, axis=0)   # NCHW
        return img

    def embed(self, face_bgr_112: np.ndarray) -> np.ndarray:
        inp = self.preprocess(face_bgr_112)
        emb = self.sess.run([self.out_name], {self.in_name: inp})[0]
        emb = emb.reshape(-1).astype(np.float32)
        emb = l2_normalize(emb)
        return emb


# -----------------------------
# Face detection + alignment (SCRFD)
# -----------------------------
def build_face_analyzer(ctx_id: int = 0, det_size: Tuple[int, int] = (640, 640)) -> FaceAnalysis:
    """
    FaceAnalysis default det model is SCRFD in insightface.
    """
    app = FaceAnalysis(name='buffalo_l',root="/workspace/insightface")
    app.prepare(ctx_id=ctx_id, det_size=det_size)
    return app


def detect_and_align_one(app: FaceAnalysis, img_bgr: np.ndarray, save_path: str = None) -> Tuple[np.ndarray, float]:
    """
    Returns aligned face (112x112 BGR) and det_score.
    Picks the largest face in the image.
    Raises ValueError if no face.
    """
    faces = app.get(img_bgr)
    
    # 检查是否有多个脸
    if len(faces) > 1:
        raise ValueError(f"检测到多张脸 ({len(faces)}张)，请确保图片中只有一个人脸。")
    
    if not faces:
        raise ValueError("No face detected.")

    # pick largest bbox
    def area(f):
        x1, y1, x2, y2 = f.bbox
        return (x2 - x1) * (y2 - y1)

    faces = sorted(faces, key=area, reverse=True)
    f = faces[0]

    kps = f.kps  # (5,2)
    det_score = float(getattr(f, "det_score", 0.0))

    # norm_crop returns RGB by default? In insightface it's based on cv2 warpAffine, keep same channels.
    aligned = norm_crop(img_bgr, kps, image_size=112)  # output BGR 112x112
    
    # 保存检测到的脸部图像
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        cv2.imwrite(save_path, aligned)
        print(f"已保存检测到的脸部图像: {save_path}")
    
    return aligned, det_score


# -----------------------------
# External API: get 8 face embeddings from image
# -----------------------------
def get_face_embeddings(image_path: str, num: int = 8) -> Optional[List[np.ndarray]]:
    """
    从给定图片中提取人脸特征向量
    :param image_path: 图片路径
    :param num: 要生成的特征向量数量，默认为8
    :return: 包含特征向量的列表，如果检测不到人脸则返回None
    """
    model_path = "/workspace/models/adaface_ir50.onnx"
    
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    # 加载图片
    img = cv2.imread(image_path)
    if img is None:
        raise RuntimeError(f"Failed to read image: {image_path}")
    
    # 初始化人脸分析器
    app = build_face_analyzer(ctx_id=0, det_size=(640, 640))
    
    try:
        # 生成保存路径
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        save_dir = os.path.join(os.path.dirname(image_path), "extracted_faces")
        save_path = os.path.join(save_dir, f"{base_name}_extracted_face.jpg")
        
        # 检测并对齐人脸
        aligned_face, det_score = detect_and_align_one(app, img, save_path)
        if det_score < 0.6:  # 使用默认的最低置信度
            print(f"Warning: Detection score too low ({det_score:.3f})")
            return None
        
        # 创建降级变体
        rng = random.Random(42)  # 固定随机种子以确保结果可重现
        np.random.seed(42)
        cfg = DegradeConfig()
        faces_to_embed = [aligned_face]  # 包括原始对齐样本
        
        # 生成降级版本
        for i in range(num - 1):
            degraded = degrade_image(aligned_face, cfg, rng)
            faces_to_embed.append(degraded)
        
        # 使用AdaFace提取特征
        embedder = AdaFaceONNX(model_path)
        embeddings = []
        for face112 in faces_to_embed:
            emb = embedder.embed(face112)
            embeddings.append(emb)
        
        return embeddings
    except ValueError as e:
        print(f"Face detection error: {e}")
        return None


# -----------------------------
# DB insert
# -----------------------------
def insert_embeddings_pg(worker_id: str, embeddings: List[np.ndarray]) -> int:
    # 转换 worker_id 为整数类型（匹配表结构 int8）
    try:
        worker_id_int = int(worker_id)
    except (TypeError, ValueError):
        raise ValueError(f"Invalid worker_id format: {worker_id}. Must be convertible to integer.")
    
    # 修改 SQL 语句：只插入必要字段，其他使用默认值
    sql = """
    INSERT INTO public.t_worker_face_vector (
        worker_id, 
        vector,
        create_time,
        update_time
    ) VALUES (
        %s, 
        %s,
        CURRENT_TIMESTAMP,  -- 自动设置当前时间
        CURRENT_TIMESTAMP   -- 自动设置当前时间
    )
    """
    
    # 准备数据行
    rows = [(worker_id_int, to_pgvector_literal(e)) for e in embeddings]
    
    conn = psycopg2.connect(
        host=config.DB_HOST,
        port=config.DB_PORT,
        dbname=config.DB_NAME,
        user=config.DB_USER,
        password=config.DB_PASSWORD
    )
    
    try:
        with conn:
            with conn.cursor() as cur:
                cur.executemany(sql, rows)
        return len(rows)
    finally:
        conn.close()


# -----------------------------
# Main pipeline
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="path to enrollment image (1.jpg)")
    ap.add_argument("--model", required=True, help="path to AdaFace ONNX model")
    ap.add_argument("--num", type=int, default=8, help="number of degraded embeddings to store (5~10 recommended)")
    ap.add_argument("--seed", type=int, default=42, help="random seed")
    ap.add_argument("--ctx-id", type=int, default=0, help="GPU ctx_id for insightface (0 for first GPU, -1 for CPU)")
    ap.add_argument("--min-det-score", type=float, default=0.6, help="min det_score gate for enrollment crop")
    ap.add_argument("--det-size", type=str, default="640,640", help="det_size for SCRFD, e.g. 640,640 or 320,320")
    args = ap.parse_args()

    if args.num < 5 or args.num > 10:
        print("[WARN] --num建议 5~10，你现在设置为:", args.num)

    det_w, det_h = [int(x.strip()) for x in args.det_size.split(",")]

    rng = random.Random(args.seed)
    np.random.seed(args.seed)

    if not os.path.exists(args.image):
        raise FileNotFoundError(args.image)
    if not os.path.exists(args.model):
        raise FileNotFoundError(args.model)

    # 1) load image
    img = cv2.imread(args.image)
    if img is None:
        raise RuntimeError("Failed to read image: " + args.image)

    # 2) detect + align once on the ORIGINAL image (确保只取脸，不带身体)
    app = build_face_analyzer(ctx_id=args.ctx_id, det_size=(det_w, det_h))
    
    # 生成保存路径
    base_name = os.path.splitext(os.path.basename(args.image))[0]
    save_dir = os.path.join(os.path.dirname(args.image), "extracted_faces")
    save_path = os.path.join(save_dir, f"{base_name}_extracted_face.jpg")
    
    try:
        aligned_face, det_score = detect_and_align_one(app, img, save_path)
        if det_score < args.min_det_score:
            raise RuntimeError(f"det_score too low ({det_score:.3f} < {args.min_det_score}). 请换更清晰的入库图或调高det_size。")

        # 3) create degraded variants based on aligned face (更可控；保证都是"脸")
        cfg = DegradeConfig()
        faces_to_embed = [aligned_face]  # also include the clean aligned sample

        # Generate degraded versions
        for i in range(args.num - 1):
            degraded = degrade_image(aligned_face, cfg, rng)
            faces_to_embed.append(degraded)

        # 4) embed with AdaFace
        embedder = AdaFaceONNX(args.model)
        embeddings = []
        for idx, face112 in enumerate(faces_to_embed):
            emb = embedder.embed(face112)
            embeddings.append(emb)

        # 5) insert into PostgreSQL
        
        n = insert_embeddings_pg(work_id, embeddings)
        print(f"[OK] inserted {n} embeddings for worker_id={work_id}")
        print(f"[INFO] det_score={det_score:.3f}, stored clean+degraded={len(embeddings)} vectors")
    except ValueError as e:
        print(f"错误: {e}")
        return 1


if __name__ == "__main__":
    main()