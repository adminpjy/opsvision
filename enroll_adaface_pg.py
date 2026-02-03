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
    app = FaceAnalysis(name="buffalo_l")  # det is independent; name mainly chooses default pack
    app.prepare(ctx_id=ctx_id, det_size=det_size)
    return app


def detect_and_align_one(app: FaceAnalysis, img_bgr: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Returns aligned face (112x112 BGR) and det_score.
    Picks the largest face in the image.
    Raises ValueError if no face.
    """
    faces = app.get(img_bgr)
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
    return aligned, det_score


# -----------------------------
# DB insert
# -----------------------------
def insert_embeddings_pg(worker_id: str, embeddings: List[np.ndarray]) -> int:
    sql = "INSERT INTO public.t_worker_face_vector (worker_id, vector) VALUES (%s, %s)"
    rows = [(worker_id, to_pgvector_literal(e)) for e in embeddings]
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
    ap.add_argument("--raw-only", action="store_true", help="only insert embedding from original aligned face")
    ap.add_argument("--seed", type=int, default=42, help="random seed")
    ap.add_argument("--ctx-id", type=int, default=0, help="GPU ctx_id for insightface (0 for first GPU, -1 for CPU)")
    ap.add_argument("--min-det-score", type=float, default=0.6, help="min det_score gate for enrollment crop")
    ap.add_argument("--det-size", type=str, default="640,640", help="det_size for SCRFD, e.g. 640,640 or 320,320")
    args = ap.parse_args()

    if not args.raw_only and (args.num < 5 or args.num > 10):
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
    aligned_face, det_score = detect_and_align_one(app, img)
    if det_score < args.min_det_score:
        raise RuntimeError(f"det_score too low ({det_score:.3f} < {args.min_det_score}). 请换更清晰的入库图或调高det_size。")

    # 3) create degraded variants based on aligned face (更可控；保证都是“脸”)
    if args.raw_only:
        faces_to_embed = [aligned_face]
    else:
        cfg = DegradeConfig()
        faces_to_embed = [aligned_face]  # also include the clean aligned sample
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
    if args.raw_only:
        print(f"[INFO] det_score={det_score:.3f}, stored raw={len(embeddings)} vector")
    else:
        print(f"[INFO] det_score={det_score:.3f}, stored clean+degraded={len(embeddings)} vectors")


if __name__ == "__main__":
    main()
