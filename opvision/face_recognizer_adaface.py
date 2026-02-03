import numpy as np
from typing import Tuple
import config

class FaceRecognizer:
    """一件事：白名单相似度匹配（与 AdaFace embedding 对齐）"""

    def __init__(self, device: str = 'cuda', use_db: bool = True):
        # 这里不再加载 insightface 的 ArcFace（buffalo_l），避免和 AdaFace 混用
        if device != 'cuda':
            raise ValueError("FaceRecognizer必须在CUDA设备上运行")

        self.person_ids = []
        self.person_feats = []
        if use_db:
            self.person_ids, self.person_feats = self._load_from_db_grouped()
            if self.person_feats is None:
                raise RuntimeError("[FaceRecognizer] 从数据库加载人脸向量失败")

        # 确保底库向量都是单位向量
        if self.person_feats:
            norm_ids = []
            norm_feats = []
            for pid, feats in zip(self.person_ids, self.person_feats):
                feats = np.asarray(feats, dtype=np.float32)
                if feats.ndim == 1:
                    feats = feats.reshape(1, -1)
                if feats.size == 0:
                    continue
                norms = np.linalg.norm(feats, axis=1, keepdims=True)
                norms[norms == 0] = 1.0
                feats = feats / norms
                norm_ids.append(pid)
                norm_feats.append(feats)
            self.person_ids = norm_ids
            self.person_feats = norm_feats

    def identify(self, face_embedding: np.ndarray, quality: str = 'high') -> Tuple[str, float]:
        """识别人脸，返回最匹配的人员ID和相似度（cosine）"""
        if not self.person_feats or face_embedding is None:
            return 'unknown', 0.0

        face_embedding = np.asarray(face_embedding, dtype=np.float32).reshape(-1)
        n = np.linalg.norm(face_embedding)
        if n == 0:
            return 'unknown', 0.0
        face_embedding = face_embedding / n

        agg_method = getattr(config, 'FACE_AGG_METHOD', 'max')
        topk = int(getattr(config, 'FACE_AGG_TOPK', 3))
        min_hit = int(getattr(config, 'FACE_MIN_HIT', 1))
        thr = float(getattr(config, 'FACE_DETECT_CONF', 0.30 if quality == 'high' else 0.25))
        hit_thr = getattr(config, 'FACE_HIT_THRESHOLD', None)
        if hit_thr is None:
            hit_thr = thr

        person_names = []
        person_scores = []
        person_hits = {}
        for name, feats in zip(self.person_ids, self.person_feats):
            if feats.shape[1] != face_embedding.shape[0]:
                continue
            sims = np.dot(feats, face_embedding)
            if sims.size == 0:
                continue
            if agg_method == 'topk_mean':
                k = min(max(topk, 1), sims.size)
                topk_vals = np.partition(sims, -k)[-k:]
                score = float(np.mean(topk_vals))
            elif agg_method == 'mean':
                score = float(np.mean(sims))
            else:
                score = float(np.max(sims))
            person_names.append(name)
            person_scores.append(score)
            if min_hit > 1:
                person_hits[name] = int(np.sum(sims >= hit_thr))

        if not person_scores:
            return 'unknown', 0.0

        scores = np.asarray(person_scores, dtype=np.float32)
        best_idx = int(np.argmax(scores))
        sim = float(scores[best_idx])
        best_match_name = person_names[best_idx]

        margin = float(getattr(config, 'FACE_TOP2_MARGIN', 0.0))

        if margin > 0.0 and len(scores) >= 2:
            top2_idx = np.argpartition(scores, -2)[-2:]
            top2_scores = scores[top2_idx]
            sim_second = float(top2_scores.min())
            if (sim - sim_second) < margin:
                return 'unknown', sim

        if sim > thr:
            if min_hit > 1 and person_hits.get(best_match_name, 0) < min_hit:
                return 'unknown', sim
            return best_match_name, sim

        return 'unknown', sim

    def _load_whitelist(self, whitelist_dir: str):
        # 你当前工程若不用本地白名单，可不实现；保持接口以兼容旧代码
        return [], None

    def _load_from_db_grouped(self):
        """从PostgreSQL数据库加载人脸向量（pgvector），按人员聚合"""
        person_to_vecs = {}
        try:
            import psycopg2
            from psycopg2.extras import RealDictCursor
        except ImportError:
            print('[FaceRecognizer] 缺少 psycopg2 依赖，请安装: pip install psycopg2-binary')
            return [], None

        try:
            conn = psycopg2.connect(
                host=getattr(config, 'DB_HOST', None),
                port=getattr(config, 'DB_PORT', 5432),
                dbname=getattr(config, 'DB_NAME', None),
                user=getattr(config, 'DB_USER', None),
                password=getattr(config, 'DB_PASSWORD', None),
            )
            with conn:
                with conn.cursor(cursor_factory=RealDictCursor) as cursor:
                    cursor.execute('SELECT worker_id, vector FROM public.t_worker_face_vector')
                    rows = cursor.fetchall()

                    for row in rows:
                        worker_id = row.get('worker_id')
                        vector_val = row.get('vector')
                        if vector_val is None:
                            continue

                        try:
                            if isinstance(vector_val, str):
                                s = vector_val.strip().strip('[]')
                                vec = np.fromstring(s, dtype=np.float32, sep=',')
                            else:
                                vec = np.asarray(vector_val, dtype=np.float32).reshape(-1)

                            if vec.size > 0:
                                person_to_vecs.setdefault(worker_id, []).append(vec)
                        except Exception as e:
                            print(f"[FaceRecognizer] 解析向量失败 worker_id={worker_id}: {e}")

        except Exception as e:
            print(f"[FaceRecognizer] 连接数据库出错: {e}")
            return [], None
        finally:
            try:
                conn.close()
            except Exception:
                pass

        if person_to_vecs:
            person_ids = []
            person_feats = []
            for worker_id, vecs in person_to_vecs.items():
                if not vecs:
                    continue
                try:
                    feats = np.vstack(vecs)
                except ValueError:
                    dims = [v.shape[0] for v in vecs if v.ndim == 1]
                    if not dims:
                        continue
                    dim = max(set(dims), key=dims.count)
                    filtered = [v for v in vecs if v.ndim == 1 and v.shape[0] == dim]
                    if not filtered:
                        continue
                    feats = np.vstack(filtered)
                person_ids.append(worker_id)
                person_feats.append(feats)
            return person_ids, person_feats
        return [], []
