import numpy as np
import cv2
import config
from types import SimpleNamespace
from ultralytics.trackers.byte_tracker import BYTETracker
from typing import List, Dict, Tuple
from scipy.optimize import linear_sum_assignment
import time

class _Detections:
    """Lightweight detection container compatible with Ultralytics BYTETracker."""
    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray):
        self.xyxy = xyxy
        self.conf = conf
        self.cls = cls
        # xywh in center format
        if xyxy.size == 0:
            self.xywh = xyxy.reshape(0, 4)
        else:
            x1, y1, x2, y2 = [xyxy[:, i] for i in range(4)]
            w = x2 - x1
            h = y2 - y1
            cx = x1 + w * 0.5
            cy = y1 + h * 0.5
            self.xywh = np.stack([cx, cy, w, h], axis=1)

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, idx):
        return _Detections(self.xyxy[idx], self.conf[idx], self.cls[idx])


class PersonTrackerByteTrack:
    """ByteTrack 跟踪器封装，输出与主逻辑一致的结构。"""
    def __init__(self, frame_rate: int = 30):
        args = SimpleNamespace(
            track_high_thresh=float(getattr(config, 'BYTE_TRACK_HIGH_THRESH', 0.25)),
            track_low_thresh=float(getattr(config, 'BYTE_TRACK_LOW_THRESH', 0.1)),
            new_track_thresh=float(getattr(config, 'BYTE_TRACK_NEW_THRESH', 0.25)),
            track_buffer=int(getattr(config, 'BYTE_TRACK_BUFFER', 60)),
            match_thresh=float(getattr(config, 'BYTE_TRACK_MATCH_THRESH', 0.8)),
            fuse_score=bool(getattr(config, 'BYTE_TRACK_FUSE_SCORE', True)),
            tracker_type='bytetrack',
        )
        self.tracker = BYTETracker(args=args, frame_rate=frame_rate)
        self._track_id_map = {}
        self._last_ts_ns = 0
        self._ts_seq = 0

    def _new_track_id(self) -> int:
        # Use a timestamp-based ID for uniqueness across tracks.
        ts = time.time_ns()
        if ts == self._last_ts_ns:
            self._ts_seq += 1
        else:
            self._last_ts_ns = ts
            self._ts_seq = 0
        return ts + self._ts_seq

    def update(self, detections: List[Dict]) -> List[Dict]:
        if not detections:
            results = self.tracker.update(_Detections(np.zeros((0, 4), dtype=np.float32),
                                                      np.zeros((0,), dtype=np.float32),
                                                      np.zeros((0,), dtype=np.float32)))
            return self._to_tracks(results)

        xyxy = np.array([d['xyxy'] for d in detections], dtype=np.float32)
        conf = np.array([d.get('conf', 0.0) for d in detections], dtype=np.float32)
        cls = np.array([d.get('cls', 0) for d in detections], dtype=np.float32)
        dets = _Detections(xyxy, conf, cls)
        results = self.tracker.update(dets)
        return self._to_tracks(results)

    def _to_tracks(self, results: np.ndarray) -> List[Dict]:
        tracks = []
        if results is None or len(results) == 0:
            return tracks
        for row in results:
            x1, y1, x2, y2, track_id, score, cls, _idx = row.tolist()
            raw_id = int(track_id)
            mapped_id = self._track_id_map.get(raw_id)
            if mapped_id is None:
                mapped_id = self._new_track_id()
                self._track_id_map[raw_id] = mapped_id
            tracks.append({
                'xyxy': (int(x1), int(y1), int(x2), int(y2)),
                'track_id': int(mapped_id),
                'conf': float(score),
                'name': 'person'
            })
        return tracks
