from typing import List, Dict
from ultralytics import YOLO
import os

FOOD_CLASSES  = {'apple','banana','sandwich','orange','pizza','donut','cake','hot dog'}
DRINK_CLASSES = {'bottle','cup','wine glass','bowl'}

class PersonDetector:
    """一件事：人形 + 吃/喝道具检测"""
    def __init__(self, model_pt: str, device: str = 'cpu', conf: float = 0.35):
        self.model = YOLO(model_pt)
        
        # 只对PyTorch模型（.pt文件）执行fuse()操作，ONNX等格式不支持此操作
        if model_pt.endswith(('.pt', '.pth')):
            self.model.fuse()
        
        self.device = device
        self.conf = conf
        self.names = self.model.names  # id->name

    def detect(self, bgr) -> List[Dict]:
        r = self.model.predict(bgr, conf=self.conf, verbose=False, device=self.device)[0]
        out: List[Dict] = []
        if r.boxes is None:
            return out
        for box in r.boxes:
            x1,y1,x2,y2 = [int(v) for v in box.xyxy[0].tolist()]
            conf = float(box.conf[0])
            cls  = int(box.cls[0])
            name = self.names.get(cls, str(cls)) if isinstance(self.names, dict) else str(cls)
            out.append({'xyxy':(x1,y1,x2,y2), 'conf':conf, 'cls':cls, 'name':name})
        return out

    @staticmethod
    def split_person_and_props(dets: List[Dict]):
        persons = [d for d in dets if d['name']=='person']
        props   = [d for d in dets if d['name'] in (FOOD_CLASSES|DRINK_CLASSES)]
        return persons, props