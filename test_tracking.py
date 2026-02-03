#!/usr/bin/env python3
"""
测试人形跟踪功能
"""
import cv2
import sys
import os
sys.path.append('/workspace')

from opvision.person_detector import PersonDetector
from opvision.person_tracker import PersonTrackerWithIOU
import config

def test_tracking():
    # 初始化检测器和跟踪器
    detector = PersonDetector(config.PERSON_MODEL, device='cuda' if config.USE_CUDA else 'cpu', conf=config.PERSON_CONF)
    tracker = PersonTrackerWithIOU(max_disappeared=30, min_iou=0.3)
    
    # 尝试打开摄像头或视频文件
    video_path = sys.argv[1] if len(sys.argv) > 1 else 0  # 支持传入视频路径或摄像头索引
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"无法打开视频源: {video_path}")
        return
    
    print("开始测试人形跟踪功能...")
    print("按 'q' 键退出")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("无法读取视频帧，退出...")
            break
            
        # 检测人形
        detections = detector.detect(frame)
        persons, _ = detector.split_person_and_props(detections)
        
        # 使用跟踪器处理检测结果
        tracked_persons = tracker.update(persons)
        
        # 在帧上绘制跟踪结果
        for person in tracked_persons:
            x1, y1, x2, y2 = person['xyxy']
            track_id = person['track_id']
            conf = person['conf']
            
            # 绘制边界框和跟踪ID
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"ID: {track_id} Conf: {conf:.2f}", 
                       (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # 显示帧
        cv2.imshow("Person Tracking Test", frame)
        
        # 按 'q' 键退出
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("测试完成")


if __name__ == "__main__":
    test_tracking()