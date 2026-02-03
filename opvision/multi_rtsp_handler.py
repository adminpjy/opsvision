import cv2
import threading
import time
import logging
import config
from typing import List, Dict, Tuple
from opvision.main_logic import MainLogic

log = logging.getLogger(__name__)

class RTSPStream:
    def __init__(self, camera_id: str, rtsp_url: str, device: str = 'cpu', timeout: int = 10, detect_frequency: float = None):
        self.camera_id = camera_id
        self.rtsp_url = rtsp_url
        self.device = device
        self.timeout = config.PERSON_TIMEOUT
        # 使用传入的识别频率，如果未指定则使用默认配置
        self.detect_frequency = detect_frequency if detect_frequency is not None else config.DEFAULT_DETECT_FREQUENCY
        self.logic = MainLogic(device=device, detect_frequency=self.detect_frequency)
        self.cap = None
        self.running = False
        self.thread = None
        self.last_person_time = time.time()
        self.lock = threading.Lock()
        # 存储最新处理后的帧
        self.latest_frame = None
        # 存储上次检测结果，用于在非处理帧上显示
        self.last_detection_frame = None
        
    def start(self):
        """启动RTSP流处理"""
        self.running = True
        self.thread = threading.Thread(target=self._process_stream, args=(), daemon=True)
        self.thread.start()
        log.info(f"RTSP流 {self.camera_id} 已启动: {self.rtsp_url}")
        
    def stop(self):
        """停止RTSP流处理"""
        self.running = False
        # 先释放cap以打断阻塞的read，再等待线程退出，避免死锁
        if self.cap:
            try:
                self.cap.release()
            except Exception:
                pass
        if self.thread:
            self.thread.join(timeout=2.0)
        if self.cap:
            self.cap.release()
        log.info(f"RTSP流 {self.camera_id} 已停止")
        
    def _process_stream(self):
        """处理RTSP流的主要循环"""
        # 尝试打开RTSP流
        self.cap = cv2.VideoCapture(self.rtsp_url)
        if not self.cap.isOpened():
            log.error(f"无法打开RTSP流: {self.rtsp_url}")
            self.running = False
            return
            
        # 设置缓冲区大小以减少延迟
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        # detect_frequency 是“秒/次”，应乘以 fps 而不是相除
        process_interval = max(1, int(round(fps * self.detect_frequency))) if fps > 0 else 3
        frame_count = 0
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                log.warning(f"无法读取RTSP流: {self.rtsp_url}")
                # 尝试重新连接
                time.sleep(1)
                self.cap.open(self.rtsp_url)
                continue
                
            frame_count += 1
            # 无论是否进行AI检测，都更新最新帧
            # 如果需要进行AI检测
            if frame_count % process_interval == 0:
                try:
                    # 处理帧
                    annotated, alerts = self.logic.process(frame)
                    
                    # 更新最新帧为处理后的帧
                    with self.lock:
                        self.latest_frame = annotated.copy()
                        self.last_detection_frame = annotated.copy()
                    
                    # 检查是否检测到人（有跟踪到的人或者识别结果）
                    person_detected = self.logic.last_person_present or any(
                        alert['type'] in ['authorized', 'unauthorized_entry'] for alert in alerts
                    )
                    
                    if person_detected:
                        self.last_person_time = time.time()
                        # 打印检测到的警报
                        for alert in alerts:
                            log.info(f"Camera {self.camera_id}: {alert}")
                    
                    # 检查是否超时
                    current_time = time.time()
                    if current_time - self.last_person_time > self.timeout:
                        log.info(f"RTSP流 {self.camera_id} 超时退出（{self.timeout}秒内未检测到人）")
                        break
                        
                except Exception as e:
                    log.error(f"处理RTSP流 {self.camera_id} 时出错: {e}", exc_info=True)
            else:
                # 即使不处理，也要确保有帧更新
                # 使用上一次的检测结果来更新帧
                try:
                    if self.last_detection_frame is not None:
                        # 使用上一次的检测结果帧作为最新帧
                        with self.lock:
                            self.latest_frame = self.last_detection_frame.copy()
                    else:
                        # 如果没有检测结果，则至少应用基础标注（如火焰烟雾检测）
                        annotated, _ = self.logic.process(frame, only_visualization=True)
                        with self.lock:
                            self.latest_frame = annotated.copy()
                            self.last_detection_frame = annotated.copy()
                except Exception as e:
                    log.error(f"更新RTSP流 {self.camera_id} 的帧时出错: {e}", exc_info=True)
                
        self.running = False

    def get_latest_frame(self):
        """获取最新处理后的帧"""
        with self.lock:
            if self.latest_frame is not None:
                return self.latest_frame.copy()
            return None

    def update_frame(self, frame):
        """更新当前帧（用于视频文件处理）"""
        with self.lock:
            self.latest_frame = frame.copy()
            self.last_detection_frame = frame.copy()


class MultiRTSPHandler:
    def __init__(self, device: str = 'cpu', timeout: int = 10, detect_frequency: float = None):
        self.device = device
        self.timeout = config.PERSON_TIMEOUT
        # 使用传入的识别频率，如果未指定则使用默认配置
        self.detect_frequency = detect_frequency if detect_frequency is not None else config.DEFAULT_DETECT_FREQUENCY
        self.streams = {}
        self.lock = threading.Lock()
        
    def add_stream(self, camera_id: str, rtsp_url: str, detect_frequency: float = None):
        """添加一个新的RTSP流"""
        old_stream = None
        with self.lock:
            if camera_id in self.streams:
                log.warning(f"Camera ID {camera_id} 已存在，正在停止旧流")
                old_stream = self.streams.pop(camera_id)
        if old_stream:
            old_stream.stop()
                
        # 使用传入的识别频率，如果未指定则使用默认配置
        freq = detect_frequency if detect_frequency is not None else self.detect_frequency
        stream = RTSPStream(camera_id, rtsp_url, self.device, self.timeout, freq)
        with self.lock:
            self.streams[camera_id] = stream
        stream.start()
            
    def remove_stream(self, camera_id: str):
        """移除一个RTSP流"""
        stream = None
        with self.lock:
            stream = self.streams.pop(camera_id, None)
        if stream:
            stream.stop()
            log.info(f"已移除RTSP流: {camera_id}")
                
    def get_status(self) -> Dict:
        """获取所有流的状态"""
        self._cleanup_stopped_streams()
        with self.lock:
            status = {}
            for camera_id, stream in self.streams.items():
                status[camera_id] = {
                    'rtsp_url': stream.rtsp_url,
                    'running': stream.running,
                    'last_person_time': stream.last_person_time,
                    'time_since_last_person': time.time() - stream.last_person_time,
                    'detect_frequency': stream.detect_frequency
                }
            return status
            
    def get_latest_frame(self, camera_id: str):
        """获取指定摄像头的最新帧"""
        with self.lock:
            if camera_id in self.streams:
                return self.streams[camera_id].get_latest_frame()
            return None
            
    def update_frame(self, camera_id: str, frame):
        """更新指定摄像头的帧（用于视频文件处理）"""
        with self.lock:
            if camera_id not in self.streams:
                # 如果摄像头不存在，创建一个虚拟流
                # 这样可以在没有实际RTSP流的情况下显示视频文件
                self.streams[camera_id] = RTSPStream(
                    camera_id, 
                    f"file://{camera_id}", 
                    self.device, 
                    self.timeout, 
                    self.detect_frequency
                )
            self.streams[camera_id].update_frame(frame)
            
    def stop_all(self):
        """停止所有RTSP流"""
        with self.lock:
            camera_ids = list(self.streams.keys())
        for camera_id in camera_ids:
            self.remove_stream(camera_id)

    def _cleanup_stopped_streams(self):
        """移除已经停止运行的流，避免/status显示陈旧信息"""
        with self.lock:
            stale_ids = [cid for cid, stream in self.streams.items() if not stream.running]
        for cid in stale_ids:
            self.remove_stream(cid)
