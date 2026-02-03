import time, cv2
from collections import deque
import numpy as np
import config
from typing import List, Dict, Tuple
import logging

# 导入各种检测器和识别器类
from opvision.person_detector import PersonDetector          # 人形检测器
from opvision.face_extractor_adaface import FaceExtractor    # 人脸提取器
from opvision.face_recognizer_adaface import FaceRecognizer  # 人脸识别器
from opvision.fire_smoke import FireSmokeClassifier         # 火焰烟雾分类器
from opvision.eating_drinking import EatingDrinking         # 吃喝行为检测器
from opvision.person_tracker import PersonTrackerByteTrack  # 人员跟踪器（基于ByteTrack算法）
from opvision.alarm_sender import AlarmSender

# 全局模型实例，供所有线程共享，避免重复加载模型
_global_models = {}

def get_shared_models(device: str = 'cpu', use_db: bool = True):
    """
    获取共享的模型实例，避免重复加载模型
    
    Args:
        device: 设备类型，默认为'cpu'
        use_db: 是否使用数据库，默认为True
    
    Returns:
        返回指定设备上的模型实例字典
    """
    global _global_models
    # 如果指定设备上还没有模型实例，则创建新实例
    if device not in _global_models:
        # 检查设备类型，要求使用CUDA设备
        if device != 'cuda':
            raise ValueError("所有模型必须在CUDA设备上运行")
            
        # 创建各类模型实例
        detector = PersonDetector(config.PERSON_MODEL, device=device, conf=config.PERSON_CONF)  # 人形检测器
        face_extractor = FaceExtractor(device=device)                                         # 人脸特征提取器
        face_recognizer = FaceRecognizer(device=device, use_db=use_db)                       # 人脸识别器
        
        # 根据配置决定是否创建火焰烟雾检测器
        fire_smoke = None
        if config.ENABLE_FIRE_SMOKE_DETECTION:
            fire_smoke = FireSmokeClassifier(config.FIRE_SMOKE_ONNX, device=device, thr=config.FIRE_THR)
        
        # 根据配置决定是否创建吃喝检测器（同时也用于吸烟检测）
        eating_drinking = None
        if config.ENABLE_EATING_DRINKING_DETECTION or config.ENABLE_SMOKING_DETECTION:
            eating_drinking = EatingDrinking(prop_conf=config.PROP_CONF)
        
        # 将创建的模型实例存储到全局字典中
        _global_models[device] = {
            'detector': detector,           # 人形检测器
            'face_extractor': face_extractor,  # 人脸提取器
            'face_recognizer': face_recognizer, # 人脸识别器
            'fire_smoke': fire_smoke,       # 火焰烟雾检测器
            'eating_drinking': eating_drinking  # 吃喝/吸烟检测器
        }
    
    # 返回指定设备上的模型实例
    return _global_models[device]


class MainLogic:
    """主逻辑类：整合人形检测→人脸提取→人脸识别→行为检测（吃喝/吸烟）等功能；火焰/烟雾检测常开"""
    def __init__(self, device: str = 'cpu', use_db: bool = True, detect_frequency: float = 0.1):
        """
        初始化主逻辑类
        
        Args:
            device: 运行设备，默认为'cpu'
            use_db: 是否使用数据库进行人脸识别，默认为True
            detect_frequency: 检测频率（秒），表示每隔多长时间处理一帧
        """
        # 检查设备类型，要求使用CUDA设备
        if device != 'cuda':
            raise ValueError("所有模型必须在CUDA设备上运行")
        
        # 获取共享模型实例
        models = get_shared_models(device, use_db)
        self.detector = models['detector']           # 人形检测器
        self.face_extractor = models['face_extractor']  # 人脸特征提取器
        self.face_recognizer = models['face_recognizer'] # 人脸识别器
        self.fire_smoke = models['fire_smoke']       # 火焰烟雾检测器
        self.eating_drinking = models['eating_drinking'] # 吃喝/吸烟检测器
        
        # 识别频率，单位秒，表示每隔多长时间处理一帧
        self.detect_frequency = detect_frequency
        self.last_process_time = 0

        # 初始化人形跟踪器（ByteTrack），用于跨帧跟踪同一个人
        cfg_fps = int(getattr(config, 'BYTE_TRACK_FPS', 0))
        if cfg_fps <= 0 and self.detect_frequency > 0:
            # 如果没有配置FPS且有检测频率设置，则根据检测频率计算FPS
            cfg_fps = max(1, int(round(1.0 / self.detect_frequency)))
        # 创建ByteTrack跟踪器实例
        self.tracker = PersonTrackerByteTrack(frame_rate=cfg_fps if cfg_fps > 0 else 30)
        # self.snapshot_manager = SnapshotManager()
        
        # 设置日志记录器
        self.logger = logging.getLogger(__name__)
        
        # 标记当前帧是否有人形，供上层超时逻辑使用
        self.last_person_present = False
        
        # 跟踪日志状态（每个 track 只记录一次关键日志）
        self.track_log_state: Dict[int, Dict] = {}
        # 跟踪日志的生存时间（秒）
        self.track_log_ttl = float(getattr(config, 'TRACK_LOG_TTL_SEC', 300))

        # 用于存储每个跟踪ID的人脸信息
        self.track_face_buf = {}  # track_id -> deque[(emb, det_score, face_size, ts)]
        # 每个跟踪ID存储的最大人脸数量
        self.track_buf_maxlen = int(getattr(config, "TRACK_FACE_BUF_MAXLEN", 20))
        # 触发人脸识别所需的最小人脸数量
        self.track_min_buf = int(getattr(config, "TRACK_MIN_BUF", 8))
        # 人脸识别采样频率（每N次采样进行一次识别）
        self.track_recog_every = int(getattr(config, "TRACK_RECOG_EVERY_N", 3))
        # 记录每个跟踪ID的识别计数器
        self.track_recog_counter = {}
        # 投票窗口大小（用于稳定识别结果）
        self.track_vote_window = int(getattr(config, "TRACK_VOTE_WINDOW", 5))
        # 投票通过所需的最小相同ID数量
        self.track_vote_min = int(getattr(config, "TRACK_VOTE_MIN", 3))

        self.alarm_sender = AlarmSender()


    def process(self, frame, only_visualization=False) -> Tuple[any, List[Dict]]:
        """
        处理单帧图像，执行人形检测、人脸识别、行为检测等功能
        
        Args:
            frame: 输入的视频帧
            only_visualization: 是否只进行可视化而不执行检测
            
        Returns:
            返回处理后的帧和警报列表
        """
        # 注意：检测频率由上层控制，这里不再做时间节流，避免画面无框
        
        # 获取帧的尺寸
        H, W = frame.shape[:2]
        # 复制原始帧
        raw_frame = frame.copy()
        # 获取当前时间戳
        now = time.time()
        # 存储检测到的警报信息
        alerts: List[Dict] = []

        # 1) 人形 + 道具检测（一次推理）
        # 如果不是仅可视化模式，则执行人形检测
        dets = self.detector.detect(frame) if not only_visualization else []
        # 分离人形和道具检测结果
        persons, props = self.detector.split_person_and_props(dets) if not only_visualization else ([], [])
        # 过滤掉不符合条件的人形框
        if persons:
            persons = [p for p in persons if self._valid_person_box(p, H, W)]

        # 2) 使用跟踪器处理人员检测结果，实现跨帧跟踪
        tracked_persons = self.tracker.update(persons) if not only_visualization else []

        # 3) 火焰/烟雾检测（根据配置决定是否检测）
        if config.ENABLE_FIRE_SMOKE_DETECTION and self.fire_smoke and not only_visualization:
            # 执行火焰烟雾预测
            fs = self.fire_smoke.predict(frame)
            # 如果检测到火焰或烟雾且置信度超过阈值
            if fs and fs['prob'] >= config.FIRE_THR:
                # 添加火焰烟雾警报
                alerts.append({'type':'fire_smoke', 'label':fs['label'], 'prob':round(fs['prob'],3), 'ts':now})
                # 在帧上显示火焰烟雾检测结果
                cv2.putText(frame, f"{fs['label'].upper()} {fs['prob']:.2f}", (20,40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 3)
                # 记录日志
                self.logger.info(f"检测到{fs['label']}，置信度: {fs['prob']:.3f}")

        # 4) 人脸提取 + 识别；5) 吃/喝判定；6) 可视化
        for p in tracked_persons:  # 使用跟踪后的结果
            # 提取边界框坐标
            x1,y1,x2,y2 = p['xyxy']
            # 获取跟踪ID
            track_id = p['track_id']
            # 提取感兴趣区域（ROI）
            roi = frame[max(0,y1):min(H,y2), max(0,x1):min(W,x2)]
            # 初始化人员ID和相似度
            pid, sim = 'unknown', 0.0
            # 判断是否来自缓存数据
            from_cache = bool(p.get('from_cache', False))
            # 获取消失帧数
            disappeared = int(p.get('disappeared', 0))
            # 获取人员检测置信度
            person_conf = p['conf']
            # 如果来自缓存且消失帧数超过限制，则跳过
            if from_cache and disappeared > getattr(config, 'TRACKER_DRAW_CACHE_FRAMES', 0):
                continue

            

            # 获取或初始化跟踪状态
            state = self.track_log_state.get(track_id)
            if state is None:
                # 初始化跟踪状态，包括日志标记和投票队列
                state = {
                    'logged_stranger': False,      # 是否已记录陌生人为一次
                    'logged_no_match': False,      # 是否已记录无匹配
                    'logged_auth': False,          # 是否已记录认证成功
                    'last_pid': 'unknown',         # 上次识别的ID
                    'last_sim': 0.0,               # 上次相似度
                    'last_seen': now,              # 最后看到的时间
                    'vote_pid': deque(maxlen=self.track_vote_window)  # 投票队列
                }
                self.track_log_state[track_id] = state
            # 更新最后看到的时间
            state['last_seen'] = now

            face = None
            # 如果不是来自缓存数据
            if not from_cache:
                # 检测人脸
                face = self.face_extractor.detect_face(roi)
                
                # 如果检测到人脸且不是仅可视化模式
                if face is not None and not only_visualization:
                    # 获取人脸边界框坐标
                    fx1,fy1,fx2,fy2 = face['xyxy']
                    # 如果配置了显示人脸框，则绘制
                    if config.SHOW_FACE_BOX:
                        cv2.rectangle(frame, (fx1+x1,fy1+y1), (fx2+x1,fy2+y1), (255,255,0), 2)

                    # 计算人脸宽高
                    face_w, face_h = fx2 - fx1, fy2 - fy1
                    # 获取检测分数
                    det_score = float(face.get('det_score', 0.0))
                    # 如果人脸检测分数和尺寸符合要求
                    if det_score >= getattr(config, "FACE_DETECT_CONF", 0.6) and \
                       min(face_w, face_h) >= getattr(config, "MIN_FACE_SIZE", 80):
                        # 获取或创建人脸缓冲区
                        buf = self.track_face_buf.get(track_id)
                        if buf is None:
                            buf = deque(maxlen=self.track_buf_maxlen)
                            self.track_face_buf[track_id] = buf
                        # 将人脸嵌入向量、检测分数、人脸尺寸和时间戳添加到缓冲区
                        buf.append((face['embedding'], det_score, min(face_w, face_h), now))

                    # 增加识别计数器
                    c = self.track_recog_counter.get(track_id, 0) + 1
                    self.track_recog_counter[track_id] = c
                    # 确定识别频率
                    recog_every = max(1, self.track_recog_every)
                    # 判断是否需要执行识别
                    do_recog = (c % recog_every == 0)

                    # 标记是否进行了识别
                    did_recog = False
                    # 潜在的识别ID
                    pending_pid = None
                    # 获取人脸缓冲区
                    buf = self.track_face_buf.get(track_id)
                    # 如果需要识别且缓冲区满足最小要求
                    if do_recog and buf is not None and len(buf) >= self.track_min_buf:
                        did_recog = True
                        # 获取聚合TOP-K参数
                        topk = int(getattr(config, "TRACK_AGG_TOPK", 5))
                        k = min(max(topk, 1), len(buf))
                        # 按检测分数和人脸尺寸排序，取前K个
                        items = sorted(list(buf), key=lambda x: (x[1], x[2]), reverse=True)[:k]
                        # 堆叠嵌入向量
                        embs = np.stack([it[0] for it in items], axis=0)
                        # 计算平均嵌入向量
                        agg = np.mean(embs, axis=0).astype(np.float32)
                        # L2归一化
                        norm = np.linalg.norm(agg)
                        if norm > 1e-12:
                            agg /= norm

                        # 执行人脸识别
                        pid, sim = self.face_recognizer.identify(agg)
                        # 如果识别出有效ID
                        if pid != 'unknown':
                            pending_pid = pid
                            # 推送的图片也放到队列中投票
                            self.alarm_sender.send_alarm(track_id, 'face', sim, raw_frame, (x1,y1,x2,y2),pid)
                            # 获取投票队列
                            vote = state.get('vote_pid')
                            if vote is None:
                                vote = deque(maxlen=self.track_vote_window)
                                state['vote_pid'] = vote
                            # 将识别结果添加到投票队列
                            vote.append(pid)
                            # 如果投票结果达到最小要求
                            if vote.count(pid) >= self.track_vote_min:
                                # 更新最后识别的PID和相似度
                                state['last_pid'] = pid
                                state['last_sim'] = sim
                                # 如果尚未记录认证成功日志
                                if not state['logged_auth']:
                                    # 记录认证成功的日志
                                    self.logger.info(f"识别成功: work_id={pid}, track_id={track_id}, det_score={det_score:.3f}, sim={sim:.3f}")
                                    self.alarm_sender.send_alarm(track_id, 'face', sim, raw_frame, (x1,y1,x2,y2),pid)
                                    state['logged_auth'] = True
                            else:
                                # 如果投票不足，则仍视为未知
                                pid = 'unknown'

                    # 若已识别成功，不再记录"无此人"，并保持上次识别结果显示
                    if state.get('logged_auth'):
                        # 使用之前认证成功的ID和相似度
                        pid = state.get('last_pid', 'unknown')
                        sim = float(state.get('last_sim', 0.0))
                        #推送到队列中查找最佳脸部
                        # self.alarm_sender.send_alarm(track_id, 'face', det_score, raw_frame, (x1,y1,x2,y2),pid)
                        # 在帧上显示认证成功的信息
                        cv2.putText(frame, f"ID:{track_id} {pid} {sim:.2f}", (x1, max(0,y1-25)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
                    else:
                        # 如果进行了识别但没有找到匹配的ID
                        if did_recog and pending_pid is None:
                            # 如果尚未记录"无匹配"日志
                            if not state['logged_no_match']:
                                # 记录"数据库中无此人"的日志
                                self.logger.info(f"数据库中无此人: track_id={track_id}, det_score={det_score:.3f}, sim={sim:.3f}")
                                
                                state['logged_no_match'] = True
                        # 在帧上显示未知用户的信息
                        cv2.putText(frame, f"ID:{track_id} Unknown {sim:.2f}", (x1, max(0,y1-25)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
                        
                        if det_score > 0.65:
                            self.alarm_sender.send_alarm(track_id, 'face', det_score, raw_frame, (x1,y1,x2,y2))
                else:
                    # 只有人形、未检测到人脸：记录一次人形
                    if not state['logged_stranger'] and not state['logged_no_match'] and not state['logged_auth']:
                        self.logger.info(f"人形: track_id={track_id}, person_conf={person_conf:.3f}")
                        # alerts.append({'type':'stranger','id':'unknown','ts':now, 'track_id': track_id})
                        state['logged_stranger'] = True
                        
                    # 为了截取更清晰的图，此处推送
                    if person_conf > 0.6:
                        self.alarm_sender.send_alarm(track_id, 'person', person_conf, raw_frame, (x1,y1,x2,y2))
                    # 使用之前的状态信息
                    pid = state.get('last_pid', 'unknown')
                    sim = float(state.get('last_sim', 0.0))
            else:
                # 来自缓存帧的数据，直接沿用上次识别结果
                pid = state.get('last_pid', 'unknown')
                sim = float(state.get('last_sim', 0.0))

            # 根据配置决定是否进行吃喝或吸烟检测
            act = None
            if (config.ENABLE_EATING_DRINKING_DETECTION or config.ENABLE_SMOKING_DETECTION) and \
               self.eating_drinking and not only_visualization:
                # 推断人员行为
                act = self.eating_drinking.infer(p, props)
                if act:
                    # 检查是否为吸烟行为
                    if config.ENABLE_SMOKING_DETECTION and 'smoking' in act.lower():
                        # 添加吸烟警报
                        alerts.append({'type':act,'id':pid,'ts':now, 'track_id': track_id})
                        # 记录吸烟检测日志
                        self.logger.info(f"检测到吸烟行为，涉及人员: {pid if pid != 'unknown' else '未知'}，Track ID: {track_id}")
                    # 检查是否为吃喝行为
                    elif config.ENABLE_EATING_DRINKING_DETECTION and ('eating' in act.lower() or 'drinking' in act.lower()):
                        # 添加吃喝警报
                        alerts.append({'type':act,'id':pid,'ts':now, 'track_id': track_id})
                        # 记录吃喝检测日志
                        self.logger.info(f"检测到吃/喝行为，涉及人员: {pid if pid != 'unknown' else '未知'}，Track ID: {track_id}")
                    elif not config.ENABLE_SMOKING_DETECTION and not config.ENABLE_EATING_DRINKING_DETECTION:
                        # 如果都禁用了，则不添加到alerts
                        act = None

            # 可视化人员框和跟踪ID
            # 根据识别结果选择颜色：绿色表示已识别，红色表示未知
            color = (0,255,0) if pid!='unknown' else (0,0,255)
            # 构建标签文本
            label = f"ID:{track_id} {'OK:'+str(pid) if pid!='unknown' else 'UNK'}"
            # 绘制人员边界框
            cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
            # 在框上方显示标签
            cv2.putText(frame, label, (x1, max(0,y1-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # 道具可视化（便于调试）
        for pr in props:
            x1,y1,x2,y2 = pr['xyxy']
            cv2.rectangle(frame, (x1,y1), (x2,y2), (255,165,0), 2)
            cv2.putText(frame, pr['name'], (x1, max(0,y1-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,165,0), 1)

        # 记录当前帧是否存在人员（无论是否识别成功），供上层做超时判定
        if tracked_persons:
            # 过滤可见的人员（非缓存或在缓存显示范围内）
            visible = [
                p for p in tracked_persons
                if (not p.get('from_cache', False)) or p.get('disappeared', 0) <= getattr(config, 'TRACKER_DRAW_CACHE_FRAMES', 0)
            ]
            self.last_person_present = len(visible) > 0
        else:
            self.last_person_present = False

        # 清理过期的跟踪日志状态
        if self.track_log_state:
            # 找出过期的跟踪ID
            stale_ids = [tid for tid, st in self.track_log_state.items() if now - st.get('last_seen', now) > self.track_log_ttl]
            # 删除过期的跟踪状态及相关数据
            for tid in stale_ids:
                del self.track_log_state[tid]
                if tid in self.track_face_buf:
                    del self.track_face_buf[tid]
                if tid in self.track_recog_counter:
                    del self.track_recog_counter[tid]

        # if not only_visualization:
        #     active_track_ids = [p['track_id'] for p in tracked_persons]
            # self.snapshot_manager.cleanup(active_track_ids, now)

        # 返回处理后的帧和警报列表
        return frame, alerts

    def _valid_person_box(self, p: Dict, H: int, W: int) -> bool:
        """
        验证人形边界框是否有效
        
        Args:
            p: 包含边界框信息的字典
            H: 图像高度
            W: 图像宽度
            
        Returns:
            如果边界框有效返回True，否则返回False
        """
        x1, y1, x2, y2 = p['xyxy']
        w = max(1, x2 - x1)  # 宽度
        h = max(1, y2 - y1)  # 高度
        
        # 检查边界框尺寸是否小于最小值
        if w < getattr(config, 'MIN_PERSON_BOX', 0) or h < getattr(config, 'MIN_PERSON_BOX', 0):
            return False
        
        # 检查边界框面积比例是否小于最小值
        area_ratio = (w * h) / float(max(1, W * H))
        if area_ratio < getattr(config, 'MIN_PERSON_AREA_RATIO', 0.0):
            return False
        
        # 检查长宽比是否在合理范围内
        aspect = h / float(w)
        if aspect < getattr(config, 'MIN_PERSON_ASPECT', 0.0) or aspect > getattr(config, 'MAX_PERSON_ASPECT', 999.0):
            return False
        
        # 边界框有效
        return True