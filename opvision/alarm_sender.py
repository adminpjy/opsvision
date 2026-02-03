import os
import cv2
import time
from typing import Dict, Optional, List, Tuple
from collections import defaultdict, deque
import threading


class AlarmSender:
    """
    报警发送器类，负责处理识别结果并保存最清晰的图像
    每个 track_id 的每种类型只比对前5次，取最佳图像保存，之后不再处理
    使用内存队列减少磁盘IO，每个track_id单独处理
    支持自动超时处理不足5次的图像
    """
    def __init__(self, save_dir: str = "./snapshots", max_comparison: int = 5, 
                 person_scale_factor: float = 0.5, timeout_seconds: int = 30):
        """
        初始化报警发送器
        
        Args:
            save_dir: 保存快照的目录
            max_comparison: 每个 track_id 每种类型的最大比对次数
            person_scale_factor: person人体在图像中的比例因子，用于调试
            timeout_seconds: 超时时间（秒），超过此时间没有新数据则自动处理
        """
        self.save_dir = save_dir
        self.max_comparison = max_comparison
        self.person_scale_factor = person_scale_factor
        self.timeout_seconds = timeout_seconds
        
        # 创建子目录
        for subdir in ['person', 'faceknown', 'faceunknown']:
            os.makedirs(os.path.join(self.save_dir, subdir), exist_ok=True)
        
        # 存储每个类别的最佳匹配 {(category, id): (max_sim, image_path)}
        self.best_images = {}
        
        # 记录每个 track_id 的处理状态 {track_id: {'person': count, 'faceknown': count, 'faceunknown': count}}
        self.track_status = defaultdict(lambda: defaultdict(int))
        
        # 记录已完成处理的track_id类别 {(track_id, category): True}
        self.completed_track_categories = set()
        
        # 内存队列存储最近5次的结果 {track_id: {category: deque([(obj_type, similarity, image_data, bbox, timestamp, pid)])}}
        self.image_queues = defaultdict(lambda: defaultdict(lambda: deque(maxlen=max_comparison)))
        
        # 记录每个track_id-category的最后活动时间 {track_id: {category: last_activity_time}}
        self.last_activity_times = defaultdict(lambda: defaultdict(float))
        
        # 记录每个track_id-category是否正在等待超时处理
        self.pending_timeout_processing = set()
        
        # 线程锁，确保线程安全
        self.lock = threading.Lock()
        
        # 启动后台监控线程
        self.monitor_thread = threading.Thread(target=self._monitor_inactive_tracks, daemon=True)
        self.monitor_thread.start()

    def send_alarm(self, track_id: int, obj_type: str, similarity: float, frame, 
                   bbox: tuple, pid: str = "unknown", full_body_roi=None):
        """
        发送报警信息，处理并保存最清晰的图像
        
        Args:
            track_id: 跟踪ID
            obj_type: 对象类型（person, face等）
            similarity: 相似度
            frame: 当前帧的完整图像
            bbox: 边界框 (x1, y1, x2, y2)
            pid: 识别出的ID，如果是已知人员则非unknown
            full_body_roi: 整个人体ROI，如果有的话
        """
        with self.lock:
            # 确定保存类别
            if obj_type == "person" or obj_type == "person_det":
                category = "person"
                roi_img = frame
            elif obj_type == "face":
                if pid != "unknown":
                    category = "faceknown"
                else:
                    category = "faceunknown"
                roi_img = frame
            else:
                # 默认为人脸未知
                category = "faceunknown"
                roi_img = frame
            
            # 检查此track_id的此类别是否已完成处理
            track_cat_key = (track_id, category)
            if track_cat_key in self.completed_track_categories:
                # print(f"Track {track_id} 的 {category} 类别已完成处理，跳过")
                return
            
            # 增加处理计数
            self.track_status[track_id][category] += 1
            current_count = self.track_status[track_id][category]
            
            # 将图像数据加入内存队列
            timestamp = time.time()
            self.image_queues[track_id][category].append((obj_type, similarity, frame.copy(), bbox, int(timestamp), pid))
            
            # 更新最后活动时间
            self.last_activity_times[track_id][category] = timestamp
            
            # print(f"添加到队列 - Track ID: {track_id}, Category: {category}, "
            #       f"相似度: {similarity:.3f}, 队列长度: {len(self.image_queues[track_id][category])}")
            
            # 检查是否已达到最大比对次数
            if current_count >= self.max_comparison:
                # 标记此track_id的此类别已完成处理
                self.completed_track_categories.add(track_cat_key)
                
                # 处理队列中的最佳图像并保存
                self._process_queue_and_save(track_id, category)
                
                #print(f"完成处理 - Track ID: {track_id}, Category: {category}，"
                #       f"已处理 {current_count} 次，不再接受新图像")
            else:
                # 如果不是第一次添加，则取消之前的超时处理（如果有）
                pending_key = (track_id, category)
                if pending_key in self.pending_timeout_processing:
                    print(f"取消超时处理 - Track ID: {track_id}, Category: {category}")

    def _process_queue_and_save(self, track_id: int, category: str):
        """
        处理队列中的图像，找出最佳图像并保存
        """
        queue_items = list(self.image_queues[track_id][category])
        
        if not queue_items:
            return
        
        # 按相似度排序，找出最高分的项
        sorted_items = sorted(queue_items, key=lambda x: x[1], reverse=True)
        best_item = sorted_items[0]
        obj_type, best_similarity, best_frame, best_bbox, best_timestamp, best_pid = best_item
        
        # 生成文件名
        filename = f"{category}_{track_id}_{best_similarity:.3f}_{best_timestamp}.jpg"
        filepath = os.path.join(self.save_dir, category, filename)
        
        # 根据类别处理图像
        # if category == "person":
        #     # 根据person_scale_factor调整图像
        #     roi_img = self._adjust_person_image(best_frame, best_bbox)
        # else:  # faceknown or faceunknown
        roi_img = best_frame
        # 保存头部截取图（上半身）
        head_roi_img = self._extract_head_roi(best_frame, best_bbox)
        head_filename = f"{category}_head_{track_id}_{best_similarity:.3f}_{best_timestamp}.jpg"
        head_filepath = os.path.join(self.save_dir, category, head_filename)
        success_head = cv2.imwrite(head_filepath, head_roi_img)
        if not success_head:
            print(f"无法保存头部图像: {head_filepath}")
        
        # 保存主图像
        success = cv2.imwrite(filepath, roi_img)
        if not success:
            print(f"无法保存主图像: {filepath}")
            return
        
        # 更新最佳图像记录
        key = (category, track_id)
        self.best_images[key] = (best_similarity, filepath)
        print(f"保存最佳图像 - Track ID: {track_id}, Category: {category}, "
              f"相似度: {best_similarity:.3f}, 文件: {filename}")

    def _adjust_person_image(self, frame, bbox):
        """
        根据person_scale_factor调整person图像
        """
        h, w = frame.shape[:2]
        target_h = int(h * self.person_scale_factor)
        target_w = int(w * self.person_scale_factor)
        
        # 简单的缩放处理，可以根据需要调整逻辑
        resized = cv2.resize(frame, (target_w, target_h))
        return resized

    def _extract_head_roi(self, frame, bbox):
        """
        提取头部区域（上半身）
        """
        x1, y1, x2, y2 = bbox
        height = y2 - y1
        
        # 扩大上半身区域，向上扩展一定距离
        extended_y1 = max(0, y1 - int(height * 0.2))
        head_roi = frame[extended_y1:y2, x1:x2]
        
        return head_roi

    def _monitor_inactive_tracks(self):
        """
        后台监控线程，检查超时的track-category组合
        """
        while True:
            time.sleep(1)  # 每秒检查一次
            
            current_time = time.time()
            
            with self.lock:
                # 检查所有活跃的track-category组合
                for track_id in list(self.last_activity_times.keys()):
                    for category in list(self.last_activity_times[track_id].keys()):
                        track_cat_key = (track_id, category)
                        
                        # 如果已经完成处理，跳过
                        if track_cat_key in self.completed_track_categories:
                            continue
                            
                        # 如果正在等待超时处理，跳过
                        if track_cat_key in self.pending_timeout_processing:
                            continue
                        
                        # 检查是否超时
                        last_activity = self.last_activity_times[track_id][category]
                        if current_time - last_activity > self.timeout_seconds:
                            # 检查队列是否有数据
                            if len(self.image_queues[track_id][category]) > 0:
                                # print(f"检测到超时 - Track ID: {track_id}, Category: {category}, "
                                #       f"最后活动时间: {time.ctime(last_activity)}")
                                
                                # 添加到待处理集合
                                self.pending_timeout_processing.add(track_cat_key)
                                
                                # 在另一个线程中处理（避免阻塞监控线程）
                                process_thread = threading.Thread(
                                    target=self._handle_timeout_processing,
                                    args=(track_id, category, track_cat_key),
                                    daemon=True
                                )
                                process_thread.start()

    def _handle_timeout_processing(self, track_id: int, category: str, track_cat_key: tuple):
        """
        处理超时的track-category组合
        如果队列中当前类别的图像小于2张，则不保存直接清空，当作误报处理
        """
        time.sleep(2)  # 给一些额外时间确保没有新的数据到达
        
        with self.lock:
            # 再次确认是否超时且仍在等待处理
            if track_cat_key in self.pending_timeout_processing:
                # 标记此类别已完成处理
                self.completed_track_categories.add(track_cat_key)
                
                # 从待处理集合中移除
                self.pending_timeout_processing.discard(track_cat_key)
                
                # 检查队列中的项目数量
                queue_length = len(self.image_queues[track_id][category])
                if queue_length < 2 and category != "faceknown":
                    # 队列中图像少于2张，当作误报处理，直接清空,识别出人的除外
                    self.image_queues[track_id][category].clear()
                    print(f"超时处理 - Track ID: {track_id}, Category: {category} 队列中只有 {queue_length} 张图像，当作误报处理并清空")
                else:
                    # 队列中有足够图像，正常处理最佳图像
                    self._process_queue_and_save(track_id, category)
                    print(f"超时自动完成处理 - Track ID: {track_id}, Category: {category}，"
                          f"队列中有 {queue_length} 个项目")
    def get_best_image(self, category: str, track_id: int) -> tuple:
        """
        获取指定类别和track_id的最佳图像
        
        Args:
            category: 图像类别 (person, faceknown, faceunknown)
            track_id: 跟踪ID
            
        Returns:
            (相似度, 图像路径) 或 (None, None) 如果不存在
        """
        key = (category, track_id)
        return self.best_images.get(key, (None, None))

    def is_category_completed(self, track_id: int, category: str) -> bool:
        """
        检查指定track_id和category是否已完成处理
        
        Args:
            track_id: 跟踪ID
            category: 图像类别 (person, faceknown, faceunknown)
            
        Returns:
            如果已完成处理则返回True，否则返回False
        """
        return (track_id, category) in self.completed_track_categories

    def is_track_completed(self, track_id: int) -> bool:
        """
        检查指定track_id的所有类别是否都已完成处理
        
        Args:
            track_id: 跟踪ID
            
        Returns:
            如果所有类别都已完成处理则返回True，否则返回False
        """
        categories = ['person', 'faceknown', 'faceunknown']
        for cat in categories:
            if (track_id, cat) not in self.completed_track_categories:
                return False
        return True

    def get_remaining_items_count(self, track_id: int, category: str) -> int:
        """
        获取指定track_id和category的剩余待处理项目数量
        
        Args:
            track_id: 跟踪ID
            category: 图像类别
            
        Returns:
            剩余项目数量
        """
        return len(self.image_queues[track_id][category])

    def flush_all_queues(self):
        """
        强制处理所有队列中的剩余图像
        """
        with self.lock:
            for track_id in list(self.image_queues.keys()):
                for category in list(self.image_queues[track_id].keys()):
                    track_cat_key = (track_id, category)
                    if track_cat_key not in self.completed_track_categories:
                        if len(self.image_queues[track_id][category]) > 0:
                            self._process_queue_and_save(track_id, category)
                            self.completed_track_categories.add(track_cat_key)
                            # print(f"强制完成处理 - Track ID: {track_id}, Category: {category}")


# 全局实例
alarm_sender = AlarmSender(person_scale_factor=0.6, timeout_seconds=10)  # 设置person比例因子为0.6，超时时间为10秒


def send_alarm(track_id: int, obj_type: str, similarity: float, frame, 
               bbox: tuple, pid: str = "unknown", full_body_roi=None):
    """
    全局函数，用于发送报警信息
    
    Args:
        track_id: 跟踪ID
        obj_type: 对象类型（person, face等）
        similarity: 相似度
        frame: 当前帧的完整图像
        bbox: 边界框 (x1, y1, x2, y2)
        pid: 识别出的ID，如果是已知人员则非unknown
        full_body_roi: 整个人体ROI，如果有的话
    """
    alarm_sender.send_alarm(track_id, obj_type, similarity, frame, bbox, pid, full_body_roi)


def flush_all_queues():
    """
    强制处理所有队列中的剩余图像
    """
    alarm_sender.flush_all_queues()
