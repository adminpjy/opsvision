import cv2, logging
import config
from opvision.multi_rtsp_handler import MultiRTSPHandler
import sys
import threading
from flask import Flask, request, jsonify, Response, render_template
import atexit
import time
import os
from urllib.parse import urlparse
import numpy as np
from io import BytesIO

# 设置ONNX Runtime日志级别
import onnxruntime as ort
ort.set_default_logger_severity(3)  # 3 = ERROR级别

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("app")

# 创建全局RTSP处理器
rtsp_handler = MultiRTSPHandler(device='cuda' if config.USE_CUDA else 'cpu')

# 创建Flask应用
app = Flask(__name__, template_folder='templates')

@app.route('/')
def index():
    """主页"""
    return render_template('index.html')

@app.route('/add_stream', methods=['POST'])
def add_stream():
    """添加RTSP流的API端点"""
    try:
        data = request.json
        camera_id = data.get('cameraID')
        rtsp_url = data.get('rtspUrl')
        # 获取可选的识别频率参数
        detect_frequency = data.get('detectFrequency')
        
        if not camera_id or not rtsp_url:
            return jsonify({'error': '缺少cameraID或rtspUrl参数'}), 400
            
        rtsp_handler.add_stream(camera_id, rtsp_url, detect_frequency)
        return jsonify({'message': f'RTSP流 {camera_id} 添加成功'}), 200
    except Exception as e:
        log.error(f"添加RTSP流时出错: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500

# 新增API端点，支持传入本地视频文件
@app.route('/v1/start', methods=['POST'])
def start_video_file():
    """启动本地视频文件处理的API端点"""
    try:
        data = request.json
        camera_id = data.get('camera_id')
        rtsp_url = data.get('rtsp_url')
        # 获取可选的识别频率参数
        detect_frequency = data.get('detectFrequency', config.DEFAULT_DETECT_FREQUENCY)
        
        if not camera_id or not rtsp_url:
            return jsonify({'error': '缺少camera_id或rtsp_url参数'}), 400
        
        # 解析URL以检查是否为本地文件
        parsed = urlparse(rtsp_url)
        if parsed.scheme == 'file':
            video_path = parsed.path
        elif rtsp_url.startswith('/'):  # 直接以/开头的路径也被视为本地文件
            video_path = rtsp_url
        else:
            # 不是文件URL，直接添加为普通流
            rtsp_handler.add_stream(camera_id, rtsp_url, detect_frequency)
            return jsonify({'message': f'RTSP流 {camera_id} 添加成功'}), 200
        
        # 检查文件是否存在
        if not os.path.exists(video_path):
            return jsonify({'error': f'视频文件不存在: {video_path}'}), 400
        
        log.info(f"开始处理视频文件: {video_path} -> {camera_id}")
        
        # 添加视频文件流
        rtsp_handler.add_stream(camera_id, video_path, detect_frequency)
        
        return jsonify({'message': f'视频文件 {camera_id} 添加成功'}), 200
    except Exception as e:
        log.error(f"处理视频文件时出错: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500

@app.route('/remove_stream', methods=['POST'])
def remove_stream():
    """移除RTSP流的API端点"""
    try:
        data = request.json
        camera_id = data.get('cameraID')
        
        if not camera_id:
            return jsonify({'error': '缺少cameraID参数'}), 400
            
        rtsp_handler.remove_stream(camera_id)
        return jsonify({'message': f'RTSP流 {camera_id} 移除成功'}), 200
    except Exception as e:
        log.error(f"移除RTSP流时出错: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500

@app.route('/status', methods=['GET'])
def status():
    """获取所有RTSP流状态的API端点"""
    try:
        status_data = rtsp_handler.get_status()
        return jsonify(status_data), 200
    except Exception as e:
        log.error(f"获取状态时出错: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500

@app.route('/video_feed/<camera_id>')
def video_feed(camera_id):
    """视频流输出端点"""
    def generate():
        while True:
            frame = rtsp_handler.get_latest_frame(camera_id)
            if frame is not None:
                # 将帧编码为JPEG格式
                ret, jpeg = cv2.imencode('.jpg', frame)
                if ret:
                    # 生成multipart响应
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')
            else:
                # 如果获取不到帧，等待一段时间再试
                time.sleep(0.1)
    
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/extract_face_embeddings', methods=['POST'])
def extract_face_embeddings():
    """从上传的图片中提取人脸特征向量"""
    try:
        # 检查是否有文件上传
        if 'image' not in request.files:
            return jsonify({'error': '缺少图片文件'}), 400
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': '未选择文件'}), 400
        
        # 将图片文件转换为numpy数组
        img_bytes = file.read()
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            return jsonify({'error': '无法解码图片'}), 400
        
        # 保存临时图片文件以供get_face_embeddings使用
        temp_path = '/tmp/temp_face_image.jpg'
        cv2.imwrite(temp_path, img)
        
        # 调用face_embeddings.py中的get_face_embeddings函数
        from face_embeddings import get_face_embeddings
        embeddings = get_face_embeddings(temp_path, num=8)
        
        # 删除临时文件
        if os.path.exists(temp_path):
            os.remove(temp_path)
        
        if embeddings is None:
            return jsonify({'error': '未检测到人脸'}), 400
        
        # 将numpy数组转换为可JSON序列化的格式
        result = []
        for emb in embeddings:
            result.append(emb.tolist())
        
        return jsonify({'embeddings': result}), 200
    except Exception as e:
        log.error(f"提取人脸特征时出错: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500

def start_api_server():
    """启动API服务器"""
    log.info("启动API服务器，监听端口5000")
    app.run(host='0.0.0.0', port=5000, threaded=True)

def main():
    # 检查命令行参数，确定是使用视频文件还是摄像头
    video_path = None
    if len(sys.argv) > 1:
        input_source = sys.argv[1]
        parsed = urlparse(input_source)
        
        if parsed.scheme == 'file':
            # 如果是file URL，转换为本地路径
            video_path = parsed.path
        elif os.path.exists(input_source):
            # 如果是本地路径
            video_path = input_source
        else:
            # 否则作为RTSP URL处理
            log.info(f"使用RTSP URL作为输入: {input_source}")
            # 添加一个默认摄像头流
            rtsp_handler.add_stream('default_cam', input_source, detect_frequency=config.DEFAULT_DETECT_FREQUENCY)
    else:
        # 启动API服务器线程
        api_thread = threading.Thread(target=start_api_server, daemon=True)
        api_thread.start()
        log.info("API服务器已启动，可通过POST /add_stream添加RTSP流")
        log.info("示例: POST http://localhost:5000/add_stream")
        log.info('{"cameraID": "cam1", "rtspUrl": "rtsp://example.com/stream", "detectFrequency": 0.1}')
        log.info("实时视频流地址: http://localhost:5000/video_feed/<camera_id>")
        log.info("Web界面地址: http://localhost:5000/")
        
        # 保持主线程运行
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            log.info("接收到退出信号")
    
    # 如果指定了视频文件，启动视频文件处理
    if video_path:
        if not os.path.exists(video_path):
            log.error(f"视频文件不存在: {video_path}")
            sys.exit(1)
        log.info(f"使用视频文件作为输入: {video_path}")
        
        # 创建视频捕获对象
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            log.error(f"无法打开视频文件: {video_path}")
            sys.exit(1)
        
        # 获取视频的FPS和总帧数
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        log.info(f"视频信息 - FPS: {fps}, 总帧数: {total_frames}")
        
        # 创建一个逻辑处理器
        from opvision.main_logic import MainLogic
        logic = MainLogic(device='cuda' if config.USE_CUDA else 'cpu', 
                         detect_frequency=config.DEFAULT_DETECT_FREQUENCY)
        
        frame_count = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    log.info("视频播放完毕")
                    break
                
                # 处理帧
                annotated_frame, alerts = logic.process(frame)
                
                # 更新默认摄像头的帧
                rtsp_handler.update_frame('default_video', annotated_frame)
                
                # 显示处理后的帧（可选）
                cv2.imshow(config.WINDOW_TITLE, annotated_frame)
                
                # 检查是否按了'q'键退出
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                
                frame_count += 1
                if frame_count % 30 == 0:  # 每30帧打印一次进度
                    log.info(f"已处理 {frame_count}/{total_frames} 帧")
        
        except KeyboardInterrupt:
            log.info("用户中断视频播放")
        finally:
            cap.release()
            cv2.destroyAllWindows()
    
    # 释放所有资源
    rtsp_handler.stop_all()

# 确保在程序退出时停止所有流
atexit.register(lambda: rtsp_handler.stop_all())

if __name__ == '__main__':
    main()