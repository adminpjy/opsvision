# 设备
USE_CUDA = True
DEVICE = 'cuda' if USE_CUDA else 'cpu'

# 摄像头
CAM_INDEX = 0

# 模型路径（按你的脚本风格，易替换）
PERSON_MODEL = './models/yolo11s.onnx'          # 人形+道具（吃/喝）
SMOKING_MODEL = './models/smoking.pt'
FIRE_SMOKE_ONNX = './models/fire.onnx'   # 非量化 ONNX；留空则禁用
FACE_DETECTOR_PATH = './models/yolov11n-face.onnx'      
FACE_RECOGNIZER_PATH = './models/w600k_r50.onnx'   
ADAFACE_MODEL_PATH = "./models/adaface_ir50.onnx"


# 阈值
PERSON_CONF = 0.45                # 人形检测置信度（调低提高召回）
PROP_CONF   = 0.45
FIRE_THR    = 0.70
FACE_DETECT_CONF = 0.4            # 人脸检测置信度（AdaFace检测环节使用）
MIN_FACE_SIZE = 40                 # 人脸最小边（像素），避免漏掉远距离小脸
FACE_SIMILARITY_THRESHOLD = 0.4   # 人脸相似度阈值，降低误认
FACE_AGG_METHOD = 'topk_mean'      # 多向量聚合方式: max/mean/topk_mean
FACE_AGG_TOPK = 3                  # topk_mean 取前K
FACE_MIN_HIT = 2                   # 同人命中向量数门槛(>=1关闭)
FACE_HIT_THRESHOLD = None          # None则使用 FACE_SIMILARITY_THRESHOLD
FACE_TOP2_MARGIN = 0.08            # 轻量 top2 间隔过滤，减少误认
MIN_CONSISTENT_FRAMES = 1          # 连续帧确认，减少串认

# ByteTrack 配置
BYTE_TRACK_FPS = 0.5                 # 追踪器假定的帧率（与识别频率匹配）
BYTE_TRACK_HIGH_THRESH = 0.20      # 高置信度阈值（放宽保留）
BYTE_TRACK_LOW_THRESH = 0.05       # 低置信度阈值
BYTE_TRACK_NEW_THRESH = 0.30       # 新轨迹阈值（减少新ID频繁产生）
BYTE_TRACK_BUFFER = 300            # 轨迹保留帧数（丢失后缓冲）
BYTE_TRACK_MATCH_THRESH = 0.90     # 匹配阈值（更宽松）
BYTE_TRACK_FUSE_SCORE = True       # 融合分数与IoU

# 人形过滤（降低误检）
MIN_PERSON_BOX = 40                # 人形框最小边（像素）
MIN_PERSON_AREA_RATIO = 0.002      # 人形框面积占比下限
MIN_PERSON_ASPECT = 0.3            # 高宽比下限（h/w）
MAX_PERSON_ASPECT = 3.5            # 高宽比上限（h/w）

# 可视化
SHOW_FACE_BOX = True
WINDOW_TITLE = 'OpsVision · Realtime'

# 功能开关
ENABLE_FIRE_SMOKE_DETECTION = False       # 是否启用火焰烟雾检测
ENABLE_EATING_DRINKING_DETECTION = False  # 是否启用吃喝检测
ENABLE_SMOKING_DETECTION = False          # 是否启用吸烟检测

# 数据库配置
DB_HOST = '172.20.144.1'
DB_PORT = 5432
DB_NAME = 'face_db'
DB_USER = 'admin'
DB_PASSWORD = '123456'

# 识别频率（秒），表示每隔多长时间处理一帧，例如：
# 1.0 表示每秒处理1帧
# 0.1 表示每秒处理10帧
# 0.033 表示每秒处理约30帧
DEFAULT_DETECT_FREQUENCY = 0.1  # 默认每1秒处理1帧


PERSON_TIMEOUT = 300
