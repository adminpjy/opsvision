# 模型配置说明

## InsightFace 模型配置

为了防止 InsightFace 自动下载模型文件，您需要预先下载模型或将现有模型文件放置在正确的位置。

### 方法1：使用预下载脚本

在运行主应用前，先运行模型下载脚本：

```bash
python download_models.py
```

此脚本会将 InsightFace 模型下载到 `/workspace/models/insightface` 目录下，简化了目录结构。

### 方法2：手动复制模型文件

如果您已经拥有 InsightFace 的 buffalo_l 模型包，请将其中的 `.onnx` 文件提取出来并放置到以下目录：

```
/workspace/models/insightface/
├── 1k3d68.onnx
├── 2d106det.onnx
├── det_10g.onnx
├── genderage.onnx
└── w600k_r50.onnx
```

### 检查模型文件

运行应用前，可以使用以下命令检查模型文件是否存在：

```bash
ls -la /workspace/models/insightface/
```

如果缺少任何文件，应用将显示错误信息并退出，以避免自动下载。

### Docker 部署

在 Docker 环境中，建议在构建镜像时预先下载模型，或挂载包含模型文件的卷。

构建镜像时下载模型：
```dockerfile
RUN python download_models.py
```

或者在运行容器时挂载模型卷：
```bash
docker run -v /path/to/models:/workspace/models/insightface your-image
```