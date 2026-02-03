# #!/usr/bin/env python
# """
# 模型预下载脚本
# 此脚本用于预先下载InsightFace模型，避免在应用运行时下载
# """
# import os
# import shutil
# from insightface.app import FaceAnalysis

# def download_models():
#     print("开始下载InsightFace模型到/workspace/models/insightface临时目录...")
    
#     # 创建模型目录
#     temp_model_dir = "/workspace/insightface_temp"
#     final_model_dir = "/workspace/models/insightface"
    
#     os.makedirs(temp_model_dir, exist_ok=True)
#     os.makedirs(final_model_dir, exist_ok=True)
    
#     # 初始化FaceAnalysis以触发模型下载到临时目录
#     app = FaceAnalysis(name='buffalo_l', root=temp_model_dir)
    
#     # 准备模型（这会确保所有必要的模型都已下载）
#     app.prepare(ctx_id=0, det_size=(320,320), backend='onnxruntime', 
#                 provider=['CUDAExecutionProvider'])
    
#     # 将模型从临时目录移动到最终目录
#     import glob
#     import os.path as osp
    
#     buffalo_l_dir = osp.join(temp_model_dir, 'models', 'buffalo_l')
#     if os.path.exists(buffalo_l_dir):
#         for onnx_file in glob.glob(osp.join(buffalo_l_dir, '*.onnx')):
#             filename = os.path.basename(onnx_file)
#             dest_path = os.path.join(final_model_dir, filename)
#             shutil.move(onnx_file, dest_path)
#             print(f"移动模型文件: {filename} -> /workspace/models/insightface/")
    
#     # 清理临时目录
#     import shutil
#     if os.path.exists(temp_model_dir):
#         shutil.rmtree(temp_model_dir)
    
#     print("InsightFace模型已下载并移动到:", final_model_dir)
#     print("模型列表:", os.listdir(final_model_dir))

# if __name__ == "__main__":
#     download_models()