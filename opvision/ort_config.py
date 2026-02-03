# import onnxruntime as ort

# def get_ort_providers():
#     """
#     获取onnxruntime的执行提供者列表
#     优先使用CUDA执行提供者
#     """
#     available_providers = ort.get_available_providers()
    
#     # 优先使用CUDA执行提供者
#     preferred_providers = [
#         'CUDAExecutionProvider',
#         'CPUExecutionProvider'
#     ]
    
#     # 检查系统支持的提供者
#     providers = []
#     for provider in preferred_providers:
#         if provider in available_providers:
#             providers.append(provider)
#         else:
#             print(f"警告: 系统不支持 {provider}")
    
#     print(f"ONNXRuntime使用执行提供者: {providers}")
#     return providers

# def get_ort_options():
#     """
#     获取onnxruntime选项
#     """
#     options = ort.SessionOptions()
#     # 优化选项
#     options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
#     options.intra_op_num_threads = 0  # 使用所有可用CPU核心
#     return options