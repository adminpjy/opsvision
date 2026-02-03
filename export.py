import os
import tensorrt as trt

# =========================================================
# =============== 调 试 / 配 置 区 =========================
# =========================================================

DEBUG = True

# ---- 基本路径配置 ----
ONNX_PATH = "/workspace/models/yolo_person.onnx"
ENGINE_PATH = "/workspace/models/yolo_person.engine"

# ---- 模型输入配置 ----
# ⚠️ 必须与你的 ONNX 输入一致
INPUT_NAME = None            # None = 自动取第一个 input
INPUT_SHAPE = (3, 112, 112)  # C, H, W（ArcFace 常见 112x112）

# ---- batch / profile 配置 ----
MIN_BATCH = 1
OPT_BATCH = 8
MAX_BATCH = 16

# ---- TensorRT 构建配置 ----
USE_FP16 = True
USE_INT8 = False             # INT8 需要校准器，这里先禁用
WORKSPACE_GB = 4             # 显存 workspace（GB）

# =========================================================
# =========================================================


def log(msg: str):
    print(f"[ONNX2TRT] {msg}")


def build_engine():
    TRT_LOGGER = trt.Logger(trt.Logger.VERBOSE if DEBUG else trt.Logger.INFO)

    log(f"TensorRT version: {trt.__version__}")
    log(f"ONNX path: {ONNX_PATH}")
    log(f"ENGINE path: {ENGINE_PATH}")

    assert os.path.exists(ONNX_PATH), f"ONNX not found: {ONNX_PATH}"

    with trt.Builder(TRT_LOGGER) as builder, \
         builder.create_network(
             1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
         ) as network, \
         trt.OnnxParser(network, TRT_LOGGER) as parser:

        # ---------------- Builder config ----------------
        config = builder.create_builder_config()
        config.set_memory_pool_limit(
            trt.MemoryPoolType.WORKSPACE,
            WORKSPACE_GB * (1 << 30)
        )

        if USE_FP16 and builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
            log("FP16 enabled")

        if USE_INT8:
            raise RuntimeError("INT8 not enabled (no calibrator)")

        # ---------------- Parse ONNX ----------------
        log("Parsing ONNX...")
        with open(ONNX_PATH, "rb") as f:
            if not parser.parse(f.read()):
                log("❌ ONNX parse failed")
                for i in range(parser.num_errors):
                    print(parser.get_error(i))
                return

        log(f"Parsed ONNX: inputs={network.num_inputs}, outputs={network.num_outputs}")

        # ---------------- Input info ----------------
        input_tensor = network.get_input(0)
        input_name = INPUT_NAME or input_tensor.name

        log(f"Input tensor name: {input_name}")
        log(f"Input tensor shape (ONNX): {input_tensor.shape}")

        c, h, w = INPUT_SHAPE

        # ---------------- Optimization profile ----------------
        profile = builder.create_optimization_profile()

        profile.set_shape(
            input_name,
            min=(MIN_BATCH, c, h, w),
            opt=(OPT_BATCH, c, h, w),
            max=(MAX_BATCH, c, h, w),
        )

        config.add_optimization_profile(profile)

        log(
            f"Optimization profile set: "
            f"min={MIN_BATCH}, opt={OPT_BATCH}, max={MAX_BATCH}"
        )

        # ---------------- Build engine ----------------
        log("Building engine... (this may take a while)")
        engine = builder.build_engine(network, config)

        if engine is None:
            log("❌ Engine build failed")
            return

        os.makedirs(os.path.dirname(ENGINE_PATH), exist_ok=True)
        with open(ENGINE_PATH, "wb") as f:
            f.write(engine.serialize())

        log("✅ Engine build success")
        log(f"Engine saved to: {ENGINE_PATH}")

        # ---------------- Dump output info ----------------
        log("Engine bindings:")
        for i in range(engine.num_bindings):
            name = engine.get_binding_name(i)
            dtype = engine.get_binding_dtype(i)
            shape = engine.get_binding_shape(i)
            io = "INPUT" if engine.binding_is_input(i) else "OUTPUT"
            log(f"  [{io}] {i}: name={name}, dtype={dtype}, shape={shape}")


if __name__ == "__main__":
    build_engine()
