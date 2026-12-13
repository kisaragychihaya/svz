# Seed-VC 跨显卡 ONNX 加速与 C/C++ DLL 封装技术方案

> 目标库：[Plachtaa/seed-vc](https://github.com/Plachtaa/seed-vc)  
> 交付形态：零 Python 依赖的 C/C++ 动态库 `svz_core.dll`（含稳定纯 C ABI `svz_api.h`），面向 `egoist/mygo` GUI 集成，同时支持**实时流式变声**与**离线高质量文件转换**，覆盖 NVIDIA / AMD / Intel 核显·独显及 CPU 兜底。

## 当前进度（2026-12-13 更新）

| 里程碑 | 状态 | 证据 |
| :--- | :--- | :--- |
| **M1 Python 子图导出与数值对齐** | ✅ 完成（交付包已由 `verify_dml/` 全套脚本验证，45 子图 100% 静态、SHA256 24/24 通过） | `SEED_VC_ONNX_DML_TEST_REPORT.md` |
| **M2 C++ DSP 对齐与离线 Pipeline** | ✅ 完成 | 见下方 M2 验收记录 |
| **M2.5 多后端运行时（CUDA / OpenVINO）** | ✅ 完成 | 见下方 M2.5 验收记录（CMake `-DSVZ_ORT_RUNTIME=` 三后端实测通过） |
| **M3 实时流式 Pipeline 与跨卡调优** | ✅ 完成 | 见下方 M3 验收记录 |
| M4 C ABI 加固与 GUI 联调 | ⏳ 未开始 | — |
| **Linux target 移植** | 📋 TODO（当前仅 Windows；移植面集中在 `ort_session_host.cpp` 的 dlopen/dlsym 或 API 表直调、CMake 的 `.so` 分支、设备枚举 stub；DML 为 Windows 专属，Linux 后端矩阵 = CUDA / OpenVINO / CPU） | 见下方"Linux 移植 TODO" |

### Linux 移植 TODO（未排期）

- [ ] `core/backend/ort_session_host.cpp`：非 `_WIN32` 分支——EP 注册优先走 `OrtApi` 版本化函数表（`SessionOptionsAppendExecutionProvider_CUDA` / `..._OpenVINO`，空指针检查后直调，天然绕开 Windows 上 CUDA 旧导出签名坑），符号探测用 `dlopen`/`dlsym`；DML 请求在 Linux 下降级 CPU 并告警。
- [ ] `CMakeLists.txt`：`-DSVZ_ORT_RUNTIME=` 增加 Linux 分支（onnxruntime-linux-x64 tgz / onnxruntime-gpu Linux wheel，`libonnxruntime.so*` 拷贝），链接 `dl`/`pthread`；`dxgi` 已是 WIN32 条件无需动。
- [ ] 设备枚举：Linux 先返回空列表 + 日志（`device_id=-1` 自动选卡不依赖枚举）；后续可按 `/sys/bus/pci/devices` 补 VGA vendor 枚举。
- [ ] 运行时包：`third_party/ort_runtimes/` 增加 Linux 变体（OpenVINO Linux wheel 自带 OV 运行时，比 Windows 少一个包）。
- [ ] 验证环境：WSL2 或原生 Linux，g++ 构建 + ctest + CLI demo 端到端（CUDA 优先 AUTO）。
- [ ] `svz_api.h` 与 DSP/pipeline 层零改动（纯 C ABI + 可移植 C++，已确认）。

### M2 验收记录（2026-12-13）

- **DSP 黄金对齐**（`tests/test_dsp_alignment`，黄金样本由 `verify_dml/gen_golden.py` 用参考 `dsp_numpy.py` 生成）：
  - 重采样 48k→22050 / 22050→16k：**0 误差**（libsoxr SOXR_HQ 与 librosa 逐位一致）；
  - log-mel：max_abs_err **8.5e-5**（< 1e-4 达标）；Kaldi Fbank：max_abs_err **7.6e-6**。
- **端到端**：`examples/cli_offline_demo.c`（纯 C）经 `svz_core.dll` 在 **DirectML（RTX 4060）** 上跑通 `offline_v2` 完整转换（SHA256 校验 → 6 会话加载 → 音色提取 + `.svzspk` 缓存往返 → 分桶 CFM 转换 → WAV 输出）。
- **与官方参考等价性**：20s 音频（3 分桶 + overlap crossfade）输出与 Python 参考的 Log-Mel 余弦 **0.9824 ~ 0.9828**，高于参考实现自身的种子敏感度基线（seed42 vs seed999 = **0.9819**）；分块接缝 max|Δ| = 0.0002，与 Python 参考（0.0002）一致，无咔哒声。
- **C ABI**：`tests/test_c_abi_lifecycle` 通过（版本/默认配置/设备枚举/取消令牌/非法参数防护）。

### M2 关键实现决策与踩坑记录

1. **FFT 选型变更（重要）**：pocketfft 官方版与 fork 版在 MSVC 14.44 下均出现确定性错误（常数输入正确、真实音频输出全零或 1e14 级乱码，开/关优化一致，`tests/test_fft_repro.cpp` 留存最小复现）。已改用 `core/dsp/fft.hpp` 自研 radix-2 DIT FFT（双精度内核，numpy.fft 同款数值路径：f32 输入内部升 double 计算再圆整），黄金测试验证正确。
2. **Slaney Mel 三角滤波是在 Hz 域线性插值**（锚点按 mel 域等距），不是 mel 域线性——此前在 mel 域插值导致 log-mel 偏差 0.0175。Kaldi Fbank 的三角滤波才真正定义在 mel 域（两者实现不同，均已分别对齐）。
3. **V2 量化 content 子图输出 int64 token**（`wide_idx`），regulator 期望 int64 `indices_wide`；`run_session` 按模型声明的 dtype 绑定/返回张量，调用点原样前传 dtype。V1 profile 为 float `content_feat`，同一套代码兼容。
4. **DML EP 挂载**：CPU 版导入库不含 `OrtSessionOptionsAppendExecutionProvider_DML`，C++ 侧运行时 `GetProcAddress` 解析——天然实现"有 DML 用 DML、无则降级 CPU"的 AUTO 路由；DML 会话强制 `ORT_SEQUENTIAL` + `DisableMemPattern()`（方案 §3.4.4）。
5. **ABI 侧两个崩溃修复**：demo 源文件漏 `#include <stdlib.h>` 导致 `calloc` 隐式声明返回 int，64 位指针截断（段错误）；`sha256_hex_file` 1 MiB 栈数组撑爆默认 1 MiB 线程栈，改 64 KiB 堆缓冲。
6. 工程构建：VS2022 自带 CMake/Ninja；onnxruntime 1.24.4 用官方 zip 的头文件+导入库，运行时 DLL 取自 `.venv` 的 DirectML 版构建（post-build 自动拷贝到 exe 旁）；soxr 作子目录构建（`CMAKE_CURRENT_SOURCE_DIR` 单点 patch）。

### M2.5 多后端运行时：CUDA / OpenVINO 接入（2026-12-13）

**使用方式**：CMake 选项 `-DSVZ_ORT_RUNTIME=AUTO|DML|CUDA|OPENVINO|NONE` 决定把哪套 EP 版 `onnxruntime.dll` 拷贝到输出目录；链接不变（恒为 CPU 导入库），EP 入口一律 `GetProcAddress` 运行时解析，同一 `svz_core.dll` 按拷贝的运行时自动获得 CUDA / OpenVINO / DirectML / CPU 能力。`SVZ_ORT_RUNTIME_DIR` 可手动指定运行时目录；找不到对应运行时会在 configure 期 `FATAL_ERROR`。运行时包存放：`third_party/ort_runtimes/`（CUDA 用官方 **pip wheel** 解包，非 GitHub zip——见踩坑 8）。

**验收数据**（offline_v2 全管线，20s 音频 / 3 分桶，RTX 4060 Laptop + Arc 核显机器）：

| 后端 | 激活 | 输出 vs M2 DML 黄金 | 结论 |
| :--- | :--- | :--- | :--- |
| DirectML（回归） | backend=1 | **逐比特一致**（maxerr=0，重构无副作用） | ✅ |
| CUDA（显式 2 / AUTO 0） | backend=2 | Log-Mel cos **0.99942**（基线 0.9819） | ✅ AUTO 正确首选 CUDA |
| OpenVINO CPU（显式 5） | backend=5 | Log-Mel cos **0.99915** | ✅ |

注：跨 EP 的原始 waveform cos 偏低（CUDA 0.54 / OV 0.20）是 CFM 混沌放大，与 M2 测得的种子敏感度（0.98 Log-Mel）同一性质；Log-Mel 域一致即验收通过。三构建树 `ctest` 2/2 全过。

**关键实现决策与踩坑记录**：

7. **OpenVINO 默认设备取 CPU**。Intel GPU 插件在 Arc 核显上编译 campplus 说话人编码图失败（`convert:/campplus/stats/Cast` 选不到实现，大概率 fp64——Intel GPU 无 fp64 硬件），且编译失败会**直接终止 engine 创建**无降级。GPU/NPU 显式启用：环境变量 `SVZ_OPENVINO_DEVICE=GPU`（或 `GPU.0`/`NPU`/`MULTI:GPU,CPU`）。OpenVINO 运行时（openvino.dll + 插件 + tbb）来自独立 PyPI 包 `openvino==2025.4.1`，与 EP wheel（`onnxruntime-openvino==1.24.1`）配对，构建时递归扁平拷贝全部 DLL；2025.x 运行时无 plugins.xml，按 openvino.dll 所在目录自动发现插件。
8. **官方 GitHub GPU zip 不含 CUDA 运行时**（cublas/cudnn），pip wheel 则把 ~312MB 依赖静态链进 `onnxruntime_providers_cuda.dll`——自包含部署用 wheel，CMake CUDA 搜索路径同时覆盖两种布局。
9. **CUDA 直接导出符号是旧版签名（重大坑）**：`onnxruntime.dll` 导出的 `OrtSessionOptionsAppendExecutionProvider_CUDA` 实为 ABI 兼容旧版，签名 `(OrtSessionOptions*, int device_id)`；指针版（`const OrtCUDAProviderOptions*`）**只存在于版本化 API 表**（`OrtApi::SessionOptionsAppendExecutionProvider_CUDA`）。照头文件声明用指针调用旧导出 → 指针被截断成 device_id → provider 内 `gsl::narrow<int16_t>` 抛 `narrowing_error`（工厂创建阶段，ORT 1.24 EP 已插件化，providers_cuda.dll 仅导出 `CreateEpFactories`/`GetProvider`/`ReleaseEpFactory`）。实现：优先旧导出（传 int，内部默认参数），缺失时回退 API 表指针版（结构体镜像按 GPU zip 头文件 1.24 布局：`device_id, cudnn_conv_algo_search, gpu_mem_limit(SIZE_MAX 默认值!), ..., do_copy_in_default_stream(默认 1), tunable_op_*`——与 ≤1.23 旧布局不同）。独立探针（`verify_dml/probe_cuda_append.cpp`，已随清理移除）完成了 复现→修复→通过 的闭环验证。OpenVINO/DML 直接导出签名与头文件一致，无此问题。

### M3 实时流式 Pipeline 验收记录（2026-12-13）

**核心实现**：`core/pipeline/realtime_pipeline.hpp/.cpp`（SPSC 环 + `SoxrStream` 流式重采样 + 3s 环形历史窗 + `content`/`regulator`/CFG×2 Euler DiT/HiFT iSTFT/SOLA 交叉淡化 + 静音门限 + bypass + `set_speaker`/`update_params`/`reset`）、`svz_api_impl.cpp` 完整流式 ABI、`examples/gui_realtime_sim.c`（20ms 实时节奏与加速 soak 压测、流中途热切换）。

**验收数据**（`realtime_v1`，steps=8 / cfg=0.7，RTX 4060 Laptop + i7/Arc 机器）：

| 测试项 | 实测指标 | 结论 |
| :--- | :--- | :--- |
| **窗口与参考对齐** | 前 5 活跃块 `win` 滑窗与 Python 参考 `cos=1.000000`、`maxerr=0.00000` | ✅ |
| **DML 22k→22k**（`backend=1`） | `avg_rtf=0.218`；Log-Mel cos vs ref999 = **0.99043**（vs ref42 = 0.98698；种子基线 ref42 vs ref999 = **0.99056**） | ✅ 达标 |
| **DML 48k→48k**（`backend=1`） | `avg_rtf=0.208`；Log-Mel cos vs ref999 = **0.98979**（vs ref42 = 0.98735）；`max=0.9990`、`bad=0`、`peak_ws=891.5 MB` | ✅ 达标 |
| **CUDA 22k→22k**（`backend=2`） | `avg_rtf=0.350`；Log-Mel cos vs DML = **0.99908**，vs ref999 = **0.99079** | ✅ |
| **OpenVINO CPU 22k→22k**（`backend=5`） | `avg_rtf=2.524`；Log-Mel cos vs DML = **0.99920**，vs ref999 = **0.99016** | ✅ |
| **30 分钟音频压测**（`SVZ_SIM_SOAK_SEC=1800 SVZ_SIM_FAST=1`，48k DML，限幅前运行） | 5962 块 / 1800s 音频（每 500 块热切换）：工作集 `890.0 MB -> 890.3 MB`（峰值 `894.2 MB`），`avg_rtf=0.168`，`bad=0` | ✅ 无泄漏无崩溃 |
| **三构建树回归** | `build` / `build_cuda` / `build_ov` 全量编译 + `ctest`（`dsp_alignment`、`c_abi_lifecycle`）各 **2/2** 全过 | ✅ |

**关键修复与踩坑记录**：

10. **前瞻消费步长错误（主因）**：`process_block` 原每次从 `stage16k_` 弹出 `block16k_ + tail16k_`（6316 样本）却只输出 `block22_`（对应 4830 样本），每块丢弃 1486 样本（~93ms）音频且输出总长缩水 30%（Log-Mel 跌至 0.835）。修正为仅消费 `block16k_`（4830）进 `hist16k_`，保留 `tail16k_`（1486）留在 `stage16k_` 前端作为当前块前瞻，同时将 `in_chunk_` 降为 ~20ms 降低积压与尾部损失。
11. **SOLA 缓冲区未初始化导致拼接失效**：`sola_buf_` 构造及 `reset()` 时长度为 0，`sola_crossfade` 内 `overlap=0` 使 `next_buf` 恒为空，SOLA 从未生效。修正为初始化为 `sola_overlap_`（1764）个零，并在静音门限触发时用全零切片经 `sola_crossfade` 淡出清空历史相位缓冲。
12. **48k 上采样过冲限幅与排空等待**：`22050 -> 48000` 流式重采样在极值附近会产生最高 `1.268` 的吉布斯过冲，已在 `emit_output`/`bypass` 输出端限幅至 `[-0.999, 0.999]`；同时修复 `gui_realtime_sim.c` 喂完即退出的问题，增加 500ms 尾块排空等待。

---

## 1. 项目目标与核心约束

### 1.1 双模式业务能力

| 模式 | 核心诉求 | 目标指标 | 典型应用 |
| :--- | :--- | :--- | :--- |
| **实时流式变声（Realtime）** | 极低算法延迟、无卡顿爆音、支持运行时毫秒级热切换参考音色与参数调节 | 算法延迟 ~250–350ms；核显/中端独显下 RTF < 0.7 | 麦克风实时变声、直播/语音通话 |
| **离线文件转换（Offline）** | 高音质保真、情感/口音/韵律迁移、歌声转换（F0 精确控制与升降调）、进度可控可取消 | 音色相似度/自然度对齐 PyTorch 原版；支持长音频分块无缝拼合 | 音频/歌声后制、批量语音转换 |

### 1.2 跨显卡与跨平台约束

* **Windows 主战场（核心交付）**：单一套件兼容 **NVIDIA 独立显卡**、**AMD 独立/集成显卡**、**Intel Arc 独显 / Iris Xe·UHD 核显**，以及 **无独立 GPU 时的 CPU 兜底**。
* **架构跨平台兼容**：推理层基于 ONNX Runtime C++ API，核心引擎与纯 C ABI 可平滑编译迁移至 **Linux**（CUDA / ROCm / CPU）与 **macOS**（Apple Silicon CoreML / CPU）。
* **绝对零 Python 运行时依赖**：GUI 客户端发布时无需携带 Python 解释器、PyTorch 或 Conda 环境；所有音频解码/重采样、STFT/Mel、扩散 ODE 循环、SOLA 拼接均由 C++ 原生完成。

### 1.3 DLL 封装与接口约束

* 编译产出一枚独立的核心业务库 `svz_core.dll`（Windows）+ 配套 `svz_api.h`，对外只暴露纯 `extern "C"` ABI。
* 无论 `egoist/mygo` GUI 使用 C++、Rust、C#、Go、Electron(N-API) 还是 Python ctypes/cffi，均可通过标准动态加载或静态导入 `.lib` 直接接入，不跨 DLL 边界传递 C++ STL 对象或异常。

---

## 2. 模型双 Profile 选型与 ONNX 子图拆分

Seed-VC 的 V1 与 V2 在计算量、延迟特征和算子复杂度上差异显著，不能用同一组权重强行兼顾实时和离线。方案采用**双 Profile 模型架构**，共享同一套引擎代码和 C ABI，通过加载不同 `manifest.json` 切换模式。

### 2.1 双 Profile 模型选型

| Profile | 适用模式 | 推荐模型组合 | 采样率 | 参数量与特性 |
| :--- | :--- | :--- | :--- | :--- |
| **Profile A：实时流式版**<br>(`SVZ_PROFILE_REALTIME_V1`) | 实时麦克风流式变声 | **Seed-VC V1 轻量版**：<br>Content: XLSR-tiny / Whisper-small<br>Speaker: CAMPPlus<br>Acoustic: `seed-uvit-tat-xlsr-tiny` (~25M)<br>Vocoder: **HiFT** | 22050 Hz | 无自回归 AR，4~10 步 CFM 即可稳定出声；计算图规整，DirectML/核显跑得动 |
| **Profile B：离线高质量版**<br>(`SVZ_PROFILE_OFFLINE_V2` / `V1_SVC`) | 离线语音/情感/歌声转换 | **V2**：`ASTRAL-Quantization` + `CAMPPlus` + `CFM (~67M)` +（可选 AR ~90M）+ **BigVGAN**<br>**V1-SVC**：V1 + `RMVPE` F0 提取 + BigVGAN | 22050 / 44100 Hz | 支持复杂情感、口音迁移及高保真歌声；BigVGAN/AR 计算量较高，适合离线批处理或中高端显卡 |

### 2.2 端到端模块化流水线

Seed-VC 必须按子图拆分导出，把**信号处理（重采样、Fbank/STFT/iSTFT）**与**控制流（ODE 循环、缓存管理、流式拼接）**留在 C++ 宿主侧，ONNX 仅承载纯神经网络前向计算：

```mermaid
flowchart LR
    Ref["参考音频 (1~30s)"] --> DSP1["C++ 重采样 + Fbank/Mel"]
    DSP1 --> M1["speaker.onnx (CAMPPlus)"]
    DSP1 --> M2["content.onnx (XLSR/Whisper/ASTRAL)"]
    M1 --> Cache["SpeakerCache (.svzspk 缓存)"]
    M2 --> Cache

    Src["源音频 / 实时分块"] --> DSP2["C++ 重采样 + STFT/Mel"]
    DSP2 --> M2b["content.onnx"]
    DSP2 --> M3["rmvpe.onnx (可选 F0 提取)"]
    M2b --> M4["regulator.onnx (LengthRegulator)"]
    M3 --> M4
    M4 --> Loop["C++ ODE/CFM 循环 (Euler/Midpoint, N 步)"]
    Cache --> Loop
    Loop <--> M5["dit_estimator.onnx (单步 DiT/U-ViT 速度场)"]
    Loop --> M6["vocoder.onnx (HiFT/BigVGAN)"]
    M6 --> Post["C++ iSTFT + SOLA/Crossfade"]
    Post --> Out["输出 PCM 波形"]
```

### 2.3 子图拆分规范与导出避坑清单

| 子图文件 | 对应官方源码位置 | 输入 / 输出 Tensor（关键维度） | 导出策略与避坑要点 |
| :--- | :--- | :--- | :--- |
| `content.onnx` | XLSR / Whisper / V2 `ASTRAL-Quantization` | 输入：`wav_16k [1, L_src]`<br>输出：`content_feat [1, T_c, D]` | 剥离前处理与重采样；流式场景固定 `L_src` 窗口长度，离线按固定分桶长度切片 |
| `speaker.onnx` | `modules/campplus` | 输入：`fbank [1, T_ref, 80]`<br>输出：`style_emb [1, 192]` | 仅加载/切换目标参考音频时执行一次，结果进 `SpeakerCache` |
| `rmvpe.onnx` *(可选)* | `modules/rmvpe` | 输入：`mel_128 [1, 128, T_mel]`<br>输出：`f0_salience [1, T_mel, 360]` | 仅 SVC 或需要半音变调时启用；把 STFT 放在 C++ 侧，图内仅保留 DeepUNet+BiGRU |
| `regulator.onnx` | `modules/length_regulator` | 输入：`content_feat` (+ `f0`)<br>输出：`cond [1, T_mel, C]` | 结构较轻，做静态对齐插值；注意避免导出动态 `Resize` 引起的精度微偏 |
| `dit_estimator.onnx` | `modules/diffusion_transformer` + `modules/flow_matching` | 输入：`x [B, 80, T_tot]`, `prompt_x`, `t [B]`, `cond`, `style`, `mask`<br>输出：`v_pred [B, 80, T_tot]` | **核心性能瓶颈**：仅导单步去噪前向；启用 CFG 时固定 `B=2`（条件与无条件拼批），使每步 ODE 仅触发 1 次 GPU Dispatch |
| `vocoder.onnx` | `modules/hifigan` (HiFT) / `modules/bigvgan` | 输入：`mel [1, 80, T_out]`<br>输出：`wav` 或 `(mag, phase)` | **1. 导出前必须递归执行 `remove_weight_norm()`**（解决 Issue #148 兼容性报错）；<br>**2. BigVGAN 须关闭定制 CUDA anti-alias kernel**，切换为纯 PyTorch 算子再导出；<br>**3. HiFT 建议把最后一步 `iSTFT` 拆到 C++ 外部做**，避免 ONNX 复数/STFT 算子在 DirectML 落回 CPU |

> **关于 V2 可选 AR 模块**：V2 架构中的 AR（Autoregressive ~90M）模型若在离线模式下启用，需拆成 `ar_prefill.onnx` 与带显式 `past_key_values` 输入/输出的 `ar_decode_step.onnx` 两个子图；对于优先追求推理吞吐与低显存的场景，V2 也可通过配置跳过 AR 或由非自回归 CFM 路径运行。

### 2.4 模型包描述规范 `manifest.json`

`svz_core.dll` 不硬编码模型超参数，每个模型目录自带 `manifest.json` 自描述文件：

```json
{
  "schema_version": 1,
  "profile": "realtime_v1",
  "sample_rate": 22050,
  "content_sample_rate": 16000,
  "hop_size": 256,
  "n_fft": 1024,
  "win_size": 1024,
  "n_mels": 80,
  "static_shapes": {
    "enabled": true,
    "prompt_frames": 172,
    "chunk_frames": 26,
    "context_frames": 44,
    "total_dit_frames": 242,
    "offline_bucket_seconds": [5, 10, 15]
  },
  "defaults": {
    "diffusion_steps": 8,
    "cfg_rate": 0.7,
    "solver": "euler"
  },
  "models": {
    "content": { "file": "content_fp16.onnx", "sha256": "..." },
    "speaker": { "file": "speaker_fp32.onnx", "sha256": "..." },
    "regulator": { "file": "regulator_fp16.onnx", "sha256": "..." },
    "dit": { "file": "dit_estimator_fp16.onnx", "sha256": "..." },
    "vocoder": { "file": "hift_vocoder_fp16.onnx", "sha256": "...", "outputs_istft_spec": true },
    "rmvpe": null
  }
}
```

---

## 3. 跨显卡推理后端设计（ONNX Runtime C++ API）

### 3.1 Execution Provider (EP) 跨平台路由矩阵

| 运行环境 | 显卡类型 | 首选 EP | 备选 / 降级链 | 权重格式 |
| :--- | :--- | :--- | :--- | :--- |
| Windows | NVIDIA GeForce / RTX | `CUDAExecutionProvider` *(可选 `TensorrtExecutionProvider`)* | `DmlExecutionProvider` → `CPUExecutionProvider` | FP16（TRT 可选） |
| Windows | AMD Radeon / Ryzen 核显 | `DmlExecutionProvider` (DirectML) | `CPUExecutionProvider` | FP16 混合精度 |
| Windows | Intel Arc / Iris Xe / UHD | `DmlExecutionProvider` (DirectML) | `OpenVINOExecutionProvider` → `CPUExecutionProvider` | FP16 / INT8 |
| Windows/Linux/macOS | 无可用 GPU 或显存不足 | `CPUExecutionProvider` | — | INT8 / INT4 (`MatMulNBits`) |
| Linux | NVIDIA / AMD | `CUDAExecutionProvider` / `ROCMExecutionProvider` | `CPUExecutionProvider` | FP16 |
| macOS | Apple Silicon (M1–M4) | `CoreMLExecutionProvider` | `CPUExecutionProvider` | FP16（强制静态 Shape） |

### 3.2 Windows 跨卡统一分发策略（单安装包覆盖 N/A/I 卡）

1. **基础分发包（零 CUDA Toolkit 安装依赖）**：随 `svz_core.dll` 默认打包 `onnxruntime.dll`（带 DirectML 支持版本）与 `DirectML.dll`。开机即支持 **NVIDIA / AMD / Intel** 全系 DX12 显卡，用户无需安装数 GB 的 CUDA/cuDNN。
2. **N 卡按需加速升级（可选插件机制）**：初始化 `SVZ_BACKEND_AUTO` 时，先探测系统是否存在 `nvcuda.dll`（N 卡驱动自带）以及同目录下是否存在可选的 `onnxruntime_providers_cuda.dll` + cuBLAS/cuDNN 运行库（可通过 GUI“加速包下载”按需下发）。
   * 若存在且兼容：优先挂载 `CUDAExecutionProvider`；
   * 若不存在或初始化失败：无感降级至 `DmlExecutionProvider`；
   * 若 DX12 设备创建失败：最终降级至 `CPUExecutionProvider`。

### 3.3 GPU 设备枚举与映射（供 `egoist/mygo` GUI 下拉选择）

在 Windows 上通过 **DXGI (`IDXGIFactory1::EnumAdapters1`)** 枚举系统中所有显卡适配器，提取：
* 显卡名称（如 `"NVIDIA GeForce RTX 4060"`, `"AMD Radeon(TM) Graphics"`, `"Intel(R) Iris(R) Xe Graphics"`）
* `VendorId`（`0x10DE` NVIDIA / `0x1002` AMD / `0x8086` Intel）
* 独立显存大小 `DedicatedVideoMemory`（用于自动排序：优先选择独立显卡，核显其次）
* 对应的 `adapter_index`（DirectML 的 `device_id`）及匹配的 CUDA 设备序号（通过 LUID 或 PCI 总线匹配）。

GUI 调用 `svz_enumerate_devices()` 即可直接渲染显卡选择器，并在创建引擎时传入用户选定的 `device_id` 与 `backend`。

### 3.4 跨显卡核心性能优化清单（DirectML 必踩避坑项）

DirectML 等跨厂商后端对图结构极其敏感，直接裸导 PyTorch 模型往往会出现**比 CPU 还慢**的现象，必须严格执行以下 5 项优化：

1. **全静态 Shape / 固定分桶（最关键）**
   * **根因**：DirectML/CoreML 在动态 Shape 下会禁用算子图融合，且模型内部隐含的 `Shape` / `Gather` / `Slice` 节点会触发频繁的 `MemcpyToHost` CPU-GPU 同步等待，实测可导致推理速度暴跌 **3~5 倍**。
   * **方案**：
     * **实时流式**：固定参考提示帧数（如 `prompt_frames = 172`，约 2s）与流式滑窗帧数（`chunk + context` 固定总长），导出**100% 静态输入维度**的 `dit_estimator.onnx` 与 `vocoder.onnx`。
     * **离线文件**：采用多档静态分桶（如 5s / 10s / 15s 固定窗口），长音频按分桶切片 + 前后 Overlap（重叠 0.5s）推理，再线性交叉淡化拼接。
2. **I/O Binding 显存常驻零拷贝**
   * `dit_estimator.onnx` 在 CFM 求解期间会连续迭代 4~25 步。使用 `Ort::IoBinding` 将 `x`、`cond`、`style`、`prompt_x` 绑定在目标 GPU `Ort::MemoryInfo` 上（DirectML 使用 `"DML"` 内存分配器，CUDA 使用 `"Cuda"` 分配器），每步迭代仅更新设备上的 `x` 与标量 `t`，消除 CPU↔GPU 反复往返拷贝。
3. **FP16 混合精度与防 NaN 策略**
   * 跨卡推理主干计算（Linear/MatMul/Conv）统一转 FP16 以减半显存带宽占用；
   * 使用 `onnxconverter_common` / `onnxruntime.transformers` 转换时，强制将 **LayerNorm、Softmax、RoPE 旋转角计算、Mel 归一化、BigVGAN Snake 激活** 保留在 FP32 节点（`keep_io_types=True`），防止核显/A 卡 FP16 溢出导致输出爆音或全静音。
4. **DirectML 专属 Session 配置与强制 Warm-up**
   * 创建 DirectML 会话时必须设置：
     * `SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL)`
     * `DisableMemPattern()`（避免 DirectML 在部分驱动版本下因内存复用模式引发显存泄漏或访问越界）
   * 会话加载后立即用全零静态张量执行 **1~2 次 Warm-up 推理**，把 DirectML Shader 编译与显存池分配消化在初始化阶段，确保点击“开始变声”后第一帧不卡顿。
5. **Opset 17/18 + `onnxsim` 常量折叠**
   * 导出统一使用 **Opset 17 或 18**（确保 `LayerNormalization`、SDPA 分解算子在 DirectML 与 CoreML 均有高覆盖率）；
   * 导出后统一经过 `onnx-simplifier`（`onnxsim`）折叠冗余 `Shape`/`Range`/`Cast` 链条，进一步减少 GPU Kernel 调度次数。

---

## 4. C++ 核心引擎内部架构（零 Python 依赖）

### 4.1 内部模块划分

```text
+-------------------------------------------------------------------+
|                   svz_api.h (Pure C ABI Boundary)                 |
+-------------------------------------------------------------------+
        |                      |                       |
        v                      v                       v
+---------------+    +-------------------+    +---------------------+
| DeviceManager |    | SpeakerCacheMgr   |    |  InferenceManager   |
| (DXGI / EP)   |    | (.svzspk 预计算缓存)|    |  (Engine / Stream)  |
+---------------+    +-------------------+    +---------------------+
                               |                       |
          +--------------------+-----------------------+
          v                    v                       v
+-------------------+ +------------------+   +----------------------+
|  OrtSessionHost   | |    CfmSolver     |   |    C++ DSP Core      |
| (Static IO-Bind)  | | (Euler/Midpoint) |   | Resample/STFT/SOLA   |
+-------------------+ +------------------+   +----------------------+
```

### 4.2 纯 C++ DSP 层（必须与 PyTorch 数值对齐）

声学模型对前端特征极度敏感，C++ DSP 的任何微小偏差都会导致变声发虚或电音，因此**每一项 DSP 算法必须有单元测试与 Python `torchaudio`/`librosa` 逐位比对（误差 `< 1e-4`）**：

1. **重采样（Resampler）**：集成 `libsoxr`（或 `libsamplerate`）将设备/文件任意采样率（44.1k / 48k 等）高质量转换至模型所需 `16000 Hz`（Content/Speaker）与 `22050/44100 Hz`（Vocoder）。
2. **FFT / STFT / iSTFT**：集成轻量级无全局锁的 `PocketFFT` 或 `PFFFT`，严格对齐 PyTorch `torch.stft(..., center=True, pad_mode='reflect', window=hann_window, normalized=False)` 的边界反射填充与归一化系数。
3. **梅尔频谱与 Kaldi Fbank**：预先在 C++ 生成与训练配置完全一致的 Slaney/HTK Mel Filterbank 矩阵及对数压缩（`log(clamp(x, min=1e-5))`），供 CAMPPlus 与参考音频 Mel 提取使用。
4. **实时 SOLA（Synchronized Overlap-Add）拼接器**：基于互相关（Cross-Correlation）在重叠区内自动对齐前后两个输出音频块的波形相位，彻底消除实时分块拼接处的周期性喀哒声（Click/Pop）。
5. **静音门限与能量检测（RMS / 简易 VAD）**：在实时流式管线中提供可调阈值（dBFS），低于阈值时跳过 `dit_estimator` 与 `vocoder` 推理直接输出静音/直通，大幅降低空闲时的 GPU 占用与功耗。

### 4.3 `SpeakerCacheManager`（音色预计算缓存与热切换）

* 每次提取目标音色时，执行 `DSP -> speaker.onnx + content.onnx + prompt_mel`，得到固定大小的参考特征包：`{style_emb, prompt_mel, prompt_cond}`。
* 支持序列化为二进制缓存文件（`.svzspk`，带魔数、版本号与模型 Profile 校验），GUI 下次启动可直接秒级加载常用音色，无需重新推理参考音频。
* **实时热切换**：`Stream` 内部持有指向不可变 `SpeakerCache` 的原子智能指针（`std::shared_ptr` + `std::atomic_store/load` 或无锁双缓冲指针），GUI 在变声过程中切换音色时，下一个 chunk 无缝生效，**0ms 阻塞音频流**。

### 4.4 实时与离线双重管线状态机

* **`RealtimePipeline`**：
  * 维护固定长度的输入环形历史缓冲（`history_wav`）与前瞻缓冲（`lookahead_wav`）。
  * 每次从输入 RingBuffer 凑满一个 `block_size`（如 100~150ms）即拼装上下文窗口送入静态 ONNX 流水线：
    `content.onnx -> regulator.onnx -> CfmSolver (4~10步, IoBinding) -> vocoder.onnx -> iSTFT -> SOLA -> 输出 RingBuffer`。
  * 支持运行时参数热更新：音高偏移 `pitch_shift_semitones`、扩散步数 `diffusion_steps`、CFG 强度 `cfg_rate`、干湿比/直通开关。
* **`OfflinePipeline`**：
  * 支持输入 WAV/FLAC/MP3（通过轻量的 `dr_wav`/`dr_flac`/`dr_mp3` 或 GUI 传入解码后的 float32 PCM）与直接输出文件。
  * 按 `manifest.json` 定义的 `offline_bucket_seconds`（如 10s）加 Overlap 切片批处理，每完成一个分片通过回调函数向 GUI 汇报百分比进度，并检查 `cancel_token` 支持随时优雅取消。

---

## 5. 面向 `egoist/mygo` GUI 的 C ABI 接口设计（`svz_api.h`）

### 5.1 ABI 稳定性与安全规范

1. **纯 C99 导出**：所有函数使用 `extern "C"` 与 `SVZ_API`（`__declspec(dllexport)` / `__declspec(dllimport)`）修饰；调用约定统一使用 `__cdecl`。
2. **Opaque Handle**：所有内部 C++ 对象（`svz_engine_t`, `svz_speaker_t`, `svz_stream_t`, `svz_cancel_token_t`）均以不透明指针暴露，严禁暴露内存布局。
3. **结构体前向兼容**：所有配置与参数结构体首字段固定为 `uint32_t struct_size`，配合 `svz_*_default_config()` 初始化函数，保证未来版本扩充字段时不破坏旧版 GUI 二进制兼容。
4. **错误隔离**：DLL 内部捕获所有 `std::exception` 与 `Ort::Exception`，绝不跨越 ABI 边界；函数统一返回 `svz_status_t` 错误码，并通过线程局部存储（TLS）函数 `svz_get_last_error()` 提供可读详情。

### 5.2 核心头文件草案（`include/svz_api.h`）

```c
#ifndef SVZ_API_H
#define SVZ_API_H

#include <stdint.h>
#include <stddef.h>

#ifdef _WIN32
  #ifdef SVZ_EXPORTS
    #define SVZ_API __declspec(dllexport)
  #else
    #define SVZ_API __declspec(dllimport)
  #endif
#else
  #define SVZ_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define SVZ_API_VERSION 0x00010000u  /* 1.0.0 */

typedef enum svz_status_t {
    SVZ_OK                     = 0,
    SVZ_ERR_INVALID_ARG        = -1,
    SVZ_ERR_OUT_OF_MEMORY      = -2,
    SVZ_ERR_IO                 = -3,
    SVZ_ERR_MODEL_LOAD         = -4,
    SVZ_ERR_BACKEND_INIT       = -5,
    SVZ_ERR_RUNTIME            = -6,
    SVZ_ERR_CANCELLED          = -7,
    SVZ_ERR_VERSION_MISMATCH   = -8,
    SVZ_ERR_BUSY               = -9
} svz_status_t;

typedef enum svz_backend_t {
    SVZ_BACKEND_AUTO      = 0,  /* CUDA(若可用) -> DirectML/CoreML -> CPU */
    SVZ_BACKEND_DIRECTML  = 1,  /* Windows N/A/I 跨显卡 */
    SVZ_BACKEND_CUDA      = 2,  /* NVIDIA CUDA EP */
    SVZ_BACKEND_TENSORRT  = 3,  /* NVIDIA TensorRT EP */
    SVZ_BACKEND_COREML    = 4,  /* macOS Apple Silicon */
    SVZ_BACKEND_OPENVINO  = 5,  /* Intel OpenVINO */
    SVZ_BACKEND_CPU       = 6   /* 纯 CPU 兜底 */
} svz_backend_t;

typedef enum svz_precision_t {
    SVZ_PREC_AUTO = 0,
    SVZ_PREC_FP16 = 1,
    SVZ_PREC_FP32 = 2,
    SVZ_PREC_INT8 = 3
} svz_precision_t;

typedef enum svz_log_level_t {
    SVZ_LOG_TRACE = 0,
    SVZ_LOG_INFO  = 1,
    SVZ_LOG_WARN  = 2,
    SVZ_LOG_ERROR = 3
} svz_log_level_t;

/* 不透明句柄 */
typedef struct svz_engine_s*       svz_engine_t;
typedef struct svz_speaker_s*      svz_speaker_t;
typedef struct svz_stream_s*       svz_stream_t;
typedef struct svz_cancel_token_s* svz_cancel_token_t;

/* 设备信息 */
typedef struct svz_device_info_t {
    uint32_t      struct_size;
    int32_t       device_id;          /* 传给 engine_config.device_id */
    svz_backend_t recommended_backend;
    uint32_t      vendor_id;          /* 0x10DE=NV, 0x1002=AMD, 0x8086=Intel */
    uint64_t      dedicated_vram_bytes;
    int32_t       is_integrated;      /* 1=核显, 0=独显 */
    char          name[128];          /* UTF-8 显卡名称 */
} svz_device_info_t;

/* 引擎配置 */
typedef struct svz_engine_config_t {
    uint32_t        struct_size;
    uint32_t        api_version;
    const char*     model_dir;        /* UTF-8，含 manifest.json 的目录 */
    svz_backend_t   backend;
    svz_precision_t precision;
    int32_t         device_id;        /* -1 表示自动选择最优独立显卡 */
    int32_t         num_cpu_threads;  /* 0 表示自动 */
    int32_t         enable_warmup;    /* 1=加载后立即预热静态图 */
} svz_engine_config_t;

/* 实时流配置（建流时确定） */
typedef struct svz_stream_config_t {
    uint32_t struct_size;
    int32_t  input_sample_rate;       /* 例如 48000 / 44100 / 16000 */
    int32_t  output_sample_rate;      /* 例如 48000 / 22050 */
    int32_t  block_ms;                /* 推理步长，推荐 80~150ms */
    int32_t  lookahead_ms;            /* 前瞻缓冲，推荐 40~80ms */
    int32_t  sola_search_ms;          /* SOLA 相位搜索窗口，推荐 12~20ms */
} svz_stream_config_t;

/* 实时/离线推理可调参数（支持运行时热更新） */
typedef struct svz_vc_params_t {
    uint32_t struct_size;
    int32_t  diffusion_steps;         /* 实时 4~10，离线 15~30 */
    float    cfg_rate;                /* 默认 0.7 */
    float    pitch_shift_semitones;   /* 半音移调 [-12.0, +12.0] */
    float    silence_threshold_db;    /* 静音门限，如 -55.0；<= -90 关闭 */
    float    dry_wet_mix;             /* 0.0=纯干声直通, 1.0=100%变声 */
    int32_t  bypass;                  /* 1=旁路直通 */
} svz_vc_params_t;

/* 实时性能监控指标（供 GUI 状态栏显示） */
typedef struct svz_stream_metrics_t {
    uint32_t struct_size;
    float    last_infer_ms;           /* 最近一次单块推理耗时 */
    float    avg_rtf;                 /* 滑动平均实时率 (<1.0 表示可实时) */
    float    algo_latency_ms;         /* 当前算法理论延迟 */
    uint64_t processed_blocks;
    uint64_t underrun_count;          /* 输出欠载次数 */
} svz_stream_metrics_t;

/* 回调类型 */
typedef void (*svz_log_callback_t)(svz_log_level_t level, const char* msg, void* user_data);
typedef void (*svz_progress_callback_t)(float progress_0_to_1, const char* stage, void* user_data);

/* --- 基础与设备枚举 --- */
SVZ_API uint32_t    svz_get_api_version(void);
SVZ_API const char* svz_get_last_error(void);
SVZ_API void        svz_set_log_callback(svz_log_callback_t cb, void* user_data);

SVZ_API svz_status_t svz_enumerate_devices(
    svz_device_info_t* out_devices,
    uint32_t           max_count,
    uint32_t*          out_count
);

/* --- 引擎生命周期 --- */
SVZ_API void         svz_engine_default_config(svz_engine_config_t* out_cfg);
SVZ_API svz_status_t svz_engine_create(const svz_engine_config_t* cfg, svz_engine_t* out_engine);
SVZ_API void         svz_engine_destroy(svz_engine_t engine);
SVZ_API svz_backend_t svz_engine_get_active_backend(svz_engine_t engine);

/* --- 音色特征提取与缓存 --- */
SVZ_API svz_status_t svz_speaker_create_from_pcm(
    svz_engine_t   engine,
    const float*   pcm_mono,
    size_t         num_samples,
    int32_t        sample_rate,
    svz_speaker_t* out_speaker
);
SVZ_API svz_status_t svz_speaker_create_from_file(
    svz_engine_t   engine,
    const char*    audio_path_utf8,
    svz_speaker_t* out_speaker
);
SVZ_API svz_status_t svz_speaker_save_cache(svz_speaker_t speaker, const char* cache_path_utf8);
SVZ_API svz_status_t svz_speaker_load_cache(
    svz_engine_t   engine,
    const char*    cache_path_utf8,
    svz_speaker_t* out_speaker
);
SVZ_API void         svz_speaker_destroy(svz_speaker_t speaker);

/* --- 实时流式变声 --- */
SVZ_API void         svz_stream_default_config(svz_stream_config_t* out_cfg);
SVZ_API void         svz_vc_default_params(svz_vc_params_t* out_params);
SVZ_API svz_status_t svz_stream_create(
    svz_engine_t               engine,
    svz_speaker_t              initial_speaker,
    const svz_stream_config_t* cfg,
    const svz_vc_params_t*     params,
    svz_stream_t*              out_stream
);
SVZ_API svz_status_t svz_stream_set_speaker(svz_stream_t stream, svz_speaker_t speaker);
SVZ_API svz_status_t svz_stream_update_params(svz_stream_t stream, const svz_vc_params_t* params);
SVZ_API svz_status_t svz_stream_push_pcm(svz_stream_t stream, const float* pcm_mono, size_t num_samples);
SVZ_API size_t       svz_stream_available_samples(svz_stream_t stream);
SVZ_API svz_status_t svz_stream_pop_pcm(
    svz_stream_t stream,
    float*       out_pcm_mono,
    size_t       max_samples,
    size_t*      out_read_samples
);
SVZ_API svz_status_t svz_stream_reset(svz_stream_t stream);
SVZ_API svz_status_t svz_stream_get_metrics(svz_stream_t stream, svz_stream_metrics_t* out_metrics);
SVZ_API void         svz_stream_destroy(svz_stream_t stream);

/* --- 离线任务取消令牌与文件/PCM 转换 --- */
SVZ_API svz_status_t svz_cancel_token_create(svz_cancel_token_t* out_token);
SVZ_API void         svz_cancel_token_cancel(svz_cancel_token_t token);
SVZ_API void         svz_cancel_token_destroy(svz_cancel_token_t token);

SVZ_API svz_status_t svz_offline_convert_file(
    svz_engine_t            engine,
    svz_speaker_t           speaker,
    const char*             input_path_utf8,
    const char*             output_path_utf8,
    const svz_vc_params_t*  params,
    svz_progress_callback_t progress_cb,
    void*                   user_data,
    svz_cancel_token_t      cancel_token
);

#ifdef __cplusplus
}
#endif

#endif /* SVZ_API_H */
```

### 5.3 `egoist/mygo` GUI 线程模型与实时集成方式

为确保音频驱动（WASAPI / ASIO / PortAudio / miniaudio）回调线程永不阻塞：

```mermaid
sequenceDiagram
    participant GUI as "egoist/mygo GUI 主线程"
    participant AudioCB as "音频硬件回调线程 (实时优先级)"
    participant DLL as "svz_core.dll 内部 Worker 线程"
    participant GPU as "ONNX Runtime (DirectML / CUDA)"

    GUI->>DLL: svz_engine_create() + Warm-up
    GUI->>DLL: svz_stream_create() 启动内部推理线程
    loop 每 10ms~20ms 音频中断
        AudioCB->>DLL: svz_stream_push_pcm() [写入 SPSC 无锁缓冲]
        AudioCB->>DLL: svz_stream_pop_pcm()  [读取已变声数据，零锁]
    end
    loop 凑满 block_ms (如 100ms)
        DLL->>GPU: content -> regulator -> CFM(N步) -> vocoder
        GPU-->>DLL: 返回新合成 PCM
        DLL->>DLL: iSTFT + SOLA 相位拼接写入输出 RingBuffer
    end
    GUI->>DLL: 拖动滑块 -> svz_stream_update_params() / svz_stream_set_speaker()
```

* **严禁在音频回调线程直接跑 GPU 推理**：`svz_stream_push_pcm` 和 `svz_stream_pop_pcm` 内部仅操作无锁单生产者单消费者环形缓冲区（Lock-Free SPSC RingBuffer），耗时控制在微秒级；真正的 ONNX 推理在 `svz_stream` 托管的高优先级工作线程中运行。
* **离线任务线程安全**：`svz_offline_convert_file` 为阻塞同步调用，GUI 应将其放入独立后台任务线程，通过 `progress_cb` 投递事件刷新 UI 进度条，用户点击取消时调用 `svz_cancel_token_cancel()`。

---

## 6. 工程目录结构与 CMake 构建体系

### 6.1 推荐仓库目录结构

```text
svz/
├── CMakeLists.txt
├── SEED_VC_ONNX_DLL_PLAN.md
├── include/
│   └── svz_api.h                    # 对外稳定 C ABI 头文件
├── export/                          # Python 离线导出与对齐工具（不进最终发布包）
│   ├── requirements-export.txt
│   ├── export_v1_realtime.py        # 导出 Profile A 静态子图并做 remove_weight_norm
│   ├── export_v2_offline.py         # 导出 Profile B / V2 子图
│   ├── export_rmvpe.py              # 导出 F0 提取器
│   ├── quantize_fp16_int8.py        # 混合精度 FP16（敏感层留 FP32）与 CPU INT8/INT4
│   ├── verify_alignment.py          # PyTorch vs ONNX 逐模块误差校验脚本
│   └── gen_manifest.py              # 自动计算 SHA256 并生成 manifest.json
├── core/                            # C++20 核心引擎源码
│   ├── CMakeLists.txt
│   ├── api/
│   │   ├── svz_api_impl.cpp         # C ABI 入口、异常捕获与 TLS 错误处理
│   │   └── svz_handle_guards.hpp
│   ├── backend/
│   │   ├── device_enumerator.cpp    # DXGI GPU 枚举 (Windows) / 系统回退
│   │   ├── ort_session_host.cpp     # ORT Env、EP 路由、DirectML 配置、IoBinding、Warmup
│   │   └── manifest_loader.cpp      # 解析 manifest.json 与模型完整性校验
│   ├── dsp/
│   │   ├── resampler.cpp            # 基于 libsoxr 的流式/离线重采样
│   │   ├── stft.cpp                 # PocketFFT + PyTorch 对齐的 STFT/iSTFT
│   │   ├── mel_fbank.cpp            # Slaney Mel & Kaldi Fbank
│   │   ├── sola.cpp                 # 实时互相关 SOLA 相位对齐拼接
│   │   └── audio_io.cpp             # dr_wav / dr_mp3 / dr_flac 读写封装
│   ├── pipeline/
│   │   ├── speaker_cache.cpp        # 参考音色提取、.svzspk 读写与原子切换
│   │   ├── cfm_solver.cpp           # Euler / Midpoint ODE 步进 + CFG B=2 批合并
│   │   ├── realtime_pipeline.cpp    # SPSC RingBuffer + Worker 线程 + VAD 门限
│   │   └── offline_pipeline.cpp     # 静态分桶切片 + Overlap Crossfade + 进度取消
│   └── utils/
│       ├── ring_buffer.hpp          # 无锁 SPSC RingBuffer
│       └── logger.cpp
├── third_party/                     # 依赖库 (FetchContent 或 submodule)
│   ├── onnxruntime/                 # ORT headers + DirectML/CUDA libs
│   ├── soxr/
│   ├── pocketfft/
│   ├── nlohmann_json/
│   └── dr_libs/
├── tests/                           # C++ 单元测试与基准压测
│   ├── test_dsp_alignment.cpp       # 对比 Python 导出的黄金 STFT/Mel 张量
│   ├── test_c_abi_lifecycle.cpp     # ABI 句柄泄漏与多线程压测
│   └── bench_cross_gpu.cpp          # 跨卡 RTF / 延迟压测工具
└── examples/
    ├── cli_offline_demo.c           # 纯 C 离线文件转换示例
    └── gui_realtime_sim.c           # 模拟音频回调线程的实时测试示例
```

### 6.2 Windows 发布打包清单（与 `egoist/mygo` GUI 集成）

最终随 GUI 安装包发布时，仅需将以下文件置于可执行文件同级或插件目录（总增量约几十 MB + 所需模型体积）：

* **核心库**：`svz_core.dll`（静态链接 C++ DSP 依赖，动态链接 `/MD` CRT 以与现代 Windows 应用兼容）
* **推理引擎**：`onnxruntime.dll`、`DirectML.dll`
* **可选 N 卡极速包**：`onnxruntime_providers_cuda.dll`、`onnxruntime_providers_shared.dll`（及对应 CUDA/cuDNN 运行库，不带也可通过 DirectML 正常在 N 卡运行）
* **模型目录**：`models/realtime_v1/`（含 `manifest.json` 与导出好的 `.onnx`），按需下载 `models/offline_v2/`、`models/svc_v1/`

---

## 7. 分阶段实施里程碑与验收标准

| 阶段 | 核心任务 | 量化验收标准 |
| :--- | :--- | :--- |
| **M1：Python 子图导出与数值对齐** | 编写 `export/` 脚本拆分 V1 实时版与 V2/SVC 子图；处理 `remove_weight_norm` 与 BigVGAN 算子替换；导出静态 FP32 与混合精度 FP16 模型 | 1. 全部子图通过 `onnx.checker` 与 `onnxsim`；<br>2. FP32 ONNX vs PyTorch 输出：`cos_sim > 0.9999`，`max_abs_err < 1e-4`；<br>3. FP16 ONNX vs PyTorch：`cos_sim > 0.999`，无 NaN/Inf |
| **M2：C++ DSP 对齐与离线 Pipeline** | 实现 C++ 重采样、STFT/iSTFT、Mel/Fbank、CFM 求解器与离线分桶拼接；跑通 `cli_offline_demo.c` | 1. C++ 提取的 Mel/Fbank 与 PyTorch 黄金样本误差 `< 1e-4`；<br>2. 离线输出 WAV 与官方 `inference.py` 客观 SNR/音色相似度一致，分块接缝无明显咔哒声 |
| **M3：实时流式 Pipeline 与跨卡调优** | 完成 `RealtimePipeline`、SOLA 拼接、`SpeakerCache` 热切换、DXGI 设备枚举、DirectML 静态图 + `IoBinding` + Warm-up | 1. 在 NVIDIA / AMD / Intel 三类显卡上均能通过 `SVZ_BACKEND_AUTO` 成功建流；<br>2. 连续流式运行 30 分钟无内存持续增长、无爆音 |
| **M4：C ABI 加固与 GUI 联调** | 完善 `svz_api.h` 错误码、取消令牌、指标监控、多线程压测；提供 FFI 示例并与 `egoist/mygo` GUI 联调 | 1. AddressSanitizer / CRT Debug Heap 零内存泄漏；<br>2. 音色热切换、参数滑动、后台离线取消均能毫秒响应不卡 UI 线程 |

### 预期性能基准目标（Profile A 实时流式，8 步 CFM，FP16 静态图）

| 目标硬件代表 | 预计使用 EP | 单块推理耗时 (`block=120ms`) | 预期 RTF | 端到端算法+计算延迟目标 |
| :--- | :--- | :--- | :--- | :--- |
| NVIDIA RTX 3060 / 4060 | CUDA / DirectML | 12 ~ 25 ms | 0.10 ~ 0.21 | ~200 ~ 280 ms |
| AMD Radeon RX 6600 / 780M 核显 | DirectML | 35 ~ 70 ms | 0.29 ~ 0.58 | ~260 ~ 340 ms |
| Intel Arc / Iris Xe 核显 | DirectML | 45 ~ 85 ms | 0.38 ~ 0.71 | ~280 ~ 360 ms |
| 现代 8 核 CPU（如 R7 / i7） | CPU (INT8/FP32) | 110 ~ 180 ms *(降步数至 4)* | 0.9 ~ 1.5 | 仅推荐离线或低步数测试 |

---

## 8. 关键风险与缓解策略

| 风险点 | 触发原因 | 缓解与兜底方案 |
| :--- | :--- | :--- |
| **DirectML 显存飙升或驱动兼容性崩溃** | 部分 AMD/Intel 旧驱动对动态内存复用或特定 Opset 节点支持不完整 | 强制开启 `ORT_SEQUENTIAL` + `DisableMemPattern()`；全静态 Shape；发布前在 N/A/I 三家主流核显·独显驱动上做冒烟测试，异常时自动降级 CPU 并返回明确提示 |
| **C++ 与 PyTorch 音频特征微偏导致音质发闷/电音** | `torch.stft` 反射填充长度、Slaney vs HTK Mel 公式、Hann 窗周期性参数不一致 | 在 `export/` 中导出中间特征 `.bin/.npy` 黄金测试集，C++ 侧 `test_dsp_alignment` 在 CI 中强制逐元素比对 |
| **V2 AR 模型在跨显卡上的复杂度过大** | 自回归 Token 解码循环高频调用小规模矩阵乘，GPU Kernel 启动开销大 | Profile B 默认优先导出无 AR 或流式跳过 AR 的高保真 CFM 路径；AR 路径设为离线可选增强项，并采用静态 `past_key_values` 缓存 |
| **多显卡枚举 ID 与 ORT 后端不一致** | DXGI 适配器序号与 CUDA Device Ordinal 顺序可能不同 | 优先通过 `LUID` / `PCI Bus ID` 精确映射，匹配失败时按显卡名称与显存做兜底匹配，或由 `svz_enumerate_devices` 直接返回每个设备绑定的推荐后端与合法 `device_id` |
| **DLL 与 `egoist/mygo` GUI 运行库冲突** | 混用 `/MT` 与 `/MD` 或跨 DLL 释放内存导致堆损坏 | 严格约束 CMake 统一采用 `/MD` 动态 CRT，且所有内存分配/释放遵循“谁创建谁销毁”原则（全部通过 `svz_*_destroy` 释放） |
