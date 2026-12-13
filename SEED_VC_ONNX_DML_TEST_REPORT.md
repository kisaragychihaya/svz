# Seed-VC ONNX 交付包 DirectML EP 实测报告

> 测试对象：`G:\我的云端硬盘\seed_vc_onnx_delivery`（Gemini 导出的 M1 阶段产物）
> 测试日期：2026-12-13
> 测试环境：Windows 11 + UV (CPython 3.12.3) + `onnxruntime-directml 1.24.4`
> 硬件设备：NVIDIA GeForce RTX 4060 Laptop GPU（8GB，驱动 610.88）+ Intel(R) Arc(TM) Graphics 核显（驱动 32.0.101.9175）

---

## 1. 总体结论

- **交付产物完整**：4 套 Profile 共 **24 个 manifest 模型 SHA256 全部校验通过（24/24）**；45 个 ONNX 子图全部为 **Opset 17**；除 `speaker`（动态 `T_ref`）和 V2 AR 的 KV-cache 外，其余 **40 个图均为 100% 静态图**（`Shape=0, Range=0`）。
- **RTX 4060 DML 端到端达标**：`realtime_v1`（8 步）RTF 为 **0.238 ~ 0.276**，优于交付包在 Tesla T4 CUDA EP 上的 0.321；`offline_v2`（25 步 + FP32 BigVGAN）RTF 为 **0.616**（T4 CUDA 为 0.490）。输出 Log-Mel 频谱与 T4 参考相似度达 **0.9989 ~ 0.9990**。
- **Intel Arc 核显 DML 可用但需调参**：`realtime_v1` 8 步 RTF=1.472（需降至 4 步才能满足实时）；`offline_v2` RTF=3.339，适合离线转换。
- **发现 1 个 DML 兼容性问题与 2 处交付缺项**：`rmvpe_fp16.onnx` 在 DML 初始化失败并回退 CPU（改用 `rmvpe_fp32.onnx` 已验证解决）；`offline_v1_svc` 缺少 `content`/`speaker` 子图接线，且 4 套模型缺少 Whisper / SVC 的端到端推理示例。

---

## 2. 测试环境与设备映射

使用 UV 在项目根目录创建隔离环境（零 PyTorch 依赖）：

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe onnxruntime-directml numpy scipy librosa soundfile onnx
```

通过 DXGI `EnumAdapters1`（`verify_dml/dxgi_enum.py`）确认 DML `device_id` 映射：

| DML `device_id` | 显卡名称 | VendorId | 独立显存 | 备注 |
| :--- | :--- | :--- | :--- | :--- |
| 0 | NVIDIA GeForce RTX 4060 Laptop GPU | `0x10DE` | 7956 MB | 默认独显，DML 首选 |
| 1 | Intel(R) Arc(TM) Graphics | `0x8086` | 128 MB（+共享内存） | 核显，DML 可用 |
| 2, 3 | Intel(R) Arc(TM) Graphics | `0x8086` | 128 MB | 同名镜像适配器（不同 LUID），GUI 枚举需去重 |
| 4 | Microsoft Basic Render Driver | `0x1414` | 0 MB | 软件渲染器，需过滤 |

Session 配置遵循计划规范：`ORT_SEQUENTIAL` + `enable_mem_pattern=False` + `ORT_ENABLE_ALL`。

---

## 3. 端到端推理实测

### 3.1 性能与 RTF 汇总

| Profile | 测试音频 | RTX 4060 DML | Intel Arc DML | 纯 CPU EP | Gemini T4 CUDA（参考） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `realtime_v1`（8步，FP16） | 样例 12.48s | **3.047s（RTF 0.244）** | — | 308.97s（RTF 24.759） | 4.006s（RTF 0.321） |
| `realtime_v1`（8步，FP16） | `录音 (2).m4a` 5.78s → `template.mp3` | **1.593s（RTF 0.276）** | 8.512s（RTF 1.472） | — | — |
| `realtime_v1`（8步，FP16） | `template.mp3` 20.03s → `录音 (2).m4a` | **4.768s（RTF 0.238）** | — | — | — |
| `offline_v2`（25步，FP32 BigVGAN） | 样例 12.48s | **7.685s（RTF 0.616）** | — | — | 6.119s（RTF 0.490） |
| `offline_v2`（25步，FP16 BigVGAN） | 样例 12.48s | 7.919s（RTF 0.635） | — | — | — |
| `offline_v2`（25步，FP32 BigVGAN） | `录音 (2).m4a` 5.78s → `template.mp3` | **3.560s（RTF 0.616）** | 19.306s（RTF 3.339） | — | — |
| `offline_v1_whisper`（8步，FP32 BigVGAN） | `录音 (2).m4a` 5.78s → `template.mp3` | DiT 1.07s，正常出声 | DiT 6.06s，正常出声 | — | — |
| `offline_v1_svc`（44.1kHz） | 全子图 DML 冒烟测试 | 换 FP32 RMVPE 后通过 | 同左 | — | — |

> 注：端到端耗时均不含模型首次加载时间；`realtime_v1` 尚未启用 IoBinding。

### 3.2 关键子图 DML 耗时与节点覆盖（RTX 4060 / Intel Arc）

| Profile | 子图 | RTX 4060 DML | Intel Arc DML | CPU EP | DML 节点覆盖 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `realtime_v1` | `content_fp16` (XLSR) | **5.5 ~ 9.0 ms** | 86.4 ms | 162.8 ms | 615 / 615（100%） |
| `realtime_v1` | `dit_estimator_fp16`（单步 B=2） | **5.5 ~ 14.1 ms** | 33.0 ms | 82.8 ms | 797 / 797（100%） |
| `realtime_v1` | `hift_vocoder_fp16` | **22.0 ms** | 81.1 ms | 150.0 ms | 583 / 583（100%） |
| `realtime_v1` | `regulator(_prompt)_fp16` | **1.0 / 1.7 ms** | 1.3 / 1.4 ms | 2.5 / 4.8 ms | 55 / 55（100%） |
| `realtime_v1` | `speaker_fp32` (CAMPPlus) | 16.8 ms（动态 Shape 回落） | 30.2 ms | **4.6 ms** | 1095 DML + 368 CPU |
| `offline_v2` | `content_fp16` (ASTRAL) | **50.1 ms** | 423.4 ms | 964.1 ms | 2000 / 2000（100%） |
| `offline_v2` | `dit_estimator_fp16`（单步 B=2） | **109.3 ms** | 570.8 ms | 1240.1 ms | 1315 / 1315（100%） |
| `offline_v2` | `bigvgan_vocoder_fp16` | **894.3 ms** | 3689.4 ms | 121586 ms | 1778 / 1778（100%） |
| `offline_v2` | `ar_prefill_fp16` / `ar_decode_step_fp16` | **17.8 / 5.7 ms** | 80.5 / 18.1 ms | 133.1 / 12.8 ms | 部分 Shape/Gather 回落 CPU |
| `offline_v1_whisper` | `content_fp16` (Whisper-Small) | **107.6 ms** | 581.2 ms | 873.1 ms | 490 / 490（100%） |
| `offline_v1_whisper` | `dit_estimator_fp16`（单步 B=2） | **135.3 ms** | 693.2 ms | 1846.7 ms | 1410 / 1410（100%） |
| `offline_v1_svc` | `rmvpe_fp16` | **初始化失败，回退 CPU** | 同左 | 179.3 ms | 0（DML 融合报错） |
| `offline_v1_svc` | `rmvpe_fp32`（替代方案） | **31.3 ms** | — | — | 326 / 326（100%） |
| `offline_v1_svc` | `dit_estimator_fp16`（单步 B=2） | **233.7 ms** | 1271.0 ms | — | 1618 / 1618（100%） |
| `offline_v1_svc` | `bigvgan_44k_vocoder_fp32` / `fp16` | **1629 / 1745 ms** | 9267 / 8685 ms | — | 1340 / 1778（100%） |

---

## 4. 数值精度与输出质量验证

### 4.1 为什么不能用波形 SNR 直接对比后端输出

扩散模型（CFM/DiT）在多步 Euler ODE 迭代中会对 FP16 的微小舍入误差产生轨迹分叉，随后实时管线中的 SOLA 互相关对齐会选中不同的相位偏移（实测 DML vs CPU 偏移约 1.54ms）。因此即使感知内容一致，逐样本波形余弦相似度也很低：

- `realtime_v1`：DML vs CPU 波形 cos = `0.046`，DML vs T4 = `0.040`，**CPU vs T4 也仅 `0.039`**（交付包内参考 WAV 生成时的随机状态/参数与当前脚本不完全一致）。
- `offline_v2`：DML vs T4 波形 cos = `0.384`。

### 4.2 Log-Mel 频谱感知一致性（推荐验收指标）

| 对比项 | Log-Mel 余弦相似度 | MAE |
| :--- | :--- | :--- |
| `realtime_v1`：DML(RTX 4060) vs T4 参考 | **0.99892** | 0.1985 |
| `realtime_v1`：CPU vs T4 参考 | 0.99872 | 0.1992 |
| `offline_v2`（FP32 声码器）：DML vs T4 参考 | **0.99901** | 0.1595 |
| `offline_v2`（FP16 声码器）：DML vs T4 参考 | 0.99881 | 0.1719 |
| 真实音频 `realtime_v1`：RTX 4060 DML vs Intel Arc DML | **0.99808** | 0.2739 |
| 真实音频 `offline_v2`：RTX 4060 DML vs Intel Arc DML | **0.99583** | 0.3529 |

所有输出 WAV 均无 NaN/Inf、无异常直流偏移（DC < 2e-4）、无削波爆音（峰值 0.99 / 0.999 为 DSP 输出限幅）。

### 4.3 子图级精度补充

- `speaker_fp32`（真实 Kaldi Fbank）：DML vs CPU FP32 余弦相似度 **1.000000**（最大误差 < 7.4e-6）。
- `hift_vocoder_fp32`（真实 Mel `[1,80,70]`）：DML vs CPU FP32 余弦相似度 **1.000000**；FP16 幅度谱 cos 为 `0.9987`（RTX 4060）/ `0.9995`（Intel Arc）。
- `offline_v2` `content_fp16`（ASTRAL BSQ 量化）：随机白噪声下离散 token 一致率较低（65.7% / 8.0%）；**真实语音**下 wide(2048) token 一致率为 **92.59%**（RTX 4060）/ **81.16%**（Intel Arc），经 Regulator 后的连续特征 `cond` 与 CPU FP32 余弦相似度为 **0.9913**（RTX 4060）/ **0.9746**（Intel Arc），端到端 Log-Mel 仍保持 0.999。

---

## 5. 问题清单与规避方案

### 5.1 [兼容性问题] `rmvpe_fp16.onnx` 在 DML 初始化失败
- **现象**：RTX 4060 与 Intel Arc 的 DML 均报 `DmlGraphFusionHelper.cpp(588): E_INVALIDARG (0x80070057)`，ORT 捕获后禁用 DML 并重试为纯 CPU Session（179ms）。
- **根因**：`export_rmvpe.py` 将 `GRU` 保留在 FP32（`extra_op_block_list=["GRU"]`），导致 FP16 主干与 FP32 GRU 之间的混合精度子图触发 ORT 1.24.4 DML 图融合错误。
- **规避方案（已验证）**：DML 后端直接加载 **`rmvpe_fp32.onnx`**，100% 节点在 DML 执行（31.3ms），与 FP16(CPU) 输出余弦相似度 `0.999998`；或在 C++ 中为 RMVPE 单独创建 CPU EP Session。
- **接线注意**：`rmvpe` 输出 `f0_salience` 为 `[1, 1024, 360]`，而 `offline_v1_svc` 的 `regulator` 期望 `f0` 为 `[1, 1000]`（10s @ 100Hz），需截取前 1000 帧并解码为 Hz。

### 5.2 [交付缺项] `offline_v1_svc` 模型不完整 & 缺少 Whisper/SVC 推理示例
- `offline_v1_svc/manifest.json` 中 `content` 与 `speaker` 均为 `null`，无法独立从原始音频提取特征；需复用 `offline_v1_whisper` 的 `content`（Whisper-Small encoder）与 `speaker`（CAMPPlus）。
- `offline_v1_whisper` 的 content 输入为 `whisper_mel [1, 80, 3000]`（16kHz、n_fft=400、hop=160、80 维 Whisper log-mel），而非 `wav_16k`；输出 `[1, 1500, 768]` 需切片为 `[:, :500, :]`（chunk）与 `[:, :100, :]`（prompt）送入 Regulator。
- 已在 `verify_dml/test_whisper_and_svc.py` 中补齐 NumPy 版 Whisper Mel 预处理与端到端推理，并在 RTX 4060 / Intel Arc DML 上验证通过。

### 5.3 [性能优化] C++ 引擎落地建议
1. **启用 DML IoBinding 零拷贝（已验证）**：ORT 1.24.4 中通过 `IOBinding` + `OrtValue.ortvalue_from_numpy(..., "dml", 0)` + `bind_ortvalue_input/output` 绑定常驻张量，`realtime_v1` DiT 单步从 **5.51ms 降至 4.54ms**（提升约 18%），输出 `cos=1.000000`。
2. **BigVGAN 默认使用 FP32**：在 DML 上 FP16 BigVGAN 并不比 FP32 快（22kHz：894ms vs ~900ms；44kHz：1745ms vs 1629ms），且 FP16 存在精度损失，离线高质量场景应默认 FP32。
3. **`speaker_fp32.onnx` 静态化或放 CPU**：当前动态 `T_ref` 导出残留 **105 个 `Shape` 算子**，引起 368 个 `Where/Equal/Gather` 节点回落 CPU（16~24ms）。建议按固定 10s（`[1, 998, 80]`）重新导出并用 `onnxsim` 常量折叠；或直接在 CPU EP 执行（4.6ms，每音色仅一次）。
4. **Intel Arc 实时降步数 & 跳过 AR**：Arc 上 `realtime_v1` 8 步 RTF=1.47，建议 Arc 默认 `diffusion_steps=4`；V2 AR 子图含 KV-cache `Slice/Concat/Gather` CPU 回落，在 Arc 上 `ar_decode_step`（18.1ms）慢于纯 CPU（12.8ms），跨卡默认走非 AR 的 CFM 路径。
5. **V2 离线保真选项**：对音色/内容敏感度极高的场景，可提供 `content_fp32.onnx` 选项以消除 BSQ 量化边界的 FP16 翻转。

### 5.4 [工程避坑] 分发与系统兼容
- **Google Drive 流式读取**：未缓存的大模型在 G: 盘上读取耗时 60~100s/个，多进程并发读取会触发 `OSError: [Errno 22] Invalid argument`。测试与部署前必须将模型落盘到本地 SSD（本项目已复制至 `models/`）。
- **中文 Windows 错误编码**：DML 错误消息包含 GBK 编码字节，会导致 ORT Python 绑定抛出 `UnicodeDecodeError`；C++ 侧捕获 `Ort::Exception` 时需做本地编码到 UTF-8 的安全转换。
- **DXGI 设备枚举去重**：需过滤 `DXGI_ADAPTER_FLAG_SOFTWARE`（`Flags & 0x2`），并对多 LUID 的同名核显/虚拟显示适配器去重。

---

## 6. 复现命令与产物索引

### 6.1 快速复现

```bash
# Profile A: realtime_v1 (DML)
.venv/Scripts/python.exe "G:\我的云端硬盘\seed_vc_onnx_delivery\examples_onnx\infer_realtime_v1_ort.py" \
  --model-dir models/realtime_v1 \
  --source verify_dml/audio/source_recording.wav \
  --target verify_dml/audio/target_template.wav \
  --output verify_dml/outputs/rt_v1_rec2tpl_rtx.wav \
  --device dml

# Profile B: offline_v2 (DML + FP32 BigVGAN)
.venv/Scripts/python.exe "G:\我的云端硬盘\seed_vc_onnx_delivery\examples_onnx\infer_offline_v2_ort.py" \
  --model-dir models/offline_v2 \
  --source verify_dml/audio/source_recording.wav \
  --target verify_dml/audio/target_template.wav \
  --output verify_dml/outputs/off_v2_rec2tpl_rtx_fp32voc.wav \
  --device dml --vocoder-fp32
```

### 6.2 测试脚本与数据（`verify_dml/`）

- `check_artifacts.py` / `artifact_report.json`：45 个 ONNX 图静态检查与 24 个模型 SHA256 校验。
- `bench_subgraphs.py` / `subgraph_bench*.json`：全子图 DML（RTX 4060 + Intel Arc）vs CPU 节点分配、精度与耗时压测。
- `dxgi_enum.py`：DXGI 显卡枚举与 DML `device_id` 映射。
- `test_iobinding.py`：DML `IoBinding` 零拷贝验证。
- `check_real_inputs.py` / `compare_audio.py`：真实 Mel/Fbank 子图精度与端到端 Log-Mel 对比。
- `run_e2e_user.py` / `user_e2e_results.json`：工作区真实音频双向转换测试。
- `test_whisper_and_svc.py`：`offline_v1_whisper` 端到端与 `offline_v1_svc` 全子图 DML 冒烟测试。
- `outputs/`：11 个实测输出 WAV 文件。
