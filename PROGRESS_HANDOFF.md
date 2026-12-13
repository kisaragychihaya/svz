# M3 实时流式开发进度交接文档（2026-12-13）

> 本文档供接续开发者（Gemini）冷启动使用。总方案见 `SEED_VC_ONNX_DLL_PLAN.md`（含 M1/M2/M2.5 完整验收记录与踩坑），M1 实测报告见 `SEED_VC_ONNX_DML_TEST_REPORT.md`。
> Git 仓库已建：首个提交 `5c041c6`（M1+M2+M2.5）。**M3 全部改动已 WIP 提交（见 `git log` 最新一条），工作树干净，可直接 `git status`/`git diff HEAD~1` 查看。**

## 一、当前状态总览

| 里程碑 | 状态 | 关键证据 |
| :--- | :--- | :--- |
| M1 Python 子图导出 | ✅ 完成 | 45 子图静态、SHA256 全过（见报告 md） |
| M2 离线 Pipeline | ✅ 完成 | mel 8.5e-5 / fbank 7.6e-6；DML 端到端 Log-Mel 0.9824~0.9828 |
| M2.5 多后端运行时 | ✅ 完成 | CMake `-DSVZ_ORT_RUNTIME=AUTO|DML|CUDA|OPENVINO|NONE`；CUDA Log-Mel 0.99942、OpenVINO 0.99915、DML 逐比特回归 |
| M3 实时流式 Pipeline | 🔧 **进行中，功能已跑通但未达验收** | 见下节"当前卡点" |
| Linux 移植 | 📋 TODO（已列计划文档） | — |

## 二、环境要点（已踩平，勿重走）

- Windows 11 + Git Bash；VS2022 自带 CMake/Ninja 不在 PATH：
  ```
  CMAKE="/c/Program Files/Microsoft Visual Studio/2022/Community/Common7/IDE/CommonExtensions/Microsoft/CMake/CMake/bin/cmake.exe"
  "$CMAKE" -S . -B build -G "Visual Studio 17 2022" -A x64          # 默认 DML 运行时
  "$CMAKE" -S . -B build_cuda -A x64 -DSVZ_ORT_RUNTIME=CUDA        # CUDA（build_cuda 已配好）
  "$CMAKE" -S . -B build_ov -A x64 -DSVZ_ORT_RUNTIME=OPENVINO      # OpenVINO（build_ov 已配好）
  "$CMAKE" --build build --config Release
  ctest 在同目录 .../CMake/bin/ctest.exe，用 -C Release
  ```
- `.venv`（Python 3.12，uv 建的**没有 pip**）：onnxruntime-directml、librosa、soundfile、numpy 都有；装包用 `uv` 或直接 curl PyPI wheel。
- 模型在 `models/{offline_v2,realtime_v1,...}`（本地副本，勿读 G: 原盘大文件）。
- Python 参考实现：`G:\我的云端硬盘\seed_vc_onnx_delivery\examples_onnx\`（`infer_realtime_v1_ort.py`、`infer_offline_v2_ort.py`、`dsp_numpy.py`——读 .py 小文件没问题）。

## 三、M3 已完成的工作（全部已提交）

1. **`core/pipeline/realtime_pipeline.hpp/.cpp`**：完整实时状态机，逐块流程：
   输入 SPSC 环 → 流式 soxr(`SoxrStream`，in_sr→16k) → 3s 滑窗 `hist16k_` 环形缓冲（零填充语义）→ content(48000)→末 41 帧→regulator→cat prompt_cond(172)→CFG×2 Euler CFM（mt19937 全帧绘制后 pin 零 prompt 区、每步后重零 prompt 区——**这处刚修过，漏了会污染 DiT 输入**）→ hift vocoder(mag/phase)→`hift_istft`(n_fft=16,hop=4)→ 按尾瞻 8 帧切片 → `sola_crossfade`(block=6656, search=441) → 22050 块 → 流式重采样到 out_sr → 输出 SPSC 环。
   - worker 线程 2ms 轮询；`set_speaker` 拷贝快照(~344KB)互斥换 shared_ptr；`update_params` 原子换（steps 钳 1..32、cfg 0..4）；静音门限（RMS < threshold 跳 6 会话输出零）；bypass 直通（独立 16k→out 重采样器）；reset 复位。
   - 尺寸全部取自 manifest 静态形状；config 的 block/lookahead_ms 仅用于延迟显示，sola_search_ms 实际生效（钳 128..sr/12.5）。
2. **ABI 层** `svz_api_impl.cpp`：`svz_stream_*` 占位已全部替换为真实实现（push/pop/available/set_speaker/update_params/reset/get_metrics）。
3. **`examples/gui_realtime_sim.c`**（计划 §6.1 的 GUI 仿真）：捕获线程 20ms 块实时节奏 push、主线程同节奏 pop 写 WAV、流中途同值 set_speaker+update_params 热切换、打印 metrics 与峰值 RSS。CMake 目标已加（dr_wav 读 wav，注意本版 dr_wav API：`open_file_and_read_pcm_frames_f32(path,&ch,&sr,&len,NULL)`、`init_file_write(&wav,path,&fmt,NULL)`）。
4. **`ort_session_host.cpp` 后端选择重写**（修 AUTO bug）：偏好链 `[请求后端, ...降级]`，AUTO=CUDA→DML→CPU；**每个候选做真实 probe append**（DML 版 onnxruntime.dll 也导出 CUDA 符号，只查符号会把 AUTO 引向失败——必须 probe 追加）。显式请求失败也会沿链降级。
5. `engine_internal.hpp`：`NamedTensor` 加了 3 参构造（MSVC 花括号聚合嵌套翻车，调用处用扁平 `NamedTensor{"x",{shape},data}`）。

## 四、当前卡点（验收未过，下一步就是修这个）

**现象**：C++ 仿真输出 vs Python 参考（同机同参数 DML、同 seed 语义）Log-Mel cos 仅 **0.835~0.849**，而种子敏感度基线（ref seed42 vs seed999）= **0.9906**。M2 离线同款对比是 0.9824——所以这是**系统性功能差异**，不是噪声实现差异。

**已排除**：
- 输入重采样拓扑（48k→16k 单级 vs 参考的 48k→22050→16k 双级）：用预重采样的 22k 输入跑 C++ 仍为 0.831，**排除**。
- prompt 区每步归零：已修（原来漏了），但修后仍 0.835——修得对但不是主因。
- 说话人数据/会话名/dtype：已验证全部 float32、名字与参考一致；`SpeakerData` 复用 M2 离线三件套（style/prompt_cond/prompt_x）。

**已定位到第一阶段**：逐块 dump（`SVZ_RT_DUMP_PREFIX=<dir>` 环境变量，dump `win`(48000)/`cond`(242×384)/`mel`(80×70) 到 `<prefix>_blkNN_{win,cond,mel}.f32`）+ Python 复算对比：
- **block 0 的 `win` maxerr = 0.52**（参考窗 = `np.pad(src16,(48000,0))[6315:54315]`，即 [41685 零 + 前 6315 个 16k 样本]）——窗口构建/重采样链路有硬伤，cond cos 随之只有 0.86。
- 注意：我最后一个 debug 脚本把参考窗错切成了 `padded[:48000]`（全零），那次相关性检查作废，**需要用正确切片 `padded[end-48000:end]`（end=54315）重查**。

**待查假设（按优先级）**：
1. **流式 soxr 启动群延迟**：`SoxrStream` 首个 `soxr_process` 返回数会少于请求（滤波器延迟），staging 累积虽最终不丢样，但前若干块的 16k 样本可能整体偏移若干毫秒 → 窗口内容错位。验证法：dump 的 win 与参考窗做互相关找偏移量；若恒定小偏移，给 in_resampler 预热（先喂 48000 零再开始）或在开始时补偿延迟。
2. **in_chunk 消费节奏**：worker 每轮只 resample 一个 in_chunk（8704@22050）再抽块，staging 水位波动导致块边界相对参考整体漂移。验证法：对比 blk01/blk02 的 win 偏移是否逐块累积。
3. hist 环形窗口逻辑（`win[i]=hist[(head+i)%N]`）——复查过貌似正确，但 offset 未排除时用 dump 直接对照最省事。

**调试资产（现成）**：
- 黄金：`verify_dml/outputs/rt_v1_ref_seed42.wav`、`rt_v1_ref_seed999.wav`（Python 参考，DML，source_recording→target_template，steps8/cfg0.7）。
- C++ 输出：`verify_dml/outputs/rt_v1_cpp_sim.wav`（48k 输入版）、`rt_v1_cpp_sim22k.wav`（22k 输入版）。
- 预重采样输入：`verify_dml/audio/source_22k_for_rt.wav`。
- 逐块 dump：`%TEMP%/rtdump/cpp_blk00_*.f32` 等（重跑 `SVZ_RT_DUMP_PREFIX=$TEMP/rtdump build/examples/Release/gui_realtime_sim.exe models/realtime_v1 verify_dml/audio/source_22k_for_rt.wav verify_dml/audio/target_template.wav <out> 1` 可再生成）。
- 对比脚本套路：见会话或自写——`mel_of`/`compare_mel` 可从 `verify_dml/compare_audio.py` import（会走 G: 的 dsp_numpy，小文件可读）。

**验收标准**（计划 §6）：C++ vs ref42 的 Log-Mel cos ≥0.99（至少也要 ≈ 基线 0.9906）；RTF：DML 已测 avg_rtf≈0.20（RTX 4060），达标；爆音/内存：尚未做严格 soaki（30min），sim 已有峰值 RSS 打印。

## 五、M3 遗留小账（修完卡点后再处理）

- **尾部 flush**：流结束时不足一个 in_chunk 的尾巴（<~0.4s）不转换（worker 按整 in_chunk 消费）。GUI 连续运行无感，停止时会丢尾。可考虑 M4 加 `svz_stream_flush()`。
- **reset() 与 worker 的竞态**：reset 在流运行时调用与 worker 有理论竞态（当前约定 GUI 暂停后 reset）。
- `dry_wet_mix`/`pitch_shift_semitones` 不支持（调用时一次性告警，见 `to_stream_params`）。
- 30 分钟内存/稳定性 soak 未跑。
- CUDA/OpenVINO 构建树的 ctest 回归：本轮 M3 改动后还没重跑（`build_ov`/`build_cuda` 是 M2.5 时配置的，重配+build+ctest 即可）。

## 六、M2.5 关键教训（复用现有代码前先读这里）

1. CUDA 直接导出符号 `OrtSessionOptionsAppendExecutionProvider_CUDA` 是**旧版签名 `(options, int device_id)`**；指针版只在 API 表。实现已按"旧导出优先、API 表回退"写好，勿改回指针调用（会触发 `narrowing_error`）。
2. OpenVINO 默认设备 CPU（Intel GPU 插件编不过 campplus 的 fp64 图）；GPU/NPU 用 `SVZ_OPENVINO_DEVICE` 环境变量。
3. 运行时包在 `third_party/ort_runtimes/`（1.5GB，gitignored）：CUDA 用 pip wheel 解包（自带 cublas/cudnn），OpenVINO 要 EP wheel + openvino 运行时 wheel 两个。原始压缩包已删。
4. AUTO 后端选择必须 probe 真实追加，不能只看符号（第 3 节的教训 4）。

## 七、建议的接续顺序

1. 用正确参考切片重查 win 偏移（几行 numpy），确认是 soxr 启动延迟还是窗口逻辑。
2. 按结论修 `realtime_pipeline.cpp`（大概率是 in_resampler 预热/补偿；改完重跑仿真 + 对比，目标 ≥0.99）。
3. 过了之后：三构建树 ctest → 30min soak（可给 sim 加循环喂入）→ 更新 `SEED_VC_ONNX_DLL_PLAN.md` 的 M3 验收记录 → 提交。
