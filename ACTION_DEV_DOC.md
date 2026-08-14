# 项目实现方式说明（全项目）

## 1. 项目目标

本项目用于实现一个基于视觉识别的音游自动操作智能体，完整链路包括：

1. 训练 YOLO 模型识别音符类型（短按/长按）。
2. 导出 ONNX 模型并在 CPU 上低延迟推理。
3. 通过 DXGI Desktop Duplication 实时抓屏，按触发线与分道规则做决策。
4. 通过 Windows `SendInput` 发送键盘动作（`d/f/j/k`）。

---

## 2. 目录与模块职责

### 根目录

- `action.py`
  - 实时动作主程序（DXGI 抓屏 + 推理 + 判定 + 按键执行）。
- `dxgi_capture.py`
  - DXGI Desktop Duplication 抓屏适配与抓屏推理调试脚本。
- `onnx.py`
  - ONNX 推理核心与单图验证脚本，提供 `FastONNXDetector`。
- `ACTION_DEV_DOC.md`
  - 本文档。

### `yolo/`

- `train.py`
  - Ultralytics 训练/导出脚本。
- `best.pt`
  - 训练得到的 PyTorch 权重。
- `best.onnx`
  - 导出的 ONNX 推理模型。
- `dataset.yaml`
  - 数据集配置（类别、路径）。
- `aggregate_short_long_labels.py`
  - 训练标签聚合工具（把多类归并为短按/长按两类）。
- `train_dataset/`
  - 训练图像与标签。

---

## 3. 端到端实现流程

### 阶段 A：数据与标签

1. 准备 `yolo/train_dataset/images` 与 `yolo/train_dataset/labels`。
2. 标签遵循 YOLO 格式：`class cx cy w h`（归一化坐标）。
3. 类别目标为二分类：
   - `0`：短按（click/tap）
   - `1`：长按（hold）

### 阶段 B：训练与导出

1. 使用 `yolo/train.py` 进行训练，输出 `best.pt`。
2. 使用同脚本 `export()` 导出 `best.onnx`（固定输入尺寸）。

### 阶段 C：离线推理验证

1. 用 `onnx.py` 在单张图上验证 ONNX 输出。
2. 确认检测中心点、类别和置信度符合预期。

### 阶段 D：在线抓屏验证

1. 用 `dxgi_capture.py` 做 DXGI 抓屏推理。
2. 先检查检测中心点是否稳定、坐标范围是否合理。

### 阶段 E：实时动作执行

1. 用 `action.py` 启动智能体。
2. 在触发线 + 分道命中时，将类别映射为动作类型。
3. 执行 `key_tap` 或 `key_hold`，并按冷却、轨迹和长按状态机控制重复触发。

---

## 4. 推理核心实现（`onnx.py`）

`FastONNXDetector` 是整个项目的推理基础模块，关键点如下：

1. Session 初始化
- 使用 `onnxruntime` CPU provider。
- 配置 `ORT_ENABLE_ALL` 优化，`inter_op_num_threads=1`，`intra_op_num_threads` 可配。

2. 预处理
- 输入 BGR 图像缩放到模型输入尺寸。
- 转 RGB、转 CHW、归一化到 `[0,1]`。
- 返回 `scale_x/scale_y` 用于还原到原图坐标。

3. 解码
- 同时兼容两种导出输出：
  - End-to-end `Nx6`：`[x1,y1,x2,y2,conf,cls]`
  - Raw 输出：`[x,y,w,h,obj,cls...]`
- 按阈值过滤并做 NMS（或 top-k）。
- 输出统一结构：`class_id/confidence/center_x/center_y/y1/y2`。

---

## 5. DXGI 抓屏适配（`dxgi_capture.py`）

`dxgi_capture.py` 用于纯检测调试，也向 `action.py` 提供可复用的抓屏适配层。

核心行为：

1. 通过 `dxcam` 创建 `backend="dxgi"` 的 Desktop Duplication 抓屏对象。
2. 以 `output_color="BGR"` 直接输出 OpenCV/ONNX 可用的 `numpy.ndarray`。
3. 用 `build_region()` 按配置构造合法抓屏区域，区域格式保持为 `{"left","top","width","height"}`。
4. 每帧抓图并推理，输出局部中心点和输出坐标中心点。
5. 可选 OpenCV 预览窗口显示检测点。

坐标说明：

- `DXGI_DEVICE_INDEX` 是 DXGI 设备索引，单显卡机器通常为 `0`。
- `MONITOR_INDEX` 对应 dxcam 的 `output_idx`，从 `0` 开始，`0` 通常是主屏。
- `CAP_LEFT/CAP_TOP/CAP_WIDTH/CAP_HEIGHT` 使用所选输出的坐标系。
- `LANES[].x_min/x_max` 在 `action.py` 中按 `检测局部 X + CAP_LEFT` 后的输出坐标匹配。
- 启动日志会打印 `dxgi_outputs=...`，可用它确认实际输出编号。

---

## 6. 动作智能体实现（`action.py`）

`action.py` 在 DXGI 抓屏适配层基础上增加“判定 + 动作执行 + 状态管理”。

### 6.1 判定规则

1. 先做触发线过滤：短按按中心点 `center_y` 判定；长条起按按框下边缘 `y2` 判定，持有后按框与触发区重叠判定。
2. 再按 `LANES` 的 X 区间映射到轨道。
3. 每帧每轨通过轨迹匹配、确认帧数和高置信单帧规则决定是否触发。
4. `CLASS_TO_ACTION_TYPE` 把类别映射到动作：
   - `0 -> key_tap`
   - `1 -> key_hold`

### 6.2 动作执行

- 通过 Win32 `SendInput` 发送键盘事件。
- 按键映射：`lane_1/2/3/4 -> d/f/j/k`。
- 长按采用状态机维护：
  - 首次命中时 `key_down`
  - 释放 deadline 会随观测到的最长音符框单调延长
  - 按预测长度、视觉尾部、丢失超时和总超时决定 `key_up`
  - 退出时统一释放所有仍在按下的键

### 6.3 延迟与调度

- `CAPTURE_FPS` 控制抓屏线程目标帧率。
- `TRACK_CONFIRM_FRAMES` 与 `ONE_SHOT_CONF_THRES` 控制触发稳定性。
- 轨迹速度和 ETA 使用抓帧时刻，推理完成时刻只用于延迟统计。
- `ACTION_LEAD_SEC` 是固定动作提前量，只能根据外部游戏判定结果校准，不做自反馈更新。
- 调度循环按绝对 deadline 检查按下与释放；即使暂时没有新推理包，也会继续执行已确认动作。
- `CHORD_MERGE_SEC` 用于合并近同时命中的和弦。

### 6.4 日志与可观测性

- `capture_backend=dxgi_desktop_duplication(dxcam)`：确认当前抓屏后端。
- `dxgi_outputs=...`：显示 dxcam 检测到的输出列表。
- `[trigger]`：动作触发日志。
- `[release]` / `[cleanup-release]`：长按释放日志。
- `[latency-summary]`：动作触发延时统计。
- `[heartbeat]`：周期心跳（即使没触发动作也可见程序在跑）。

---

## 7. 运行依赖与环境

建议在 `yolo` 虚拟环境中运行。

最低依赖：

- `ultralytics`
- `onnxruntime`
- `opencv-python`
- `numpy`
- `dxcam`
- `PyYAML`
- `Pillow`
- `pytest`（测试）

安装示例：

```bash
python -m pip install -r requirements.txt
```

说明：

- `dxcam` 是本项目当前使用的 DXGI Desktop Duplication 抓屏封装。
- 若需要确认输出编号，可先运行调试脚本查看 `dxgi_outputs` 日志。

---

## 8. 常用命令

### 8.1 训练与导出

在 `yolo/` 下：

```bash
python train.py
```

说明：

- 当前 `train.py` 默认 `if __name__ == "__main__": export()`，直接运行会执行导出。
- 需要训练时请把入口改为 `train()`，或在交互中手动调用。

### 8.2 单图 ONNX 验证

```bash
python onnx.py --image yolo/predict/images/frame_000064.jpg
```

### 8.3 DXGI 抓屏检测调试

```bash
python dxgi_capture.py
```

### 8.4 实时动作智能体

```bash
python -u action.py
```

---

## 9. 调参方法（推荐顺序）

1. 先只看检测
- 先跑 `dxgi_capture.py`，确认 DXGI 抓屏和检测稳定。

2. 再校准触发区域
- 在 `action.py` 中先设 `ENABLE_KEYBOARD_ACTION=False`。
- 根据心跳/可视化坐标调整：
  - `TRIGGER_Y_MIN/TRIGGER_Y_MAX`
  - `LANES[].x_min/x_max`
  - `CAP_LEFT/CAP_TOP/CAP_WIDTH/CAP_HEIGHT`

3. 最后开启动作
- 当检测中心点和轨道匹配稳定后，再开启 `ENABLE_KEYBOARD_ACTION=True`。

---

## 10. 常见问题与排障

### Q1：运行后没任何输出

检查：

1. 是否使用了正确环境（包含 `onnxruntime` 和 `dxcam`）。
2. 是否启动的是 `action.py` 或 `dxgi_capture.py`。
3. 是否被环境缓冲影响，建议 `python -u action.py`。

### Q2：DXGI 输出索引不对

处理：

1. 运行 `python dxgi_capture.py`。
2. 查看启动日志中的 `dxgi_outputs=Device[0] Output[...]`。
3. 按实际输出修改 `DXGI_DEVICE_INDEX` 和 `MONITOR_INDEX`。

### Q3：有检测但没有动作

检查：

1. `LANES` 是否覆盖到实际检测中心点坐标。
2. `CLASS_TO_ACTION_TYPE` 是否包含当前类别。
3. 是否仍然 `ENABLE_KEYBOARD_ACTION=False`。
4. 游戏窗口是否聚焦，游戏内键位是否与 `d/f/j/k` 一致。

### Q4：误触或连发

可调参数：

- 提高 `CONF_THRES`
- 缩小触发线宽度
- 增大 `TRACK_CONFIRM_FRAMES`
- 调整 `ONE_SHOT_CONF_THRES`
- 调整 `ACTION_LEAD_SEC` 与按键提前/延迟偏移

---

## 11. 后续可扩展方向

1. 加入轨道独立动态阈值（按轨道自适应置信度）。
2. 增加动作类型（双击、滑键、组合键）。
3. 引入更完整的轨迹预测和离线回放评估。
4. 将 DXGI 抓屏延迟、推理延迟和按键调度延迟拆开统计。

---

## 12. 一句话总结

项目当前实现是“YOLO 训练与导出 + ONNX CPU 推理 + DXGI Desktop Duplication 抓屏 + 规则/轨迹判定 + SendInput 键盘执行”的完整闭环，可直接用于音游自动操作原型开发与迭代。
