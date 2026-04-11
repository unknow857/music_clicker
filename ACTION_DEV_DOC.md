# 项目实现方式说明（全项目）

## 1. 项目目标
本项目用于实现一个基于视觉识别的音游自动操作智能体，完整链路包括：
1. 训练 YOLO 模型识别音符类型（短按/长按）。
2. 导出 ONNX 模型并在 CPU 上低延迟推理。
3. 实时抓屏，按触发线与分道规则做决策。
4. 通过 Windows `SendInput` 发送键盘动作（`d/f/j/k`）。

---

## 2. 目录与模块职责

### 根目录
- `action.py`
  - 实时动作主程序（抓屏 + 推理 + 判定 + 按键执行）。
- `onnx.py`
  - ONNX 推理核心与单图验证脚本，提供 `FastONNXDetector`。
- `mss.py`
  - 抓屏推理调试脚本（只看检测结果，不执行动作）。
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
1. 用 `mss.py` 做抓屏推理。
2. 先检查检测中心点是否稳定、坐标范围是否合理。

### 阶段 E：实时动作执行
1. 用 `action.py` 启动智能体。
2. 在触发线 + 分道命中时，将类别映射为动作类型。
3. 执行 `key_tap` 或 `key_hold`，并按冷却和长按状态机控制重复触发。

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
- 输出统一结构：`class_id/confidence/center_x/center_y`。

---

## 5. 抓屏推理调试（`mss.py`）

`mss.py` 用于纯检测调试，不发送键盘或鼠标动作。

核心行为：
1. 安全导入第三方 `mss`（规避与本地 `mss.py` 同名冲突）。
2. 按配置构造抓屏区域（支持整屏或子区域）。
3. 每帧抓图并推理，输出中心点列表。
4. 可选 OpenCV 预览窗口显示检测点。

适用场景：
- 调 `CONF_THRES` / `IOU_THRES`。
- 检查实际坐标分布。
- 确认模型是否稳定识别游戏画面。

---

## 6. 动作智能体实现（`action.py`）

`action.py` 在 `mss.py` 基础上增加“判定 + 动作执行 + 状态管理”。

### 6.1 判定规则
1. 先做触发线过滤：短按按中心点 `center_y` 判定；长条起按按框下边缘 `y2` 判定，持有后按框与触发区重叠判定。
2. 再按 `LANES` 的 X 区间映射到轨道。
3. 每帧每轨仅保留最高置信度目标。
4. `CLASS_TO_ACTION_TYPE` 把类别映射到动作：
   - `0 -> key_tap`
   - `1 -> key_hold`

### 6.2 动作执行
- 通过 Win32 `SendInput` 发送键盘事件。
- 按键映射：`lane_1/2/3/4 -> d/f/j/k`。
- 长按采用状态机维护：
  - 首次命中时 `key_down`
  - 持续命中长按目标时会续期保活窗口
  - 保活窗口超时后自动 `key_up`
  - 退出时统一释放所有正在长按的键

### 6.3 防抖与限频
- `TRIGGER_COOLDOWN_SEC`：同轨道触发冷却。
- 长按轨道在未释放前不重复下发动作；仅在继续识别到长按时续期。

### 6.4 日志与可观测性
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
- `mss`

安装示例：

```bash
python -m pip install ultralytics onnxruntime opencv-python numpy mss
```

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

### 8.3 抓屏检测调试

```bash
python mss.py
```

### 8.4 实时动作智能体

```bash
python -u action.py
```

---

## 9. 调参方法（推荐顺序）

1. 先只看检测
- 先跑 `mss.py`，确认检测稳定。

2. 再校准触发区域
- 在 `action.py` 中先设 `ENABLE_KEYBOARD_ACTION=False`。
- 根据心跳/可视化坐标调整：
  - `TRIGGER_Y_MIN/TRIGGER_Y_MAX`
  - `LANES[].x_min/x_max`

3. 最后开启动作
- 当 `lane_candidates` 和 `candidates_after_cls` 稳定非 0 后，再开启 `ENABLE_KEYBOARD_ACTION=True`。

---

## 10. 常见问题与排障

### Q1：运行后没任何输出
检查：
1. 是否使用了正确环境（包含 `onnxruntime` 和 `mss`）。
2. 是否启动的是 `action.py` 而不是其他脚本。
3. 是否被环境缓冲影响，建议 `python -u action.py`。

### Q2：有检测但没有动作
检查：
1. `TRIGGER_X` 与 `LANES` 是否覆盖到实际检测中心点坐标。
2. `CLASS_TO_ACTION_TYPE` 是否包含当前类别。
3. 是否仍然 `ENABLE_KEYBOARD_ACTION=False`。

### Q3：导入 `mss` 异常
原因：项目里有同名 `mss.py`，普通 `import mss` 可能冲突。
处理：
- 当前 `action.py` / `mss.py` 已实现安全导入逻辑。
- 若仍报错，确认第三方包已安装。

### Q4：误触或连发
可调参数：
- 提高 `CONF_THRES`
- 缩小触发线宽度
- 增大 `TRIGGER_COOLDOWN_SEC`
- 适当增大 `LONG_PRESS_DURATION_SEC`（长按保活窗口）

---

## 11. 后续可扩展方向

1. 加入轨道独立动态阈值（按轨道自适应置信度）。
2. 增加动作类型（双击、滑键、组合键）。
3. 引入轨迹预测（提前触发而非到线触发）。
4. 增加回放评估脚本（离线统计命中率与延时分布）。

---

## 12. 一句话总结
项目当前实现是“YOLO 训练与导出 + ONNX CPU 推理 + MSS 抓屏 + 规则判定 + SendInput 键盘执行”的完整闭环，可直接用于音游自动操作原型开发与迭代。

