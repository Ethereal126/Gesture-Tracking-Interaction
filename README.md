# 手势追踪交互系统

这是一个基于摄像头的实时手势交互项目。系统识别手部关键点，跟踪食指轨迹，并把手势动作与目标检测联动起来，完成“指向、停留、选择、触发特效”的交互闭环。

## 功能点

- 实时检测手部关键点
- 显示食指轨迹
- 目标检测与手势联动
- 食指持续指向目标并停留 0.8 秒后显示目标框
- 手指移开后目标框立即消失
- 拇指与食指拉开到指定距离时触发黑洞特效
- 黑洞仅在拇指、食指伸出，且中指、无名指、小指收回时出现
- 交互事件记录到 CSV 文件

## 运行方式

```bash
pip install -r requirements.txt
python main.py
```

退出程序：按 `q` 或 `ESC`

## 目录结构

- `main.py`：程序入口
- `src/config.py`：参数配置
- `src/hand_tracker.py`：手部关键点检测
- `src/object_detector.py`：目标检测
- `src/interaction_engine.py`：交互逻辑
- `src/visualizer.py`：画面绘制与特效
- `src/event_logger.py`：事件记录
