# 训练检查点 Rank 缩编转换台

把一个 **4-rank** 训练检查点按全局行号重排为 **1～3 个 rank** 的新检查点。
Flask 提供操作网页，NumPy 负责权重/动量数组的流式搬运与校验。

## 功能对照

| 需求 | 实现 |
| --- | --- |
| 清单记录总行数 | 每步目录的 `manifest.json` 记录 `total_rows / n_shards / n_cols / dtype` |
| 每片存权重和动量，标明步号与起始行 | `shard_<rank>.npz` 内含 `weights`、`momentum`、`step`、`start_row` |
| 网页选择源步，缩到 1～3 个 rank | `POST /api/conversions`，前端下拉限定 1～3 |
| 按全局行号连续均分，余行给编号靠前的 rank | `app/converter.py::plan_partition`：`q, r = divmod(n, k)`，前 `r` 个 rank 各多 1 行 |
| 转换缓冲最多 256 行 | 源片内存映射，逐窗口（≤256 行）物化；任务返回实测 `peak_buffered_rows` |
| 一次只跑一项转换 | 进程内单任务槽，第二个请求返回 `409` |
| 转换期间仍可模拟保存新检查点 | 保存写入独立的新 `step_N/` 目录（临时文件 + 原子改名），不触碰源目录 |
| 仅最近两个完整步可选 | `CheckpointManager.selectable_steps()` 只返回最新两步 |
| 已开始的转换须读完原步 | 转换期间源步被 pin，任何回收都跳过它 |
| 淘汰的源文件用完即回收 | 步掉出“最新两步”窗口即回收；被 pin 的在任务 `finally` 中补回收 |
| 缺行/重叠/步号不符整套报错 | `app/checkpoint.py::load_and_validate` 全覆盖检查，失败任务回滚输出目录 |
| 成功后才可按新 rank 下载权重和动量 | 失败/进行中任务下载返回 `409`；成功后每个 rank 可分别下载 `.npy` |
| Docker Compose 启动 | `docker compose up --build`，首启自动播种本地样例 |

## 目录结构

```
app/
  npy_stream.py    # .npy 流式读(mmap)/写，保证不全量载入内存
  checkpoint.py    # 磁盘布局、manifest、完整性校验、原子分片写入
  converter.py     # 均分规划 + 256 行缓冲流式转换 + npz 打包
  manager.py       # 任务串行化、模拟保存、两步保留与 pin/回收
  web.py           # Flask 路由与 JSON API
  wsgi.py          # gunicorn / 本地入口
  templates/index.html
scripts/seed_samples.py   # 本地样例生成
tests/test_service.py     # 29 项 unittest
docker/entrypoint.sh
Dockerfile
docker-compose.yml
```

## 快速开始（Docker）

```bash
docker compose up --build
# 打开 http://localhost:8000
```

首次启动会在卷 `/data` 播种步 10、11 两个 4-rank 样例检查点；
已存在数据时不重复播种（`SEED_SAMPLES=0` 可关闭）。

## 本地运行（无 Docker）

```bash
python3 -m venv --without-pip .venv        # 若无 pip 先 bootstrap get-pip.py
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m scripts.seed_samples data     # 生成样例
.venv/bin/python -m app.wsgi                      # http://localhost:8000
```

## HTTP API

| 方法与路径 | 说明 |
| --- | --- |
| `GET /api/state` | 可选源步、任务列表、当前活动任务、缓冲上限 |
| `POST /api/checkpoints` | 模拟保存：`{step,total_rows,n_cols,n_shards}` |
| `POST /api/conversions` | 发起转换：`{step,target_ranks}`，忙时 `409` |
| `GET /api/conversions/<id>` | 任务状态、进度、峰值缓冲、分片规划 |
| `GET /api/conversions/<id>/download/<rank>/weights|momentum` | 成功后下载单 rank 的 `.npy` |

## 自测

```bash
python -I -m unittest discover -s tests -t .
```

覆盖：npy 流式读写与 NumPy 互操作、均分/余行规则、三种目标 rank 的逐行
正确性、256 行缓冲上限、缺片/重叠/空洞/步号不符/损坏文件五类报错与回滚、
两步保留与 pin 回收、转换中并发保存、单任务互斥，以及 Flask 全 HTTP 流程。
