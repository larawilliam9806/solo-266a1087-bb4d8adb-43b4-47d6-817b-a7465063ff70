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
| 转换缓冲最多 256 行（从源片检查到输出校验） | 源片内存映射（不计入缓冲）；源校验、复制、输出自检都只物化 ≤256 行的单数组窗口；任务返回实测 `peak_buffered_rows`，失败任务同样记录已用峰值 |
| 压缩与未压缩 NPZ 都支持 | 校验/转换经 `zipfile` 全量提取成员，`ZIP_STORED` 与 `ZIP_DEFLATED` 均逐字节过 CRC-32 |
| 截断/CRC（含仅末尾损坏）必报错 | 成员全量读取触发 CRC 校验；npy 建 mmap 时按头部形状核对长度，末尾截断同样失败；任务报错并删除整个输出目录 |
| 一次只跑一项转换 | 进程内单任务槽，第二个请求返回 `409` |
| 转换期间仍可模拟保存新检查点 | 保存写入独立的新 `step_N/` 目录（临时文件 + 原子改名），不触碰源目录 |
| 仅最近两个完整步可选 | `CheckpointManager.selectable_steps()` 只返回最新两步；状态接口用只读取元数据的 `probe_manifest`，轮询不触发全量校验 |
| 已开始的转换须读完原步 | 转换期间源步被 pin，任何回收都跳过它 |
| 淘汰的源文件用完即回收 | 步掉出“最新两步”窗口即回收；被 pin 的在任务 `finally` 中补回收 |
| 缺行/重叠/步号/形状/数据类型不符整套报错 | `app/checkpoint.py` 流式校验全覆盖，失败任务回滚输出目录 |
| 成功后才可按新 rank 下载权重和动量 | 失败/进行中任务下载返回 `409`；成功后每个 rank 可分别下载 `.npy` |
| Docker Compose 启动 | `docker compose up --build`，首启自动播种本地样例 |

## 目录结构

```
app/
  npy_stream.py    # .npy 流式读(mmap)/写与头部解析，保证不全量载入内存
  checkpoint.py    # 磁盘布局、manifest、流式完整性校验(窗口≤256行)、原子分片写入
  converter.py     # 均分规划 + 256 行缓冲流式转换 + npz 打包 + 峰值跟踪
  manager.py       # 任务串行化、模拟保存、两步保留与 pin/回收
  web.py           # Flask 路由与 JSON API
  wsgi.py          # gunicorn / 本地入口
  templates/index.html
scripts/seed_samples.py   # 本地样例生成
tests/test_service.py     # 42 项 unittest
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
正确性、256 行缓冲上限（含源校验与输出自检两趟窗口扫描）、压缩/未压缩
NPZ、缺片/重叠/空洞/步号不符/形状/数据类型/末尾截断/CRC 不符等报错与
回滚、失败任务仍上报实测峰值、两步保留与 pin 回收、转换中并发保存、
单任务互斥，以及 Flask 全 HTTP 流程。
