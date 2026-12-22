# heseg 项目日志

> 目标：只看这一份文件即可理解系统并复现。功能/结构有变化时更新；日常问答不写。

## 1. 项目目标

用 10x Space Ranger 4.1.0 自带的 **StarDist ONNX 模型**做独立的 H&E 细胞核分割：

- 不依赖 Martian 调度，不依赖 Space Ranger 的 Python 代码；
- 支持 **GPU（CUDA）**，也要能跑 CPU；
- 批量处理一个或多个**文件夹**的图片，各自输出到同级 `<输入名>_segment`；
- 每张图输出：`run_metrics.json`（始终写、完成标记）、默认 5 个随机 500×500 效果图 `panels.jpg` + `panels_regions.json`（由保留多边形直接绘制，无需全片掩膜；`--regions 0` 关闭）、可选掩膜（`--rasterize`，默认不写）、可选 GeoJSON（`--geojson`，默认不写）、计数 CSV（UTF-8 BOM）；
- 已分割过的图自动跳过；
- 定时监控 heseg 运行进度（`heseg_monitor.py` → `HE_SEGMETNT_SUMMARY.xlsx`）。

非目标：bin→cell 矩阵、聚类/UMAP、cloupe。

## 2. 系统结构与数据流

```
图片文件夹
 └─ segment_folder.py            发现图片 / 判断跳过 / 建输出目录 / 写 CSV
     └─ heseg.pipeline.run_segment
         ├─ imaging.open_image          TIFF 瓦片流式读(zarr) / JPEG 整图
         ├─ imaging.plan_tiles          核心归属瓦片（不重叠计数）
         ├─ infer.Engine.run_batch      ORT 批量推理 → prob / dist
         ├─ infer.candidates_from_tile  阈值/峰值 → 候选点
         ├─ post.nms                    中心去重 + min(area) 几何 NMS
         ├─ post.rasterize_into         多边形 → uint32 掩膜（仅 --rasterize）
         └─ export.GeoJsonWriter        流式写多边形（仅 --geojson）
     ├─ make_panels                    30 个随机区域 → panels.jpg（仅掩膜存在时）
     └─ counts.csv / regions.csv
```

进度监控（独立）：`根目录/日期/<项目>/` 顶层 tif → 判断是否完成 → 写 `<根目录>/HE_SEGMETNT_SUMMARY.xlsx`。

模块职责：

| 文件 | 职责 |
|---|---|
| `heseg/imaging.py` | `open_image`（ArraySource / TiffSource / RoiSource）、`plan_tiles`、`read_tile` |
| `heseg/model.py` | 读 config/thresholds、provider 选择、建 ORT Session |
| `heseg/infer.py` | `Engine`（批量、OOM 折半）、候选提取（dense/peaks） |
| `heseg/post.py` | `polygon_coords`、`nms`、`rasterize_into` |
| `heseg/export.py` | 掩膜 TIFF、流式 GeoJSON（可选） |
| `heseg/panels.py` | 默认 5 张效果图：候选窗口、选区域、直接由多边形渲染 `panels.jpg` + `panels_regions.json` |
| `heseg/pipeline.py` | `run_segment`（主流程/计时/效果图/进程池 NMS）、`run_bench` |
| `heseg/cli.py` | `heseg segment/bench/info` |
| `segment_folder.py` | 批处理、跳过、CSV、调用 panels（支持多个输入文件夹） |
| `make_panels.py` | 随机区域采样与拼图 |
| `heseg_monitor.py` | 进度监控：扫描日期/项目目录，输出 `HE_SEGMETNT_SUMMARY.xlsx`（`--once` / `--interval 600`） |

## 3. 关键实现

- **核心归属瓦片**：瓦片间重叠 `overlap`，上下文按中点切分；每个像素只属于一个瓦片“核心”，核中心只被一个瓦片输出，避免跨瓦片去重。
- **批量推理**：一次 `session.run` 喂 B 张 1024² 瓦片；OOM 时自动折半重试。`--batch 0` = CPU 1 / GPU 8。
- **候选**：`peaks`（局部极大值，默认，快 ~3×、少 ~1.5% 核）或 `dense`（每像素，Space Ranger 同款）。
- **NMS**：`intersection / min(area) > 0.4`；先按中心距离 `--dup-dist` 去重，再只与已保留多边形求交（空间哈希）。默认小进程池并行（`--nms-procs 0` = auto：按 CPU affinity/cgroup 配额/loadavg 选 2–4 个 worker，`nice +10`，`forkserver`/`spawn`；有界在途队列；auto 每 30 s 按 loadavg 自适应降在途并发到 1–3（忙时保留 1 个后台 worker 与推理重叠，不退回串行）；`1` = 串行，`>1` = 固定进程数）；结果与串行一致。旧 `--workers` 线程池保留但受 GIL 限制。
- **内部计时**：`run_metrics.json` 的 `timing_s` 记录 `tile_read`、`inference`、`candidates`、`nms_wait`、`nms_compute` 以及 NMS 内部 `nms_polygon_coords` / `nms_setup` / `nms_stage1` / `nms_stage2` / `nms_poly_build` / `nms_intersection` / `nms_grid` / `nms_stage2_other` / `nms_other`；config 记录 `nms_procs`、`nms_pool_size`、`nms_mode`、`cpus_available`、`loadavg_start`。
- **流式输出**：计数在 NMS 后得到；栅格化与 GeoJSON 均默认关闭，`--rasterize` 时用 memmap 画掩膜并写 `nucleus_instance_mask.tif`，`--geojson` 时逐条流式写多边形（关闭时删除输出目录里残留的旧文件（含 panels）；掩膜缺失时不生成/清理 panels。`run_metrics.json` 在全部成功后用临时文件 + `os.replace` 原子写入，是唯一完成标记；启动时先删旧 metrics 和旧 `.tmp`，计时拆为 `rasterize` / `geojson_write`，config 记录 `rasterize`/`write_geojson`。
- **跳过**：`<输出>/<stem>/run_metrics.json` 存在即跳过（`--force` 强制）；与监控完成判定共用，不要求掩膜。跳过的图仍实时打印 `[i/N] skip ... (already segmented)`；结尾汇总不列 `[skipped]` 行。
- **实时日志**：`segment_folder.py` 启动时把 stdout 设为行缓冲（`reconfigure(line_buffering=True)`）；重定向到 nohup/日志时，每个实际处理的样本开始时实时输出 `[i/N] segment <file>`，完成时输出 `[i/N] done <file>: <nuclei> nuclei in <s>`。tile 级进度仍只写 `progress.txt`。
- **效果图**：默认 5 张（`--regions 5`，`--region-size 500`）；`seed = crc32(文件名)`；运行中只保留与 400 个随机候选窗口（含 256 px 余量）相交的多边形，结束后按中心计数优先选非重叠、核数≥30 的窗口，不够逐级放宽到允许重叠/≥1 核；`panels.render_panels` 直接读原图 5 个裁剪并栅格化局部多边形画绿色边界（无需全片掩膜，`timing_s.panels` 记录耗时）。旧 `make_panels.py`（基于掩膜的 CLI）保留但 `segment_folder.py` 不再调用。
- **环境自包含**：kit 内置 CPython + venv，CUDA 11.8 用户态库放在 `env/`，`run.sh` 设 `LD_LIBRARY_PATH`。
- **进度监控**：`heseg_monitor.py` 只统计 `--since`（默认 `2026-12-14`）及之后的日期目录、忽略非日期目录与无图项目；`X.ome.tif` 在 `X.tif` 存在时忽略；完成判定同“跳过”；输出 xlsx（列 `date, project, progress, status, updated_at`，`progress` = `已运行/Total`，TOTAL 行在最前，status 按状态着色：complete 绿 / in_progress 黄 / not_started 红）；目标被 Excel 占用时改写 `HE_SEGMETNT_SUMMARY.latest.xlsx` 回退并每轮重试。

## 4. 目录与命令

开发（Windows）：`D:\project\dev\20261205 spaceranger\{heseg,log.md}`

服务器 kit：

```
/mnt/NexData_file/home/szt/biosoft/heseg_kit                            # 生产（gkhzr0024）
/mnt/NexData_file/home/szt/others/20261207_test_he_segment/heseg_kit    # 开发/测试（gkhzr0002）
```

```bash
./setup_env.sh                 # 首次安装；--force 重建
./segment_folder.sh <文件夹> [<文件夹2> ...] --provider cuda
./segment_folder.sh HE --provider cuda --limit 1 --force --quiet

# 进度监控（需用 kit 的 env/bin/python，含 openpyxl）
ROOT=/mnt/NexData_file/nas/outputdata/spaceranger_cellsegment_out
./env/bin/python heseg_monitor.py $ROOT --once
nohup ./env/bin/python heseg_monitor.py $ROOT --interval 600 > $ROOT/heseg_monitor.log 2>&1 &
```

输出：

```
<输入>_segment/
  <stem>/{run_metrics.json, [--rasterize: nucleus_instance_mask.tif, panels.jpg, panels_regions.json],
          [--geojson: nucleus_segmentations.geojson]}
  counts.csv    image,status,nuclei_total,width,height,runtime_s,regions,region_counts
  regions.csv   image,region_id,x,y,size,nuclei
```

## 5. 运行环境

| 项 | 值 |
|---|---|
| 机器 | CentOS 7 / glibc 2.17 / RTX 4060 Ti 16 GB / 192 逻辑核 / 3 TB RAM |
| Python | 内置 CPython **3.11.10**（python-build-standalone，`python/`） |
| venv | `env/`，**不使用** system-site-packages |
| 推理 | `onnxruntime-gpu 1.16.3`（CUDA 11.8 构建）+ pip 的 cudnn 8.9.6/cublas/cufft/curand/cudart |
| 依赖 | numpy 1.26.4, scipy 1.13.1, scikit-image 0.24.0, shapely 2.0.6, tifffile 2024.12.12, zarr 2.18.4, numcodecs 0.12.1, imagecodecs 2024.9.22, pillow 10.4.0, openpyxl 3.1.5 |
| 模型 | `model/stardist_models/latest/`（10x 4.1.0，5.7 MB，YXC/3ch/33out/32rays/grid 2，prob .5 / nms .4） |

> CentOS 7 限制：pip 最高只能装 ORT 1.16.3；系统 CUDA 12.5 不动，kit 自带 CUDA 11.8 用户态库。

## 6. 参数默认值

| 参数 | 默认 | 备注 |
|---|---|---|
| `--tile` / `--overlap` | 1024 / 128 | tile 需为 16 倍数；overlap 要大于核半径 |
| `--batch` | 0 | CPU 1 / GPU 8；CPU 实测 batch=1 最优 |
| `--nms-procs` | 0 | NMS 进程数：0 = auto（2–4，感知争抢），1 = 串行，>1 = 固定 |
| `--workers` | 0 | 旧 NMS 线程（0 = 关；GIL 导致多线程更慢，建议改用 `--nms-procs`） |
| `--intra-threads` | 0 | ORT 线程；CPU 建议 32–64 |
| `--candidates` / `--dup-dist` | peaks / 2.0 | dense 更保真更慢；dup 0 = 精确 NMS |
| `--regions` / `--region-size` | 5 / 500 | 效果图（默认开启，0 = 关闭） |
| `--geojson` | 关 | 是否额外写 `nucleus_segmentations.geojson` |
| `--rasterize` | 关 | 是否栅格化并写 `nucleus_instance_mask.tif`（及 panels） |
| `--provider` | auto | CUDA → ROCm → DML → OpenVINO → CPU（auto 不含 TRT） |

## 7. 实测

模型/几何验证（Windows，3072² 裁剪）：

| 实现 | 核数 | 耗时 |
|---|---|---|
| Space Ranger 仓库代码 | 18,083 | 33.5 s |
| heseg `--dup-dist 0` | 18,081 | 55.8 s |
| heseg `--dup-dist 2` | 17,897 | 22.2 s |

服务器（GPU / CPU）：

| 指标 | GPU | CPU |
|---|---|---|
| 单瓦片推理 | 45–58 ms | 178.7 ms（64 线程）/ 184 ms（全核）/ 278 ms（8 线程） |
| 4096² 端到端（25 瓦片，peaks） | 5.06 s | 8.26 s |
| 8192² 端到端 | 19.9 s（16,680 核） | — |

全片：

| 切片 | 核数 | GPU 耗时 |
|---|---|---|
| LU4505 HS-T4872（50044×32872） | 313,224 | 409 s |
| LU9681 HP-F6340-2（60043×31826） | 299,422 | 428 s |

CPU 线程扫描（1024² 瓦片）：4/8/16/32/64/192 → 297/278/211/182/179/184 ms；**32–64 线程到顶**。

## 8. 坑与决策

- 仓库里 `latest/model.onnx → ../v6/...` 是死链；官方 tar 里是平铺的真实 `latest/`，覆盖即可。
- ORT 在缺 TensorRT 库时仍会列出 TRT provider；auto 里**排除 TRT**，只在显式指定时使用。
- 模型对像素尺度敏感（MPP 约 0.24 µm/px）；缩略图几乎检不出核。
- `bench` 在 ROI 瓦片数少于 batch 时会重复同一张瓦片，吞吐虚高；测 batch 缩放要用足够大的 ROI。
- `numexpr` 无 manylinux2014 轮子且 heseg 不需要（移除）；`numcodecs 0.16` 与 zarr 2.18 不兼容（固定 0.12.1）。
- 并行推送文件会共用临时文件导致内容串写；已改为唯一临时名 + md5 校验。
- venv 的 `pyvenv.cfg` 记录绝对路径，**移动 kit 后需 `setup_env.sh --force`**。
- 监控 xlsx 被 Windows Excel/WPS 打开时（SMB 加锁）`os.replace` 会失败：回退写 `HE_SEGMETNT_SUMMARY.latest.xlsx` 并打 WARNING，关闭后的下一轮自动替换主文件并删除回退文件。
- 个别 KFBIO 大图（高 >65535 如 128046×65801）：某行 JPEG 瓦片 SOF 高 255 而非 256（`255*256+255=65535`），tifffile 严格 reshape 报 `corrupted tile ... cannot be reshaped from (255, 256, 3) to (1, 256, 256, 3)`；`TiffSource.read` 捕获后回退 `_read_manual`（逐瓦片解码、短瓦片零填充），该图可正常读取。单图异常不再中断批处理：`status=failed` + `error.txt`，继续后续图片。
- **完成标记与可靠性**：栅格化/GeoJSON 默认关闭后，`run_metrics.json` 成为唯一完成标记（`segment_folder.py` 跳过与 `heseg_monitor.py` 完成判定共用）。可靠性依赖：① 启动即删旧 `run_metrics.json`/`.tmp`，强制重跑中途失败不会残留旧标记；② 结束时写 `.tmp` 再 `os.replace` 原子落盘，避免半截 JSON；③ 单图失败清理 metrics/掩膜/GeoJSON/panels 并写 `error.txt`；④ 计数由 NMS 后保留多边形数直接写入 metrics，不依赖掩膜。取舍：监控只检查 metrics 存在，不再要求掩膜，也不校验 JSON 内容；历史带掩膜的旧结果仍兼容。

## 9. 变更记录

- **2026-12-05**：读 Space Ranger 源码，确认「核分割+膨胀」链路；验证 ONNX 模型可被仓库代码加载（18,083 核）。
- **2026-12-07**：自研 heseg（瓦片/批量/NMS/流式输出）；Linux GPU 适配（ORT 1.16.3 + CUDA 11.8 隔离）；WSI 流式读取 + ROI；全片 313k/299k；批处理 + 30 区域 + CSV；kit 自包含（内置 Python）。
- **2026-12-08**：新增 `--intra-threads`（批处理与 bench）；修复 kit 默认模型路径；CPU 线程/CPU-GPU 对比实测；生产部署 `/biosoft/heseg_kit` 更新（3 文件 + 备份）。
- **2026-12-09**：Space Ranger vs CPU/GPU 对比分析 → `HE_analysis/`（5 张图、统计 CSV、`scripts/make_charts.py`、README）。
- **2026-12-14**：`counts.csv` / `regions.csv` 改为 **UTF-8 BOM**（`encoding="utf-8-sig"`），Excel 直接打开中文不乱码；`segment_folder.py` 支持一次传入**多个输入文件夹**（各自输出到同级 `*_segment`）。已部署到 gkhzr0024 的 `biosoft/heseg_kit`（旧文件备份 `segment_folder.py.bak_20261214`）。
- **2026-12-17**：新增 `heseg_monitor.py` 进度监控（需求见 `20261217 需求.md`，含当日更新）。只统计 `--since`（默认 `2026-12-14`）及之后的日期目录、忽略非日期目录与无图项目、`X.ome.tif` 在 `X.tif` 存在时忽略；完成 = `<项目>_segment/<stem>/run_metrics.json` + `nucleus_instance_mask.tif`。输出 `<根目录>/HE_SEGMETNT_SUMMARY.xlsx`，列 `date, project, progress, status, updated_at`；TOTAL 行在最前，`progress` 为 `已运行/Total`（如 `3/5`）；status 单元格按状态着色（`complete` 绿 `C6EFCE` / `in_progress` 黄 `FFEB9C` / `not_started` 红 `FFC7CE`，TOTAL 行同规则）；xlsx 原子写入，若目标被 Excel 占用则改写 `HE_SEGMETNT_SUMMARY.latest.xlsx` 并每轮重试，解除占用后替换主文件并清理回退文件。`--once` 或 `--interval 600` 常驻；依赖 `openpyxl==3.1.5`（已加入 `setup_env.sh`）。已部署到 gkhzr0024 `biosoft/heseg_kit`（openpyxl 装入 env、旧 CSV 已删、真实目录已生成 xlsx）。
- **2026-12-17（晚）**：`TiffSource` 增加畸形 JPEG 瓦片回退（逐瓦片 `imagecodecs.jpeg_decode`，短瓦片零填充到 256×256，用于 KFBIO `PA...09#.tif` 的 SOF 高 255 瓦片）；`segment_folder.py` 单图异常隔离（`status=failed`、写 `error.txt`、删残留产物、继续后续图片）。已部署 kit。
- **2026-12-17（晚2）**：`pipeline.py` 进度输出分流：TTY 时 `\r` 单行刷新（1 s 节流，结束换行）；非 TTY（nohup/重定向）时不再逐批打印，实时进度写入 `<输出>/progress.txt`（覆盖，末行带 `done`），`--quiet` 也写该文件。已部署 kit。
- **2026-12-17（晚3）**：默认不再写 GeoJSON（`SegmentConfig.write_geojson=False`，`--geojson` 开启；`heseg segment` 与 `segment_folder.py` 均加该开关）。关闭时删除输出目录残留的旧 `nucleus_segmentations.geojson`；`run_metrics.json` 的 timing 拆为 `rasterize` / `geojson_write`，config 增加 `write_geojson`。已部署 kit。
- **2026-12-17（晚4）**：默认同时跳过栅格化（`SegmentConfig.rasterize=False`，`--rasterize` 开启），不再创建 memmap/不写 `nucleus_instance_mask.tif`，无掩膜时不生成 panels；`run_metrics.json` 改为启动先删旧文件、结束时临时文件原子替换，作为唯一完成标记；`segment_folder.py` 跳过判定与 `heseg_monitor.py` 的 `heseg_done()` 均改为只看 `run_metrics.json`。本地验证：默认输出仅 `progress.txt` + `run_metrics.json`（旧掩膜/GeoJSON 被清理）、`--rasterize` 正常出掩膜+panels、`--geojson` 可单独开启、批处理二次运行 skipped、`_verify/test_monitor2.py` 全通过。已部署 kit 并重启监控常驻进程加载新逻辑（在跑的旧 `segment_folder.py` 进程需自然结束/重启后生效）。
- **2026-12-21**：`segment_folder.py` 的 nohup 日志改进：stdout 行缓冲，nohup/重定向时实时输出每个实际处理样本的 `segment` / `done` 记录；跳过（已有 `run_metrics.json`）的样本仍实时打印 `[i/N] skip ... (already segmented)`（后续恢复，结尾汇总不含 skipped 行）。已部署 gkhzr0024 `biosoft/heseg_kit`（旧文件备份 `segment_folder.py.bak_20261221_realtime` / `.bak_20261221_skiprestore`）。
- **2026-12-22（2）**：恢复效果图且不再依赖掩膜：默认 5 张（`--regions 5` / `--region-size 500`，`0` = 关闭），由保留多边形直接绘制（新增 `heseg/panels.py`：400 个随机候选窗口 + 256 px 余量收集相交多边形，`seed=crc32(文件名)`，优先非重叠且核数≥30，再逐级放宽；只读原图 5 个裁剪并在局部掩膜画绿色边界）。`pipeline.py` 新增 `timing_s.panels`、config `panel_regions`/`panel_size`/`panel_seed`、`panels_error`，启动时清理旧 panels，`--regions 0` 不生成；`segment_folder.py` 不再调用 `make_panels`，改为读取 `panels_regions.json` 生成 counts/regions CSV；`heseg/cli.py` 与 `segment_folder.py` 的 `--regions` 默认 30→5。验证：服务器 ROI 2048²（loadavg≈600）默认输出 5 张 `panels.jpg`+`panels_regions.json`，nuclei=4328 不变，`timing_s.panels=7.25 s`（含首次导入与 NAS 读图，正常负载更低）；`--regions 0` 旧 panels 被删且耗时 0；segment_folder 跳过路径正确读 regions json 写 CSV。已部署 gkhzr0024 `biosoft/heseg_kit`（旧文件备份 `.bak_20261222_panels`，新增 `heseg/panels.py`）。
- **2026-12-22**：性能剖析与 NMS 并行：`post.nms()` 加可选 `stats` 分阶段计时（polygon_coords/setup/stage1/stage2/poly_build/intersection/grid），`pipeline.run_segment` 增加 `tile_read`/`candidates`/`nms_compute` 等计时与 config 环境信息；新增 `--nms-procs`（默认 0 = auto：按 affinity/cgroup/loadavg 选 2–4 个低优先级 nice+10 进程，forkserver/spawn，有界队列，auto 每 30 s 按 loadavg 降在途并发到 1–3，忙时仍保留 1 个后台 worker 与推理重叠、不退回串行；1=串行；>1=固定），与 GPU/CPU 推理流水线重叠；算法与结果不变。`heseg/README.md`、`README_kit.md` 同步。验证：本地 Windows spawn 与服务器 forkserver 合成用例均与串行结果完全一致；服务器 ROI（60000,40000,2048,2048，CPU intra 8，9 tiles，loadavg≈600）serial / auto(pool 2, cap 1) / `--nms-procs 3` 核数均为 4328，auto 时 `nms_wait` 2.47→0.92 s、`loop_total` 10.12→8.92 s。已部署 gkhzr0024 `biosoft/heseg_kit`（旧文件备份 `.bak_20261222_nmspool`）。

## 10. 下一步（可选）

- TensorRT FP16；并行瓦片解码/栅格化；推理与后处理流水线重叠。
- Windows + 新版 onnxruntime-gpu（CUDA 12/cuDNN 9）复测 batch 与速度。
- bin→cell 归属（8 µm bin + 膨胀距离）→ cell×gene。
