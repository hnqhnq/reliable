# 实验结果离线包 `save_pak/1208`

**打包时间**：2026-12-08（北京时间）  
**云路径**：`/root/autodl-tmp/projects/reliable/save_pak/1208`  
**用途**：汇总当前服务器上**不宜进 Git** 的实验产物（`runs/`、汇报 md、关键 CSV/日志），便于本机归档。

### 本批打包总体积（下载量参考）

| 范围 | 大小（字节） | 约等于 |
|------|-------------:|--------|
| **`save_pak/1208` 整目录**（README + summaries + inventory + archives） | **262,335,055** | **≈ 250 MiB**（`du -sh` 显示 **251M**） |
| 其中 **`archives/`**（6 个 `.tar.gz`，本机优先拉取） | **262,066,486** | **≈ 250 MiB** |
| 其中 **`summaries/`**（明文小文件） | 261,547 | ≈ 255 KiB |
| 其中 **`inventory/`**（快照 + sha256） | 1,436 | ≈ 1.4 KiB |

各压缩包明细见下文 **§2**、**§4**。解压后还原的 `runs/` 等原数据约 **1.1 GiB**（压缩前云上体量）。

---

## 1. 当前服务器实验状态（打包时刻）

| 项 | 状态 |
|----|------|
| **训练 / Pilot 进程** | **无**（无 `main.py` / direction2 / BC-LLM 训练在跑） |
| **GPU** | 当前实例 **未检测到 GPU**（`nvidia-smi` 无设备） |
| **BC-LLM `cub_paper_qwen`** | 波次 **SUCCEEDED**，**34/34** 任务有 `results.csv` |
| **C²BM `runs/c2bm`** | 20 个子目录（真图多数据集、Asia predicted 多 seed 等），约 **87M** |
| **方向 2 Phase 0** | 已闭合；`smoke--lung` win rate **0.333**，`smoke--bronc` **0.467** |
| **残留 `*.lock`** | 48 个（无对应进程时视为**历史锁**，非正在运行） |

细节见：`inventory/experiment_snapshot_20251208.txt`

---

## 2. 目录结构

```
save_pak/1208/
├── README.md                 # 本说明
├── summaries/                # 小文件明文副本（可不解压直接看）
│   ├── wave_summary.md
│   ├── phase0_win_rates.txt / phase0_*.csv
│   └── report/*.md 副本
├── inventory/
│   ├── experiment_snapshot_20251208.txt
│   └── archives.sha256       # 压缩包校验
└── archives/                 # 建议本机主要下载此目录
    ├── runs_bc-llm_cub_paper_qwen.tar.gz   # 全波次 + DuckDB 缓存等
    ├── runs_c2bm.tar.gz                    # 含图 pkl、日志、checkpoint 等
    ├── runs_direction2_asia_pilot.tar.gz   # Phase0 全量 runs + CSV
    ├── report_md.tar.gz                    # report/ 下全部 md
    ├── cache_c2bm_asia_preprocessed.tar.gz # .cache/c2bm/asia（AE 预处理缓存）
    └── save_pak_summaries_inventory.tar.gz # summaries + inventory 备份
```

**`archives/` 内 6 个压缩包合计**：**262,066,486 字节（≈ 250 MiB）**

| 压缩包 | 字节 | 约等于 |
|--------|-----:|--------|
| `runs_bc-llm_cub_paper_qwen.tar.gz` | 122,393,465 | 117 MiB |
| `runs_c2bm.tar.gz` | 59,385,378 | 57 MiB |
| `cache_c2bm_asia_preprocessed.tar.gz` | 43,297,002 | 41 MiB |
| `runs_direction2_asia_pilot.tar.gz` | 36,487,123 | 35 MiB |
| `report_md.tar.gz` | 410,342 | 401 KiB |
| `save_pak_summaries_inventory.tar.gz` | 92,926 | 91 KiB |

**未打入包（刻意省略）**：

- `tmp_doc/` 上传包（数 GB）、`src/` 下数据、完整 `.cache` 全库
- `.env.llm`（密钥）——**请勿上传 Git 或公开下载**

---

## 3. 远程下载命令（在本机终端执行）

### 3.1 获取 SSH 信息

在 **AutoDL 控制台** → 你的实例 → **SSH 连接** 中查看：

- **用户名**：一般为 `root`
- **主机**：形如 `connect.xxx.seetacloud.com` 或 `region-XX.seetacloud.com`
- **端口**：**非 22** 的映射端口（务必用控制台给的值）

下面用占位符，请替换成你的实际值：

```bash
export RELIABLE_HOST="connect.xxx.seetacloud.com"   # 控制台 SSH 主机
export RELIABLE_PORT="12345"                        # 控制台 SSH 端口
export RELIABLE_USER="root"
export REMOTE="/root/autodl-tmp/projects/reliable/save_pak/1208"
export LOCAL="$HOME/reliable_save_pak_1208"         # 本机保存目录

mkdir -p "$LOCAL/archives" "$LOCAL/summaries"
```

### 3.2 推荐：rsync（断点续传）

```bash
rsync -avz --progress -e "ssh -p ${RELIABLE_PORT}" \
  "${RELIABLE_USER}@${RELIABLE_HOST}:${REMOTE}/archives/" \
  "${LOCAL}/archives/"

rsync -avz --progress -e "ssh -p ${RELIABLE_PORT}" \
  "${RELIABLE_USER}@${RELIABLE_HOST}:${REMOTE}/summaries/" \
  "${LOCAL}/summaries/"

rsync -avz --progress -e "ssh -p ${RELIABLE_PORT}" \
  "${RELIABLE_USER}@${RELIABLE_HOST}:${REMOTE}/README.md" \
  "${RELIABLE_USER}@${RELIABLE_HOST}:${REMOTE}/inventory/" \
  "${LOCAL}/"
```

### 3.3 备选：scp 整包 archives

```bash
scp -P "${RELIABLE_PORT}" -r \
  "${RELIABLE_USER}@${RELIABLE_HOST}:${REMOTE}/archives/" \
  "${LOCAL}/"
```

### 3.4 校验完整性（本机）

```bash
cd "${LOCAL}"
sha256sum -c inventory/archives.sha256
```

### 3.5 解压示例

```bash
cd "${LOCAL}/archives"
tar -xzf runs_bc-llm_cub_paper_qwen.tar.gz -C "${LOCAL}/extracted/bc-llm"
tar -xzf runs_c2bm.tar.gz -C "${LOCAL}/extracted/c2bm"
tar -xzf runs_direction2_asia_pilot.tar.gz -C "${LOCAL}/extracted/direction2"
tar -xzf report_md.tar.gz -C "${LOCAL}/extracted/"
```

解压后路径与云上对应：`extracted/bc-llm/runs/bc-llm/...`、`extracted/c2bm/runs/c2bm/...`。

---

## 4. 各压缩包内容提要

| 文件 | 约大小 | 原路径 | 含什么 |
|------|-------:|--------|--------|
| `runs_bc-llm_cub_paper_qwen.tar.gz` | 117 MiB | `runs/bc-llm/` | 34 任务 `results.csv`、`api_cache.duckdb`、训练日志、`wave_summary.md` |
| `runs_c2bm.tar.gz` | 57 MiB | `runs/c2bm/` | Asia predicted 各 seed 的 `completed_graph.pkl`、`ges_cpdag.pkl`、`train.log`、checkpoint 等 |
| `runs_direction2_asia_pilot.tar.gz` | 35 MiB | `runs/direction2/` | Phase0 网格、`phase0_runs.csv`、`val_metrics.json`、图 pkl |
| `cache_c2bm_asia_preprocessed.tar.gz` | 41 MiB | `.cache/c2bm/asia` | Asia 预处理/AE 缓存（复现 C²BM 可选） |
| `report_md.tar.gz` | 401 KiB | `report/` | 复现进展、方向 2 设计/结论等 md |
| `save_pak_summaries_inventory.tar.gz` | 91 KiB | `summaries/` + `inventory/` | 小文件与清单备份 |

---

## 5. 与 Git 的关系

- 仓库内 **`runs/` 通常不入 Git**；本目录 `save_pak/1208` 同样建议 **仅本机/网盘备份**，提交代码时不要添加大 tar（可在根目录 `.gitignore` 加 `save_pak/**/*.tar.gz`）。
- 论文级结论仍以 `report/` md 为准；本包保证**数值与日志可核对**。

---

## 6. 重新打包（云上）

若之后又跑了新实验，可在项目根目录执行：

```bash
cd /root/autodl-tmp/projects/reliable
# 参考 scripts：自行按日期复制本 README 结构，或联系助手更新 save_pak/<日期>
```

*文档版本：2026-12-08*