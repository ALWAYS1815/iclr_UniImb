# HNG 前期试跑记录

上游版本为 `fa36c7bde799d03dae66af5a3ec70dac85c0c642`。这份记录用于核心实验排期和方法研读交接。下列耗时是服务器RTX 3090上的单种子墙钟时间，运行间有并发差异。F1结果按正式实验统一配置另行登记。

## 已跑过的任务

| 数据集 | UniImb（分钟） | GIN（分钟） | GIN上采样（分钟） | GIN重加权（分钟） |
| --- | ---: | ---: | ---: | ---: |
| PROTEINS | 11.2 / 41.5 / 41.3 | 7.6 / 4.9 / 4.9 | 6.4 / 6.0 / 5.9 | 5.2 / 4.9 / 5.0 |
| D&D | 35.3 | 6.5 | 7.4 | 6.1 |
| NCI1 | 87.9 | 4.6（旧划分） | 10.4 | 8.7 |

PROTEINS的三个值对应seed 1–3。另有PROTEINS 20轮短测：GraphCL原版、上采样、重加权分别为14.2、21.4、14.4秒，G²GNN删边与节点掩码分别为24.0、21.5秒。Table 3没有完整耗时记录。

## 试跑发现与处理

- D&D旧入口的类别取样顺序可能使测试集用尽一类样本。试跑副本改用共享固定划分，并校验训练、验证和测试是否组成完整的互斥分区。
- REDDIT-BINARY、COLLAB和IMDB-MULTI旧缓存是单维全1特征。正式实验需先明确采用论文所写的节点度one-hot，再生成对应缓存。
- 官方入口每轮验证，以最低验证损失选最佳轮。试跑副本补充了逐轮记录、最佳轮和停止轮，方便对照日志。并发计时供排队参考。
- 实验副本与日志仍在服务器的 `runs/`。Table 2首轮可从 `runs/baseline_sources.UuPAClrs/parallel_v04.W1xHw7bz/` 查 `epochs.csv` 和 `result.json`。旧队列的暂停快照位于 `runs/pause_gpu3_20261216_000849/`。
- [试跑脚本](scripts/)归档了固定划分读取器和PROTEINS单卡调度器。固定划分读取器要求 `UNIIMB_SPLIT_FILE` 指向对应数据集和seed的划分JSON。调度器依赖Linux和现有队列任务清单，供参考历史实现。
- [数据清单](datasets.md)列出了目录、文件体量与下载来源。

B项后续从 `main/main_class_imbalance.py` 和 `model/UniImb.py` 对照论文方法，成果进入 `docs/methodology` 分支。
