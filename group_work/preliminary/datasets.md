# 前期试跑数据清单

服务器旧试跑目录使用 `data/archives/` 保存原始ZIP、`data/raw/` 保存解压原始数据。根目录保留指向 `data/raw/` 的兼容链接。作者已有的 `data/TU/` 继续使用原目录。

| 数据集 | 原始ZIP大小（MiB） | 解压目录占用（MiB，按字节统计） |
| --- | ---: | ---: |
| PROTEINS | 0.44 | 5.28 |
| DD | 4.74 | 37.46 |
| NCI1 | 0.77 | 3.90 |
| REDDIT-BINARY | 10.23 | 59.54 |
| COLLAB | 70.98 | 693.17 |
| IMDB-MULTI | 0.56 | 4.57 |

组员可以从 [TU Dortmund 数据集下载页](https://chrsmrrs.github.io/datasets/docs/datasets/) 按表中的名称下载对应ZIP。已核对该下载页和六个ZIP内附文档，暂未确认这些归档的公开再分发授权，因此数据文件保存在服务器。COLLAB的原始边表单文件约691.42 MiB，超过 [GitHub普通Git单文件100 MiB上限](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)。
