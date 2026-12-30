# 频谱拍卖中的牌照粒度与阈值问题

Yanan Wang 和 Sanchuan Xia

下载整个仓库并解压，双击 **index.html** 即可离线查看研究问题、主要结果、图和表。直接在线查看可打开[表格 PDF](tables/tables.pdf)、[结果解读](analysis/RESULTS.md)和[实验索引](catalog/runs.csv)。

## 从结果开始

以 W12 为例，把四个相邻单元合为一张牌照后，赢得牌照的地方运营商减少，但它们合计覆盖的面积增加。地方运营商在相邻单元能实现多少价值，决定了这种变化能否弥补整块分配的代价。[表 1](tables/table_01.csv)列出了两次拟合的结果，[表 7](tables/table_07.csv)给出了独立样本上的对照。

在仓库根目录执行以下命令，使用已有数据重新分析和画图。普通 CPU 即可。

```sh
python -m pip install -r requirements.txt
python reproduce.py
```

在 derived/ 下查看 figs/ 的六幅图、tables/ 的八张数值表、welfare.csv 的福利分解和 data/ 的实验索引与配对统计。程序会与仓库中的参考数值逐项核对。表 S1 为补充材料，两列的拟合设置有差异。

## 自己分析数据

- [数据说明](DATA.md)介绍 873 组基线及扩展实验、19 组 R2 和 8 组 R3。后两轮的原始数组保存在 data/ 压缩包中。运行 `python analysis/export_data.py --arrays` 即可导出到 derived/data/，每组一个目录。
- [制图](analysis/make_figs.py)、[制表](analysis/make_tables.py)、[福利分析](analysis/welfare.py)均可单独阅读和运行。投稿灰度图在 figures/print/。
- 如需校验文件和重新计算核验统计，在副本中运行 `python prepare.py --hashes --figures`，这会更新 verification/ 下的文件。
- 从头拟合策略、重放模拟和运行求解器对照的方法见[实验文档](EXPERIMENTS.md)。基线保存了汇总记录和出价策略，未逐条保存全部估值抽样。
