# OrderExec

本项目研究订单执行中的三个问题：价格预测能否降低拆单成本，选出的策略组合能否在其他交易日保持优势，以及同一套方法能否用于黄金和白银期货。

## 阅读顺序

1. [Report 9 · 中证 1000 ETF 与股指期货的订单执行研究](development/report/report9.md)  
   从预测误差看起，比较不同执行策略的平均成本、尾部风险和未成交量。
2. [Report 10 · 中证 1000 ETF 与股指期货的组合选优检验](development/report/report10.md)  
   用一半交易日挑选预测与执行组合，再看它在另一半交易日的排名，检验选优结果是否稳定。
3. [Report 11 · 黄金与白银期货的订单执行研究](development/report/report11.md)  
   将同一套方法分别用于黄金和白银期货，独立训练后比较预测表现、执行成本与成交质量。

   [Report 11 PBO · 黄金与白银期货的组合选优检验](development/report/report11_pbo.md)

   每个品种比较 133 个组合。报告用回测过拟合概率（PBO）衡量选出的冠军在另一半交易日排到第 67 名之后的频率，并检验节省成本的同时能否保持成交质量。

## 快速使用

**只看结果**　直接在 GitHub 打开上面的报告即可。图表和汇总表已随仓库提供，原始行情未上传。

**本地试跑**　准备好 Python 3.13、Git LFS 和有仓库访问权限的 GitHub 账号，在 macOS 或 Linux 终端执行以下命令。示例用模拟盘口测试自适应 TWAP，无需下载行情或训练模型。

```bash
git lfs install
git clone https://github.com/ef1026/OrderExec.git
cd OrderExec
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy polars pyarrow pandas
python -m unittest development.execution.signal_twap.tests.test_signal_twap
```

**运行基线回测**　先准备符合项目格式的日行情，例如 `data/IM/YYYY-MM-DD.parquet`。用 `python evaluate.py --help` 查看参数。下面的命令比较 TWAP 和 BestLimit，结果写入 `results/im_demo/summary.csv`。重复运行时请换用新的 `--tag`，避免覆盖已有结果。

```bash
python evaluate.py --symbols IM --algos twap bestlimit --minutes 2 --tag im_demo
```
