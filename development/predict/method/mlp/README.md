# MLP

每个品种及[扫描配置](../../configs/feature_scan.json)独立训练一个全连接网络。结构为 `输入 d → Linear(64) → ReLU → Linear(32) → ReLU → Linear(6)`。六个输出共用隐藏层，末层为线性层，输出可取正负值。

同一品种、输入组和档位衰减值下，使用与 Ridge 相同的输入、标签、样本范围、时间切分与预处理。E1、E2 选择 Imbalance，E3、E4 选择 OFI，E5、E6 拼接二者。每组都有公共盘口基础量。

首轮对标准化的六维目标优化 MSE，使用 AdamW、批大小 2,048，最多 50 个 epoch。模型验证 MSE 连续 5 轮没有严格改善时停止，并恢复最佳权重。各配置使用种子 0、1、2 单独训练和执行评价，报告逐种子结果及均值、标准差。优化器参数和种子记录在[首轮训练配置](../../configs/first_round_training.json)。额外学习率和 `weight_decay` 搜索由[实验方案](../../../../proposal.md#mlp-优化设置)另行定义。
