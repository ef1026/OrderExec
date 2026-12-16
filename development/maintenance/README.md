# 本地维护工具

| 目录 | 用途 |
|---|---|
| [storage](storage/) | 数据集去重与存储核对 |
| [legacy_predictions](legacy_predictions/) | 早期预测审计、重建与留存管理 |
| [plan6](plan6/) | 第六轮资源探测、续跑、选择与交付审计 |
| [tests](tests/) | 维护工具单元测试 |
| [runs](runs/) | 既有维护记录、失败证据和回执 |

根目录同名脚本保留为兼容链接。维护脚本可能改动实验资产，检查目录结构只需从项目根运行单元测试。

```bash
python -B -m unittest discover -s development/maintenance/tests
```

旧测试入口 `development/maintenance` 发现同一组用例。Linux 进程文件描述符检查在 macOS 上跳过。
