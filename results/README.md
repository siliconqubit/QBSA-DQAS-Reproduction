# results/

这里只保留一条记录：`budget100/trials/H2_ideal_qbsa_1_15_52fb169149ad9d.json`（约 37 KB）。根目录的 `QBSA_H2_Replay.py` 用它核对硬编码的 20 门线路与 15 个角度；删掉它脚本仍能运行，只是会跳过这项自检。

完整的 4,280 条逐次试验记录不随仓库分发（体积原因）。重新生成的方式：

- `python scripts/reproduce_all.py` → `outputs/study/` 下的主实验、两组敏感性实验、高预算验证、WSN 与诊断。
- `python scripts/search_budget.py --out outputs/study/budget100` → 本目录对应的 300 条高预算记录。

This folder keeps a single record, the seed-15 trial used by `QBSA_H2_Replay.py` to verify its hard-coded circuit. All other run records are regenerated into `outputs/`.
