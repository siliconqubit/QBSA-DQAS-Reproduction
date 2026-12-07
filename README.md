# QBSA-DQAS 论文复现 · Python

中文 · **[English](README.en.md)**

本项目独立实现 Liu 等人《Quantum-Based Self-Attention Mechanism for Hardware-Aware Differentiable Quantum Architecture Search》附件版本 arXiv:2512.02476v1（2025-12-02）。它包含可训练的量子自注意力、门序列搜索、VQE、带噪声验证、线路压缩和无线传感网络路由。作者的原始实现、搜索配置、逐次运行数据及 WSN 输入文件未随附件提供，本次公开检索亦未找到可核验的作者代码仓库。所有数值均有来源标记。仓库只保留代码、运行所需的输入数据和论文参考值，约 0.2 MB；逐次运行记录不随仓库分发。

只想验证一个具体结果时，可直接运行根目录的 `python QBSA_H2_Replay.py --refit`。它只依赖 NumPy，用独立的稠密矩阵与参数移位梯度，从记录的随机初值重新训练高预算搜索 seed 15 的 20 门 H₂ 线路（100 个种子中表现最好的一次）。仓库保留了对应的一条训练记录，脚本会先把硬编码的门与角度和它逐项核对。

## Windows 上从哪一步开始

克隆仓库后进入包含 `run.py` 的仓库根目录（也可以下载 GitHub 的 ZIP 再解压）。用 PowerShell 或 Anaconda Prompt 建立独立环境。本次运行使用 Python 3.12，CPU 即可。已提供三种分子的 Hamiltonian 与五份校准参数，日常使用无需 IBM 账号，也无需安装 PySCF。

```powershell
conda create -n qbsa python=3.12 -y
conda activate qbsa
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python run.py vqe --molecule H2 --method qbsa --device ideal --preset pilot --seed 42 --out outputs/h2
```

查看 `outputs/h2/vqe.json`。先读 `before.energy`、`before.fci`、`before.delta_E` 和 `before.sector_probability`，再看 `after.gates` / `after.depth` 及优化前后的能量。一个 seed 产生一个达标标记。多种子成功率在运行后写入 `outputs/study/main/summary.csv`；仓库不附带逐次结果，需要时用下方命令生成。

| 目的 | 命令 |
|---|---|
| 验证数学实现 | `python -m unittest discover -s tests -v` |
| 小预算跑通两类任务和出图 | `python scripts/reproduce_all.py --quick --workers 2` |
| 复现主实验、敏感性实验与 WSN 重复 | `python scripts/reproduce_all.py --workers 4` |
| 单跑 BeH₂ 和 Torino 噪声 | `python run.py vqe --molecule BeH2 --device torino --seed 7 --out outputs/beh2` |
| 改成 Hartree–Fock 初态 | `python run.py vqe --initial hf --out outputs/hf` |
| 比较更充分的架构搜索 | `python run.py vqe --preset extended --molecule H2 --out outputs/extended` |
| 跑 109 节点无线网络 | `python run.py wsn --seed 42 --preset pilot --iterations 80 --out outputs/wsn` |
| 用生成的结果重画图 | `python run.py plot --out outputs/study/main` 或 `python run.py plot --out outputs/study/wsn` |
| 用原生门和热弛豫信道复核 | 先 `python -m pip install -r requirements-aer.txt`，再 `python scripts/aer_replay.py --suite outputs/study/main --seed 42 --out outputs/aer` |

`--quick` 用于检验安装与完整数据流。普通 `reproduce_all.py` 运行 100 种子的主实验、两组 10 种子敏感性实验、三种搜索方法的 100 种子高预算验证，以及 WSN 多种子重复，结果放在 `outputs/study`。加 `--aer` 可一并运行原生门复核。多进程增加内存用量，`--workers 1` 可顺序运行。若一次套件运行中断，用同一输出路径和相同设置重跑，会按每次试验的种子与配置跳过已完成记录。在同一个目录同时启动两份完全相同的套件不受支持。运行结果都写入 `outputs/`，不会进入仓库。

## 仓库结构

```text
run.py                 命令行入口：vqe / suite / wsn / plot
QBSA_H2_Replay.py      只用 NumPy 的单文件复核，加 --refit 重新训练
qbsa/                  实现本体：search、circuit、noise、vqe、bench、plots、routing
scripts/               套件编排、结果审计、WSN 重复、分子与校准数据重建
tests/                 19 个数学与物理一致性检验
configs/               敏感性实验的配置覆盖
data/                  三种分子的 Hamiltonian、五份设备校准、图 9 节点坐标
reference/             从论文图表转录的参考值（训练过程从不读取）
results/               单文件复核自检用的那一条 seed 15 记录（约 37 KB）
outputs/               运行生成的结果与图，不进入仓库
```

推送后 GitHub Actions 会安装 CPU 版依赖，运行 `tests/` 的 19 个检验、`QBSA_H2_Replay.py` 与一次小预算命令行冒烟测试；配置见 `.github/workflows/tests.yml`。

## 代码阅读顺序

| 文件 | 对应论文内容 | 可检查的对象 |
|---|---|---|
| `qbsa/search.py` | 公式 5–19，附录 A/B，算法 1 | `Encoder.forward`、`qfeatures`、`metrics`、`search` |
| `qbsa/circuit.py` | 门池、执行、交换、融合、消去 | `pool`、`evolve`、`simplify`、`depth` |
| `qbsa/noise.py`、`scripts/build_profiles.py` | 拓扑与设备校准 | 物理比特、每门误差、非对称读出差错 |
| `qbsa/vqe.py`、`scripts/build_molecules.py` | 图 5–7 和表 I 的物理计算 | 活性空间、Adam、精确密度矩阵、粒子数/自旋扇区和基线 |
| `qbsa/bench.py`、`qbsa/plots.py` | 实验调度、统计、图表 | 原始轨迹、逐组 Wilson 95% 区间、参考值叠图 |
| `qbsa/routing.py` | 公式 20–23，图 8、9 | 谱聚类、全簇稀疏 QUBO、分段求解、连通性与能耗验证 |
| `scripts/aer_replay.py` | 额外物理验证 | 对已学线路分解到原生门，加入持续时间及 T1/T2 后复核 |
| `tests/test_reproduction.py` | 19 个检验 | 梯度、可逆性、相位、压缩、噪声、FCI 和路由约束 |

## 论文的设置与本项目的取值

| 项目 | 附件给出的信息 | 本项目的具体实现 |
|---|---|---|
| 架构参数 | 每个深度有独立的 P、Q，FIT 与正弦位置编码 | 逐层 `(D,1,K)@(D,K,C)`，`(ααᵀ)α + PE`；这种参数化没有约束整个 D×C 矩阵的秩，也可能增加参数量 |
| 两阶段 QBSA | 查询、键经量子特征图测量 Z，再做相似度、余弦相位干涉与多头聚合；位置级量子前馈 | 查询/键共享本头 PQC，不同头独立；头内按深度位置 D 归一化。图文中公式 11 的分母写 C，沿 D 归一化才能给各位置的值加权 |
| PQC 顺序 | 图 2、图 3 与公式 7、12 按矩阵乘法右先作用时有差别 | 默认按图从左向右。图 2 用 RX → RZ → CNOT 链 → RY → CNOT 链。图 3 从 Hadamard 开始，每层 RY → RZ → CNOT 链。配置 `{"order":"equation"}` 交换相应旋转，CNOT 链仍按图的线序。图 3 中两套自由参数按旋转轴命名 |
| 量子电路和训练 | 论文使用 PyTorch 与 PennyLane | 编码器为真实 PennyLane QNode，Pauli-Z 期望精确反传；批量候选、VQE 使用 NumPy 向量化执行，已与独立 PennyLane 门序列交叉校验。注意力得分/softmax、梯度更新在经典 CPU 上 |
| 可微门采样 | Gumbel-Softmax，文字提及 straight-through，算法 1 第 19 行给出离散样本的 cost × log-probability | 默认按算法 1 对选中门的 log-probability 求导，成本停止求导；可配置 `{"estimator":"straight"}` 给门选择再加直通梯度。两者代表不同的梯度估计器。对同一个 Gumbel 样本，正温度不改变 argmax，默认 score 模式的离散样本分布因此不随温度改变 |
| 输出稳定性 | 文字称 L∞，公式 18 排版缺少绝对值 | 使用相邻步骤 logit 矩阵之差的最大绝对值；上一步输出 detach；首步为零 |
| 搜索预算 | 原文没有给出可恢复的超参数表 | 主实验 `pilot` 的 D=5n，5 步，每步 3 个候选，头数 2，每头 3 比特，rank=3，前馈 2 层，lr=.012，dropout=.05，w₁=w₂=1，稳定性系数 .02，注意力温度 1，采样温度 1.6→.4 |
| 架构选取 | 算法返回 C*，没有明确早停与最终候选规则 | 每次保留训练成本最低的 2 个不同序列，加上最终无 dropout 的逐行众数，用独立于训练的额外采样重评分。样本量翻倍。下游能量不参与筛选 |
| Expressibility 和 PST | 公式 15 为 log₂ KL；公式 16 为正逆线路返回初态的频率 | 均匀 12 个保真度区间，对 Haar 密度解析积分；每次候选采样 20 对独立角度。无噪声用精确纯态内积。含噪时使用 U(b)†U(a) 返回概率近似 noisy overlap，每对 4 个随机 Pauli 轨迹，含读出。PST 独立模拟 U(a)†U(a)，每候选 96 shots。混态重叠的定义与分箱原文均未明确 |
| VQE 分子与门池 | H₂ / LiH / BeH₂ 分别为 4/6/8 比特，X、RX、RZ、CZ，Adam 0.1、最多 300 步，阈值 0.1 Hartree | 键长分别 .740、1.600、1.326 Å，BeH₂ 线性对称。STO-3G、RHF、Jordan–Wigner；活性电子数和空间轨道数分别为 (2,2)、(2,3)、(4,4)。LiH / BeH₂ 冻结 1 个核轨道。FCI 为对应活性空间 CASCI 的总能量，包含核排斥和冻结核贡献 |
| 初态与成功率 | 背景介绍一般 VQA 从零态制备。化学实验的特定初态、样本数及 accuracy 分母缺失 | 默认真空态；QAOA 和 RT-QAOA 随后制备均匀叠加。每个搜索种子独立生成并训练一个最终线路，命中为绝对能差 <0.1。固定 ansatz 用独立初始角重训。另报正确粒子数和自旋投影扇区概率，便于发现粒子数泄漏 |
| 五设备 | Fez、Kingston、Marrakesh、Pittsburgh、Torino，原始校准日期与比特映射不详 | 由 qiskit-ibm-runtime 0.49.0 中五份真实来源的公开快照提取同一选取规则下的连通路径，实际选中 0…n−1。Fez、Marrakesh、Torino 快照为 2025-02-26；Kingston 2026-04-15、Pittsburgh 2026-04-17，后两份晚于预印本。本项目没有调用真实量子处理器 |
| 噪声通道 | 原文没有给出完整校准通道 | 主实验将逐门平均不保真度换算成局部 Pauli 去极化概率，并采用逐比特非对称读出。VQE 有噪训练采用 8 条固定随机轨迹的解析伴随梯度；最终能量对该通道用精确密度矩阵评估。Aer 复核把已学电路分解为 RZ、SX、X、CZ，引入门时长、T1/T2、残余门误差；读出误差解析施加到可观测量。两种模型均理想化测量基旋转，未模拟空闲期调度、非马尔可夫漂移或串扰 |
| 六种基线 | DQAS、SA-DQAS、Random、QAOA、RT-QAOA、HEA | 搜索基线共享门池、成本和评估预算；SA 为经典多头注意力与 GELU FFN。随机线路的门槽数与搜索方法相同；HEA 用 RY/RZ + CZ；固定 ansatz 比较 1–5 层。QAOA 默认以化学 Hamiltonian 的对角部分构造相位层，始终用完整 Hamiltonian 评价；`--qaoa-cost full` 对全部 Pauli 项做一次一阶乘积公式。RT 用可证明等价的首层 CX 省略并约束角度，论文未给出迁移至分子任务的完整门表 |
| 压缩与表 I | 交换、融合、消除，保守 / 激进两种 | 默认保守，已训练角度固定，重复规则直到门数稳定。激进模式将 X/S/S† 转为旋转（允许整体相位）。比值按同组优化后总量除以优化前总量；命中数为零时准确率比留空。深度按不相交门可并行的最早时刻计算 |
| 图 6 | 比较无噪搜索/无噪评估、无噪搜索/有噪评估、有噪搜索/有噪评估 | 指定 Fez 作为图 6 的有噪设备（其图 7 三个数与图 6 最后一栏一致）。中间栏冻结理想训练的结构和角度；最后一栏在 Fez 搜索且在 Fez 拟合角度。此三栏同时涉及训练条件，不能把全部差异单独归给 PST |

## WSN 的复现边界

`data/wsn_fig9.csv` 是从图 9(a) 手工数字化的 109 个节点。ID 0 为基站，8 个绿色节点为 CH，其余为传感器。原点取裁剪画布左上角，保留像素坐标。几个重叠标签（例如 4/10/13/14、74/76/79、84/90）存在定位误差。原图无坐标轴刻度，采用各向同性缩放，用“半径 25 时产生 1750 条有向边”标定，平移到 140×70 区域中心。得到的实际包围盒约 140.37×71.69。1750 是标定条件；邻接矩阵与原始网络仍可能存在差异。可用 `--network my_nodes.csv` 导入作者坐标，格式为 `id,role,x,y`，角色用 `BS`、`CH`、`sensor`。

网络采用对称半径图、归一化图 Laplacian 的前 5 个特征向量与 k-means 谱聚类。依供能角色分配 100/200/无限电量，取 ε=.1 作为未公开能耗常数的替代设置，所有方法共享。选取可连接各簇的有向最短路骨干，使用边成本 εd²。每条选中链路按一次发送计费，涉及对汇聚数据的假设。输出中保留每个节点能耗、所有选边、各次不可行采样修复记录。

1. `run.py wsn` 写出的 `full_cluster_qubos.json` 给出各簇完整边变量、偏移、上三角 Q 和能量 slack 位。流量采用每个非网关节点产生一单位、网关吸收全部的解释。为整数 slack，将能量以 0.1 为单位向上量化，容量向下量化。若直接采用这组供需，网关最多接收“入度”个单位，在种子 42 的五个簇均少于所需流量，完整模型无可行解。这条结论只针对本项目对未给定 bᵢ 的取值。
2. 可运行的量子任务将每次加入的源节点作为单一数据包，路由到已连接树，对已经连接的终点做收缩。通过至多 96 个最短简单路径候选形成最多 4 条备选路径、默认不超过 7 个**实际有向边变量**。QUBO 用入/出流平衡平方、两两出边惩罚；预先过滤单边超预算的边。每个节点最终最多一条出边，最终检查半径、容量、出度及每个节点到 BS 的可达性。
3. QBSA 用 H、RX、RZ、RZZ 搜索门序列，每个用到的边变量数共享一个结构，各个子问题单独拟合角度。QAOA 用真实对角目标的相位分离与 X 混合，默认 2 层。按 128 次测量中能耗最低的可行解选边，若全部不满足约束，则按最小汉明距离与成本修复。两个量子方法共用这一规则。greedy 按首跳对网关的剩余距离挑选路径。另列 `local_oracle`，精确选择当次子问题的最低成本路径；贪心构造会改变后续子问题，它不是全网能耗下界。
4. 设置了相同坐标、种子、分簇、候选生成和评估规则。由于逐步建树，方法作出不同选择后可能面对不同子问题。论文缺少 ε、原始坐标、各簇 bᵢ、编译至可模拟比特数的细节、回退/补边策略与精确基线定义，故绝对能耗及百分比必须连同这些假设解释。

## 运行结果

仓库只带代码、输入数据和论文参考值，不附带逐次运行记录。`scripts/reproduce_all.py` 把全部结果写到 `outputs/`（已在 `.gitignore` 中忽略）：

- `outputs/study/main/`：3,600 次主实验的单次 JSON、抽样轨迹、最终结构与角度、优化前后能量、置信区间及图 5–7。每个条件 100 次独立种子；不同方法共享种子编号。每个 trial 保留随机种子和训练曲线，可以逐项定位异常。
- `outputs/study/larger_search/`：用更多候选和搜索步骤重做图 5 的 10 种子敏感性实验。`outputs/study/full_pauli/`：用完整 Pauli 项构造分子 QAOA 相位层重做 10 种子实验。
- `outputs/study/budget100/`：在同一个 H₂、20 门槽、12 个分箱的设置下，将三种搜索方法分别用 100 个种子重跑；每次 60 步 × 12 个训练候选，192 对保真度样本，另加候选复评。详见 `scripts/search_budget.py`。
- `outputs/study/wsn/`：单次完整网络、搜索与选路记录（含 `full_cluster_qubos.json` 与图 9）；`outputs/study/wsn_repeats/`：相同坐标的 10 组不同分簇及优化种子。`outputs/aer/`：第 42 号种子的原生门复核，只回放，不重新搜索或拟合。
- `outputs/study/diagnostics/`：配对种子 McNemar 双侧精确检验（描述性、未校正多重比较）、单独 HF 参考态、量子线路末层灵敏度、噪声可观测量的最低能量及全簇流入上界。
- `reference/` 仅存附件图 5、6、7、9 和表 I 的转录值，绘图时叠加对照；训练模块没有读取这些参照文件。图 5 按图和正文使用 0.95，摘要另写 0.90。
- `results/` 只保留 `QBSA_H2_Replay.py` 自检用的那一条 seed 15 训练记录（约 37 KB），其余记录不随仓库分发。
- 原始快照文件名/日期和 SHA-256 在 `data/profiles.json`。需要重建分子或快照时，在支持 PySCF 的环境中安装 `requirements-build-data.txt`，依次执行 `python scripts/build_molecules.py` 和 `python scripts/build_profiles.py`。已有 JSON 足以重跑其余代码。

## 许可证

代码以 [MIT](LICENSE) 许可证发布。`data/` 中的设备参数来自公开的 Qiskit 校准快照，`reference/` 中的论文数值转录自 arXiv:2512.02476v1 的图表，其版权归论文作者所有；本仓库复现的是该论文的方法，论文与预印本本身不在本许可证范围内。

**来源**　[预印本全文](https://arxiv.org/html/2512.02476v1) · [正式发表版本](https://doi.org/10.1103/qnld-73pk) · [IBM 快照说明](https://quantum.cloud.ibm.com/docs/en/api/qiskit-ibm-runtime/0.49/fake-provider) · [IBM 噪声模型说明](https://quantum.cloud.ibm.com/docs/en/qiskit/build-noise-models)
