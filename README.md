# DDSP 论文复现项目（非官方）

本仓库用于复现论文 **Diversity-aware Dual-promotion Poisoning Attack on Sequential Recommendation**（SIGIR 2025, arXiv:2504.06586）中的核心实验流程。

## 项目说明

- 任务：复现 DDSP 在序列推荐场景下的数据投毒攻击实验。
- 入口：`SELFRec.py`
- 主要配置：`conf/ddsp_beauty.conf`、`conf/ddsp_sports.conf`、`conf/ddsp_toys.conf`
- 批量复现实验脚本：`scripts/run_paper_repro.sh`
- Beam 专项复现实验脚本：`scripts/run_ddsp_beam_repro.sh`
- 结果汇总脚本：`scripts/summarize_paper_repro.py`

## 论文声明

- 我不是该论文作者。
- 本仓库仅用于个人学习与实验复现。
- 论文的版权与学术贡献归原作者所有。
- 若你使用本仓库，请优先引用原论文。

论文信息：

- Yuchuan Zhao, Tong Chen, Junliang Yu, Kai Zheng, Lizhen Cui, Hongzhi Yin.
- **Diversity-aware Dual-promotion Poisoning Attack on Sequential Recommendation**.
- SIGIR 2025. arXiv:2504.06586.

## 如何复现

### 1) 环境准备

```bash
conda create -n ddsp-repro python=3.8 -y
conda activate ddsp-repro
pip install torch numpy scipy scikit-learn matplotlib tqdm numba
```

### 2) 数据准备

确保数据已放在以下目录（与配置文件一致）：

- `dataset/amazon-beauty/`
- `dataset/amazon-Sports_and_Outdoors/`
- `dataset/amazon-Toys_and_Games/`

### 3) 单次运行（示例）

```bash
python SELFRec.py -c conf/ddsp_beauty.conf
```

### 3.1) 仅生成投毒数据（不跑第 3 阶段训练）

适合做 co-visitation / 全局点击图分析，只需要产出 `dataset/poison/.../best.txt`：

```bash
python SELFRec.py -c conf/ddsp_beauty.conf  # 先确保配置里包含：pipeline.only_poison=on
```

### 3.2) 复用已有投毒数据（跳过生成，直接跑第 3 阶段）

如果你已经有 `best.txt`（或任意投毒数据文件），可以在配置里设置 `poison.set=<path>`，将跳过第 2 阶段的投毒生成，直接加载该文件进入第 3 阶段训练评测。

### 4) 批量复现（论文网格）

默认遍历：`beauty/sports/toys` × `SASRec/CL4SRec` × `greedy/beam` × `seed=2020..2024`。

```bash
bash scripts/run_paper_repro.sh paper_repro_sigir25
```

### 5) 仅跑 beam 组合（快速复现）

```bash
bash scripts/run_ddsp_beam_repro.sh ddsp_beam_only beauty SASRec 2020,2021,2022,2023,2024
```

### 6) 汇总结果

```bash
python scripts/summarize_paper_repro.py --run-dir runs/paper_repro_sigir25
```

输出在 `runs/<run_name>/results/`，主要文件：

- `per_run_metrics.csv`
- `mean_std_metrics.csv`
- `summary.txt`

## Co-visitation 快速统计（可选）

用于对比 clean vs poison 中 target item 附近的共访问变化与注入资源开销：

```bash
python scripts/covisit_report.py --clean dataset/amazon-beauty/train.txt --poison <poison.txt> --target 5089 --directed --max-distance 1
```
