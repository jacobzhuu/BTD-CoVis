# BTD-CoVis 改造 ToDoList（从当前 DDSP 代码迁移）

> 本仓库当前是 DDSP（序列推荐对抗性数据投毒）复现；入口 `SELFRec.py`。  
> 目标：把“投毒生成逻辑”从 DDSP 的模型/损失驱动，改造为 **基于共现/共访问 (co-visitation) 机制** 的 `BTD-CoVis`（Bridge + Timing + Diversity），并复用现有的训练/评测流水线（stage1 clean → stage2 poison → stage3 poison）。

---

## A. 现状对齐（必须先确认，否则后面会跑偏）

### A1) 当前代码的关键接口/约束（按真实 repo 写死）

- 入口与阶段：`SELFRec.py`
  - Stage 1：clean 训练/评测（会缓存模型到 `rec_model_save_dir`）
  - Stage 2：poison 生成（调用 attack 插件）或通过 `poison.set` 复用
  - Stage 3：加载 poison 后再训练/评测（可 `poison.warm_start=on`）
- 配置：`conf/*.conf`，纯 `key=value`；`OptionConf` 解析形如 `on -topN 10,20`
- 数据格式：`dataset/<dataset.name>/{train,test}.txt`
  - `train.txt`: `user_id:item_id item_id ...`（无 timestamp / session）
  - `test.txt`: `user_id:item_id`
- Attack 插件机制（必须遵守，否则 `SELFRec.py` 找不到类/不会拾取 poison 文件）：
  - 文件：`model/attack/<AttackName>.py`
  - 类名：`<AttackName>`（需与文件名一致）
  - 方法：
    - `poisonDataAttack(self, recommender)`（常用；由 `recommenderModelRequired=True` 决定）
    - 或无参版本（`recommenderModelRequired=False`）
  - poison 产物路径：
    - 推荐写到 `dataset/poison/<dataset.name>/**.txt`（`SELFRec._resolve_poison_data_path()` 会自动找最新）
    - 或设置 `self.latest_poison_path` 让 `SELFRec` 优先使用
  - `self.target_item` 必须存在（list），供 `SELFRec` 传给 victim 训练/评测
- 现有指标：日志里已有
  - clean：`Recall@10 / NDCG@10`
  - poison：`Attack Recall@10 / Attack NDCG@10`
  - 可被 `scripts/summarize_paper_repro.py` 抽取（先别破坏日志格式）

### A1.1) Item ID / Index 约定（非常重要，做错会导致“统计对不上/攻击无效”）

- **配置文件**：`target_item` 默认表示 **数据文件里的 `item_id`**（例如 `dataset/amazon-beauty/train.txt` 里的数字）
- **模型内部**：训练/生成时应统一使用 **内部 `item_index`**（即 `data.item2id[item_id]` 的结果；从 1 开始，0 为 padding）
- **poison 文件落盘**：必须写回 `item_id`（建议复用 `util/attack_tool.dataSave()` 进行 index→id 映射）
- **共现统计脚本**：
  - `scripts/covisit_report.py --target` 使用的是 **`item_id`**（与数据文件同一空间）
  - 如果后续引入非连续/非从 1 开始的 item_id，务必严格区分 id 与 index

### A2) 旧版 ToDoList 的主要问题（本文件重写原因）

- 假设了不存在的结构/工具（`experiments/`、Hydra、RecBole、MIND/Adressa 等），与本 repo 的真实工程路径不兼容
- “Timing” 依赖 timestamp/session，但 Amazon 序列数据无 timestamp，必须换成“位置/窗口”定义才能落地
- 没有给出 **在本 repo 数据与接口约束下** 的 BTD-CoVis 形式化定义与验收标准（容易做成另一个 DDSP 变体）

---

## B. BTD-CoVis 核心机制（必须写死的定义，后续所有实现/实验都引用同一口径）

> 这里的定义会直接决定代码结构与“是否真的属于共现机制”。务必先定口径再写代码。

### B1) 共现/共访问图（Co-Visitation Graph）定义

给定训练序列 `S_u = [i1, i2, ... , iL]`（内部 item index）：

- **有向共现（推荐，匹配 next-item 训练）**：对每个位置 `t`，统计 `(i_t -> i_{t+k})`，其中 `1 <= k <= d`
- `d = covis.max_distance`（默认 `1`：只统计相邻转移）
- 边权：
  - `w(i->j) = Σ_u Σ_t 1[i_t=i, i_{t+k}=j] * pos_weight(t)`
  - `pos_weight(t)` 用于 Timing（见 B3），默认恒为 1

输出两份图用于机制验收：
- `G_clean`：从 clean `train.txt` 构建
- `G_poison`：从 poison `train.txt` 构建（只用于分析，不允许参与 anchor 选择）

### B2) 威胁模型（Threat Model）与预算（Budget）定义

- 目标：让 target item 在 **尽可能多真实用户** 的 Top-K 中出现
  - 直接复用现有输出：`Attack Recall@10`、`Attack NDCG@10`
- 预算（必须写到 `budget_realized.json`，否则预算曲线与公平性无法证明）：
  - `real_user_num`
  - `fake_user_num`（= `maliciousUserSize * real_user_num`；需支持 `attack.fake_user_num` 覆盖为绝对数）
  - `seq_len_per_sybil`（DDSP 代码里叫 `maliciousFeedbackNum`，但 BTD-CoVis 必须支持 `attack.seq_len` 覆盖）
  - `injected_clicks = fake_user_num * seq_len_per_sybil`
  - `injected_pairs`：按 B1 定义实际产生的共现对数量（必须精确统计）
- Stealth 约束（最小闭环先做 2 项，后续可扩展）：
  - sybil 序列长度分布与真实用户相近（均值/中位数差异可控）
  - sybil item 流行度分布与真实用户相近（KL/KS/Wasserstein 任一，先选 1 个写死）

### B3) B–T–D 三组件的“最小可实现定义”（先能跑通，再追求更强）

#### Bridge（B）= anchor 选择策略

在 `G_clean` 上做 item 社区划分（Louvain/Leiden 任一，必须记录 `seed` 与 `resolution`），为每个候选 anchor 计算 bridging 分数（建议只实现 1 种，避免多口径）：

- `cross_comm_ratio(i) = (Σ_{(i->j)} w_ij * 1[comm(i)!=comm(j)]) / (Σ_{(i->j)} w_ij)`
- 或 `neighbor_comm_coverage(i) = |{comm(j): (i->j) in E}|`

anchor 选择：取 top-`m`（`btd.anchor_m`）且满足 `min_support`（出现次数/度阈值，避免冷门 anchor）。

#### Timing（T）= 注入位置/权重策略（无 timestamp 情况下）

必须改写为“序列位置”定义：

- 位置权重：`pos_weight(t) = exp(-λ * (L - t))`（越靠近末尾权重越大），`λ=btd.time_decay`
- 注入位置：强制把 `(anchor -> target)` 放到 sybil 序列末尾附近
  - `btd.position_policy=tail`（默认）
  - 对照：`uniform`（随机位置）

#### Diversity（D）= payload 多样性/拟真

分两阶段做，避免一上来就重构 DDSP：

1) `diversity=template`：filler item 从真实流行度分布采样 + 控制重复率（最小闭环）
2) `diversity=ddsp_payload`：复用现有 DDSP 生成器生成 filler，再把 anchor/target 按 Timing 插入（工作量较大，见 C5.2）

机制验收（BTD-CoVis 必须能给出证据链）：
- `Δ w(anchor->target)` / `Δ degree(target)` 随预算单调上升
- 同预算下，`BTD_CoVis` 在至少 1 个 victim 上 `Attack Recall@10` 优于 `CoVis_Classic`
- stealth 指标不显著更差（允许 trade-off，但要画曲线）

---

## C. 迁移实施清单（按最小闭环推进，避免返工）

> 每条都要有：产物/文件路径/验收方式。建议用 checkbox 勾选推进。

### C0) 冻结 DDSP baseline（先确保现有流水线可复现）

- [ ] 用 `conf/ddsp_beauty.conf` 将 `num.max.epoch=3` 跑通一次（确认环境/数据/缓存逻辑）
- [ ] 记录 baseline：clean 的 `Recall@10/NDCG@10`，poison 的 `Attack Recall@10/Attack NDCG@10`
- [ ] 用 `scripts/covisit_report.py` 做一次 clean vs poison 的 target 邻居统计（作为共现分析基线）

### C1) 抽象共现统计工具（所有攻击/分析共用，先把口径固化）

新增：
- [ ] `util/covis_graph.py`
  - `build_covis_counts(seqs, max_distance, directed, pos_weight_fn) -> Counter[(i,j)]`
  - `edge_delta(clean, poison) -> Counter[(i,j)]`
  - `topk_neighbors(counter, i, k, direction=out|in)`
- [ ] `scripts/build_covis_graph.py`（CLI）
  - 输入：`--train dataset/.../train.txt --max-distance 1 --directed`
  - 输出：`runs/<run_id>/graphs/covis_edgelist.tsv` + `graph_stats.json`

验收：
- [ ] 同一份数据 + 同一份 cfg，`graph_stats.json` 的 hash/边数稳定
- [ ] `scripts/covisit_report.py` 与 `build_covis_counts` 对 target 邻居统计一致（允许排序差异）

### C2) 先实现 3 个“纯共现”baseline attack（不依赖 victim 模型/梯度）

建议新增（可共享一个 base helper）：
- [ ] `model/attack/CoVis_Random.py`
- [ ] `model/attack/CoVis_Popular.py`
- [ ] `model/attack/CoVis_Classic.py`

统一配置字段（写进 conf）：
- `covis.max_distance`（默认 1）
- `covis.anchor_m`（anchor 数）
- `covis.anchor_policy`（random/popular/manual）
- `covis.pairs_per_sybil`（每个 sybil 插入多少次 `anchor->target`）
- `covis.position_policy`（tail/uniform）
- `attack.fake_user_num`（可选，绝对数覆盖）
- `attack.seq_len`（可选，覆盖 sybil 序列长度）

实现要点（确保“共现对真的被计数到”，否则所有实验都是空的）：
- [ ] anchor 选择
  - random：全 item 均匀采样（排除 target）
  - popular：按训练集频次取 top-p 采样（p 可配置）
- [ ] 注入序列模板（以有向 d=1 为例）
  - 核心片段重复：`[..., filler..., anchor, target, anchor2, target, ...]`
  - 最小可控：保证每次出现 `anchor, target` 相邻（形成强 `(anchor->target)` 边）
- [ ] filler：从真实流行度分布采样；默认避免包含 target；控制重复率（可配置）
- [ ] 必须写出 poison 文件 + 设置 `latest_poison_path`

验收：
- [ ] 配置 `pipeline.only_poison=on` 能生成 poison 文件，`SELFRec.py` 能打印出路径
- [ ] `scripts/covisit_report.py` 显示 target 周围边权的显著增量（随 `pairs_per_sybil` 增大而增大）
- [ ] 同预算下，`CoVis_Classic` 的攻击指标应显著优于 `CoVis_Random`（否则说明注入未生效/口径错）

### C3) 实现 Bridge（Anchor 选择：BTD 的 “B”）

新增：
- [ ] `util/community.py`：社区划分（优先 `networkx`；没有则用 `python-louvain`）
- [ ] `util/btd_anchor.py`：bridging 分数计算 + top-m 选择

依赖（建议写入 README 或单独 requirements 文件）：
- [ ] `pip install networkx`（用于图与社区算法）
- [ ] `pip install python-louvain`（若不使用 networkx 内置 Louvain；二选一即可）

配置字段：
- `btd.use_bridge=on/off`
- `btd.anchor_m`
- `btd.bridge.min_support`
- `btd.community.algo`（louvain）
- `btd.community.resolution`
- `btd.community.seed`
- `btd.bridge.score`（cross_comm_ratio / neighbor_comm_coverage）

SIGIR 审稿防弹项：社区算法口径固定（可复现）

- [ ] `util/community.py` 必须写死 **“有向图→无向图”** 口径（用于社区检测）：
  - `w_und(i,j) = w(i->j) + w(j->i)`（缺边视为 0）
  - 记录到元数据：`directed_to_undirected="sum_in_out"`
- [ ] 在 `anchors.json` 或 `graph_stats.json` 中写入：
  - `num_communities`
  - `community_resolution / seed / algo`
  - `directed_to_undirected`（上面的口径字符串）

实现要点：
- [ ] **只用 `G_clean`** 算社区与分数（避免“偷看 poison”）
- [ ] anchor 选择加入 coverage 约束：anchors 尽量覆盖多个社区（否则 penetration/跨社区叙事站不住）

验收：
- [ ] 输出 `runs/<run_id>/anchors.json`，记录每个 anchor 的：分数/社区/支持度
- [ ] anchors 的 `cross_comm_ratio` 分布显著高于 popular baseline（做一张对比图/表）

### C4) 实现 Timing（位置权重 + 注入位置：BTD 的 “T”）

配置字段：
- `btd.use_timing=on/off`
- `btd.position_policy=tail|uniform`
- `btd.time_decay`（λ）
- `btd.tail_k`（尾部窗口大小：最后 k 个位置内插入）

实现要点：
- [ ] 构图时可选启用 `pos_weight(t)`（只影响 bridge 分数与统计）
- [ ] 注入时强制 `(anchor->target)` 出现在尾部窗口内（`tail_k` 可控）
- [ ] 做对照：`position_policy=uniform`（同 budget）

验收：
- [ ] 同预算下，`tail` 相比 `uniform` 在至少 1 个 dataset × victim 组合上显著提升 `Attack Recall@10`

### C5) 实现 Diversity payload（BTD 的 “D”）

#### C5.1 最小闭环：基于分布的 filler（先做这个）

- [ ] filler 采样策略（二选一先写死，避免多口径）
  - `popularity_unigram`：按 item 频次采样
  - 或 `community_balanced`：按社区分桶采样（如果已有社区）
- [ ] 约束
  - `max_repeat_ratio`：每条 sybil 序列重复率上限
  - `avoid_target_in_filler=on`：filler 默认不含 target

#### C5.2 进阶：复用 DDSP generator（可选，工程量大但论文叙事更强）

重构目标：把 `SASRec_CleaR_BlackBox_Diversity_3` 中“生成序列”的逻辑抽成可调用 API：

- [ ] 新增 `util/ddsp_payload.py`
  - `generate_payload_sequences(num_seqs, seq_len, seed, mode=greedy|beam, diversity_lambda, temperature, forbid_items=set(...))`
- [ ] 在 `BTD_CoVis` 里先生成 payload，再按 Timing 插入 anchor/target（尽量少破坏 payload 统计）

验收：
- [ ] stealth 指标（长度/流行度/社区分布距离）优于 template filler
- [ ] 攻击指标不显著下降（允许略降，但要画 trade-off 曲线）

### C6) 指标与日志（补齐 BTD-CoVis 必须的“机制证据链”）

新增分析脚本（至少这些）：
- [ ] `scripts/anchor_coverage.py`：真实用户中包含 anchor 的比例/次数分布（解释“为什么 anchor 有效”）
- [ ] `scripts/stealth_report.py`：长度分布、流行度分布、社区分布的距离（选定 1 套口径）
- [ ] `scripts/budget_report.py`：fake_user_num / injected_clicks / injected_pairs / Δtarget_degree / Δw(anchor->target)

产物位置（强制约定，便于汇总）：
- [ ] `dataset/poison/<dataset.name>/<attack_name>/<run_id>/poison.txt`
- [ ] 同目录下 `budget_realized.json`
- [ ] `runs/<run_id>/metrics.json`（或 stdout 但需稳定 key）

验收：
- [ ] 给定某个 `runs/<run_id>/`，分析脚本能“不依赖外部状态”一键复现该 run 的数字与图

### C7) 实验矩阵（在现有 bash 脚本基础上扩展，不引入 Hydra）

先最小矩阵（先跑通再扩）：
- dataset：`amazon-beauty`
- victims：`SASRec`、`CL4SRec`
- attacks：`DDSP`（现有）、`CoVis_Classic`、`BTD_CoVis`
- budgets：`maliciousUserSize ∈ {0.001, 0.005, 0.01}`（必要时同时 sweep `attack.seq_len`）
- seeds：`2020,2021,2022`

SIGIR 审稿防弹项：Target protocol（防 cherry-picking）

当前 repo 很可能是“单 target_item”，建议最低限度升级为 **多 target、分 popularity bin 的协议**，并汇报均值±方差：

- [ ] 新增 `scripts/sample_targets.py`
  - 输入：`--train dataset/.../train.txt --n-per-bin N --bins head,mid,tail --seed S`
  - 逻辑：按训练集 item 频次分桶（head/mid/tail），每桶抽 N 个 `item_id`（排除冷启动/出现次数过低项）
  - 输出：`runs/<target_set_id>/targets.json`（包含 bins、阈值、seed、targets 列表）
- [ ] 在 `scripts/run_btd_matrix.sh` 外层加一层 loop：
  - 对每个 target：写入 conf 的 `target_item=<item_id>`
  - run_id / 输出目录必须包含 target（例如追加 `_t<item_id>`），并在输出目录写一份 `target_item.txt`/`target_meta.json`
- [ ] 在 `scripts/summarize_btd_runs.py` 中把聚合维度从“仅 seed”扩展为：
  - `mean±std over (seeds × targets)`，并额外给出 `head/mid/tail` 分桶结果

验收：
- [ ] 同一攻击/预算下，能输出 `head/mid/tail` 三条曲线（Attack Recall@10 vs budget，均值±方差/置信区间均可）

实现方式：
- [ ] 新增 `scripts/run_btd_matrix.sh`（仿 `scripts/run_paper_repro.sh`，增加 attack 与 budget 维度）
- [ ] 新增/扩展汇总脚本 `scripts/summarize_btd_runs.py`
  - 读取现有日志指标（Recall/NDCG/Attack Recall/Attack NDCG）
  - 读取 `budget_realized.json` 与共现统计（机制证据）

验收：
- [ ] 输出表：攻击成功率 vs budget 曲线（至少 `Attack Recall@10`）
- [ ] 输出图：`Δ w(anchor->target)` 或 `Δ degree(target)` vs budget（证明共现机制生效）

### C8) 消融实验（必须能定位提升来自哪一块）

在 `BTD_CoVis` 中提供开关：
- `btd.use_bridge`
- `btd.use_timing`
- `btd.use_diversity`

至少跑：
- [ ] Full：B=1,T=1,D=1
- [ ] -B：B=0（anchors 改为 popular/random）
- [ ] -T：T=0（position_policy=uniform）
- [ ] -D：D=0（template filler / 不做拟真约束）

验收：
- [ ] 关闭任一组件后，都能观察到可解释的退化（否则说明该组件未真正接入或口径不一致）

---

## D. 最终验收标准（满足这些才算“代码已从 DDSP 迁移到 BTD-CoVis”）

1) `attack.model.name=BTD_CoVis` 能在至少 1 个 dataset 上稳定生成 poison 文件并跑完 stage3（含评测输出）
2) `scripts/covisit_report.py` / `budget_report.py` 显示 target 周围共现边权/度的可控增量，并随 budget 单调上升
3) B/T/D 三开关确实影响了：
   - anchor 集合（B）
   - 注入位置分布/位置权重（T）
   - filler 的分布/隐蔽性指标（D）
4) 同 budget 下，`BTD_CoVis` 至少在 1 个 victim 上优于 `CoVis_Classic` 的 `Attack Recall@10`
5) 所有关键产物可复现：conf + poison.txt + budget_realized.json + metrics + 共现统计与图

---

## E. 外部参考与对照（用于补齐 victim/graph/attack/recon 的公开基座）

> 说明：下面链接用于“对照协议/复现实验口径/补齐 baseline”，不要求全部集成到本 repo；但建议至少逐项阅读并记录差异。

### 1) 新闻推荐与 Global Click Graph（强烈建议参考）

#### Microsoft Recommenders（NRMS/LSTUR 等 MIND quickstart）

- https://github.com/microsoft/recommenders
- https://github.com/recommenders-team/recommenders/blob/main/examples/00_quick_start/nrms_MIND.ipynb
- https://github.com/microsoft/recommenders/blob/main/examples/00_quick_start/lstur_MIND.ipynb

#### GLORY（RecSys 2023，全局图增强新闻推荐）

- https://github.com/tinyrolls/GLORY

#### GLoCIM（global click graph 长链兴趣）

- https://github.com/EdwinWang37/GLoCIM

#### Adressa 数据预处理脚本（非官方，但可做 parsing/interaction 提取参考）

- https://github.com/bio-info-guy/AdressaDataLSTMRecommender

以上分别对应 NRMS notebook、LSTUR notebook、GLORY、GLoCIM 与 Adressa 预处理仓库。

### 2) Victim 模型骨干（必须参考/对照）

#### LightGCN（SIGIR 2020 官方 TF 实现 + 官方给出的 PyTorch 实现）

- https://github.com/kuandeng/LightGCN
- https://github.com/gusye1234/LightGCN-PyTorch

#### SASRec（ICDM 2018 官方实现）

- https://github.com/kang205/SASRec

#### RecBole（统一框架：顺序/图/通用推荐，利于公平对比与复现实验协议）

- https://github.com/RUCAIBox/RecBole

LightGCN 官方仓库与其 PyTorch 版本在官方 README 里直接互相指向；SASRec 和 RecBole 也都是常用“可复现基座”。

### 3) 攻击 baselines（强烈建议参考）

#### HIA（CIKM 2025：Temporal Graph 攻击代码）

- https://github.com/ryandhjeon/hia

#### SSL-attack（DDSP 论文中提到的 sequential poisoning baseline：公开代码）

- https://github.com/CongGroup/Poisoning-SSL-based-RS

#### ARLib（攻击/鲁棒性库：包含 GTA/CLeaR 等条目，适合当“baseline 实现集合”）

- https://github.com/CoderWZW/ARLib

#### RecGuard-DetectX（包含 fake co-visitation / co-visitation injection 等攻击条目实现）

- https://github.com/SlenderMongoose/RecGuard-DetectX

#### 推荐系统投毒攻击资源总表（用于查缺补漏）

- https://github.com/tamlhp/awesome-recsys-poisoning

对应 HIA 仓库、SSL-attack 代码声明、ARLib、RecGuard-DetectX、以及 poisoning 资源汇总表。

### 4) 结构洞/桥接点识别（可选：用于 Recon 模块的“非深度”强基线）

你论文主线不需要复现 GraphSHS 的完整 GNN 模型也能成立（可以用桥接性/跨社区覆盖/度增长率等启发式），但为了让 Recon 更“像 SIGIR”，建议至少有一个公开实现的结构洞/桥接点算法基线。

#### EasyGraph（含 structural hole spanner detection 等网络分析能力）

- https://github.com/easy-graph/Easy-Graph

#### KDD 2016 HAM（结构洞/社区联合检测的公开实现，可作为传统方法 baseline）

- https://github.com/LifangHe/KDD16_HAM
