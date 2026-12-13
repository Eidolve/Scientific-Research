# Scientific Research

**AI4AI · 从科学发现到人工智能研究**　|　[Research papers, implementations and data](research/)

首批研究集中在四个问题上。怎样让一次推理多生成一些内容？注意力计算有哪些操作无法省去？同样的训练或采样预算该放在哪里？智能体怎样设计下一次查询，才能知道之前不知道的东西？

建议从[多候选推测解码](research/speculative-verification/)开始。这个方向有完整的数学推导、C++ 采样器、三个可直接运行的 Transformer、真实文本生成记录和大词表压力实验。下列研究稿按问题独立组织，正文使用英文。每篇分别注明已有结果、本文的推导与实验范围。所有理论推进均为研究稿，尚未经过外部同行评议。

## 从一次命中追到整个推理过程

生成时，小模型提前提出若干候选。大模型要保持它原有的输出分布，同时尽量用上已经算好的候选。把草稿位置看作竞拍者、词元看作类型，就能借用拍卖理论中的随机评分。关键变化是让每个位置独立抽分，再通过成对交换调节谁获胜的概率。最后一次分布修正补足原本无法由草稿提供的质量。

| 问题 | 本次得到的结果 | 对系统设计的影响 |
|---|---|---|
| [怎样达到已知的最优命中率？](research/speculative-verification/README.md#the-construction) | 对任意离散目标和 $k$ 个独立同分布候选，构造至多 $3V-2$ 个非零词元与分数配对的精确采样器。 | 预处理只需一次排序和线性扫描，无需枚举候选组合或迭代求解条件概率。 |
| [大词表能否省掉排序？](research/speculative-verification/grouping.md) | 以 $B$ 组近似概率比，保持目标分布，命中率损失至多 $k/(4B)$。12.8 万词、8 候选的合成分布上，1,024 组直接保留率 92.647%，最优值 92.718%。 | 分组实现单行约 0.658 ms，递归基线约 0.290 ms。若每次额外命中节省约 2.88 ms 以上，按这组测量才有望抵消额外验证时间。 |
| [怎样训练草稿模型？](research/speculative-verification/training.md) | 四候选拒绝概率对草稿概率向量是凸函数。按这个目标训练，调参后的命中率 92.400%，正向 KL 为 91.968%。 | 换回递归验证，正向 KL 反超。草稿质量与验证算法要一起评估。 |
| [每次命中的价值相同吗？](research/speculative-verification/weighted.md) | 给定每个词元的非负收益，以 $O(V\log V)$ 次算术操作分配命中质量。示例中命中率保持 74%，收益从 1.40 到 1.56。 | 当后续可复用工作量只取决于命中的词元时，可以直接优化节省的工作。 |
| [实际生成时快了多少？](research/speculative-verification/README.md#full-generation) | 相同四候选下，三个小模型的留出命中率均值为 91.235%，递归为 85.650%。共享 KV 时每次调用分别生成 1.909 和 1.852 个字符。 | 减少了目标模型调用。CPU 吞吐对缓存、实现与计时环境敏感，尚无大模型服务加速结论。 |

[直接生成文本](research/speculative-verification/README.md#reproduce) · [训练好的权重](research/speculative-verification/models/) · [原始接受率](research/speculative-verification/acceptance.csv) · [缓存生成记录](research/speculative-verification/cached.csv)

## 表示、学习与智能体

| 研究方向 | 主要结果 | 适用条件或反例 |
|---|---|---|
| [Masked attention · 注意力计算下界](research/bilinear-algorithms/attention.md) | 对 $r$ 个非平凡查询、$m$ 条可见边，精确 softmax 注意力至少需要 $m-r$ 次指数运算。只返回一个值通道也要承担分数计算的代价。[同度数掩码](research/bilinear-algorithms/)的算术指数可相差 $5/96$。 | 独立输入、精确实数直线电路，允许嵌套指数。下界不约束近似算法。 |
| [KV cache · 合并与分配](research/bilinear-algorithms/cache.md) | 在上述独立性失效处做算法。先精确合并第一层相同键，再筛选。在每头预算相同时，平均预测 KL 从 0.005131 降至 0.003464。 | 三个 ALiBi 字符模型，每个 13,728 个留出目标，旧缓存 384 槽减至 96 槽。最近位置分配的真实字符 NLL 略低。 |
| [Diffusion · 四次去噪调用](research/learning-dynamics/) | 对居中白化的扩散流，指定规则类内局部最优误差阶为 $O(T^9)$。在数字数据 $T=.995$ 时，插值法轨迹 RMS 误差为 0.15639，最佳对照为 0.29603。 | 使用从真实数据构造的混合分布和精确后验。局部最优法在八种有限区间设置中有七种输给插值法。 |
| [Data selection · 样本压缩](research/learning-compression/) | 单次更新可精确计算所有一换一替换的重训损失。保留 3,823 个样本中的 100 个，2,671 字节的样本载荷达到跨书写者准确率 96.10%。 | 全量为 98.66%。同预算一阶方法为 96.27%。新方法在三个预算上的测试平方误差最低。[直接运行分类器](research/learning-compression/digits.py) |
| [Game learning · 主动辨识博弈](research/game-learning/) | 公开支持图是森林、局部探测矩阵可逆时，$R$ 次双向查询恢复 $R$ 类私有状态下的未知支付。每个独立环留下 $R^2$ 个自由度。 | Leduc 实验三次双向查询后再解线性规划。需要完整序列梯度。等量返回信息下，含噪时单向查询表现更好。 |
| [Noisy contractions · 噪声下的算力分配](research/crossing-noise/) | 在可解的双分支张量收缩族中，按 1∶6 分配宽度达到全局最优，相对 RMS 为 9.968%，均分下界为 10.647%。 | 指定独立输入和两档增益误差的总体解析结果。真实硬件还要测量漂移相关性与传输代价。 |
| [Periodic encoders · 周期编码与低秩表示](research/phase-precision/) | 用 Smith 不变量确定精确表示所需的秩。低于该秩时，同时给出网格、动态范围和增益漂移的匹配上下界。 | 固定有限相位目标，量化作用于矩阵乘积。另附 [2,016 组构造的计算程序](research/phase-precision/phase.py)及[30 组数值结果](research/phase-precision/tradeoff.csv)。 |

## 基础科学研究稿

| 研究 | 推进与边界 |
|---|---|
| [Discrete geometry · 方格上的四点禁形](research/discrete-geometry/) | 禁止四点共线或共圆。第三次随机匹配利用两个既有点的联合位置，得到候选渐近下界 $\liminf f(n)/n>2.3604$。[有理数计算](research/discrete-geometry/NUMERICS.md)覆盖权重和积分界，随机匹配部分依靠数学证明。尚无实用的有限棋盘阈值。 |
| [Quantum information · 高距离量子码](research/quantum-information/) | 对一个逻辑 qudit 的 $\mathbb F_q$ 线性纠缠辅助稳定子码，推导 $d=n-s$ 且 $n\ge2s+2$ 时所需预共享纠缠对数。区分已有的 $s=1$ 结果和推广。 |
| [Extremal analysis · 自卷积峰值](research/extremal-analysis/) | 对区间阶梯函数在本质上确界范数下的所有极限，构造任意小的严格降峰扰动，兼顾有符号与非负情形。附有限网格有理数细分。 |
| [Periods · 散射振幅中的两个函数](research/periods/) | 逐圈系数生成相同的域。在 $\pi$ 和奇数 ζ 值联合代数独立的假设下，两个函数及其各阶导数联合代数独立。附十二圈符号计算。 |

## 科学发现怎样改变了选题

本次检索以 2026 年 12 月 13 日为时间点，具体使用的原文、公式和已有结果列在各稿中。

* [OpenAI 数学论文](https://github.com/openai/math)及[发布记录](https://github.com/openai/math/blob/main/history.md)中的张量几何，与[矩形乘法结果](https://people.csail.mit.edu/virgi/rectangularmultopt.pdf)一起把掩码问题转化为加权矩形覆盖。进一步追问哪些输入在实际网络中并不独立，产生了 KV 合并实验。
* [Anthropic 的数学论文](https://github.com/anthropics/formal-math)中，3-SAT 附录的交叉分解允许不同分支相互抵消。引入增益漂移后，抵消之前的两路能量成为决定误差的量。
* [Google Cogentic](https://github.com/google-research/google-research/blob/master/cogentic_research_papers/README.md)的样本压缩和虚拟博弈工作引出两个计算问题。知道一个小表示存在后，怎样找出来？知道一种更新规则收敛很慢后，能否主动设计查询，直接辨识未知博弈？
* [拍卖中的随机评分](https://arxiv.org/abs/1811.11417)和[鞅耦合](https://arxiv.org/abs/1808.01390)提供了生成候选和分配概率的新组合。真正决定它能否用在推理中的，是条件采样成本与额外命中的价值。

## 还有哪些问题会改变判断

最值得继续的是在真实大词表模型上测量一次命中的实际价值。用同一批前缀、同一草稿分布和相同的并发请求量，比较递归验证、分组验证及不放回候选。把新增的 GPU 同步时间计入端到端延迟。如果一次命中的收益依赖整棵候选树，现有的词元收益模型就需要扩展。

第二个问题是旋转位置编码下的缓存。第一层相同词元在旋转后通常已经有不同的键。要在这种结构中复用合并算法，需要根据未来查询的方向与距离给出可测的误差界，并比较展开误差和最终预测分布。第三个问题是把博弈辨识中完整的梯度向量换成有限轨迹，确定在稀疏观测下哪些策略仍可唯一评价。
