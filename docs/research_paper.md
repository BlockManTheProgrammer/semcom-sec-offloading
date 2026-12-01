# 面向语义通信的卫星边缘网络卸载算法研究

**摘要**：随着第六代移动通信（6G）星地一体化网络（STIN）的演进，低轨（LEO）卫星边缘计算（SEC）为偏远地区、海洋及应急场景下的智能任务处理提供了泛在算力支撑。然而，星地无线链路带宽受限、高动态雨衰以及星上算力与终端能耗瓶颈，严重制约了传统比特级计算卸载的效率。语义通信（Semantic Communication, SemCom）以“传输任务相关语义而非原始比特”为核心，为突破星地带宽瓶颈提供了全新范式。本文面向语义通信与低轨卫星边缘计算深度融合场景，构建了包含 Ka 频段动态星地信道、无悬崖效应语义保真度曲线及终端语义编码开销的端-星协同计算卸载模型；提出了一种**语义感知联合卸载与资源分配算法（Semantic-Aware Joint Offloading and Resource Allocation, SA-JORA）**，通过交替优化联合求解离散卸载模式与多星接入关联、信噪比（SNR）自适应语义压缩比以及基于 KKT 条件的上行带宽与星上算力分配。蒙特卡洛仿真实验表明：在默认场景（$K=12$ 用户、3 颗 550 km 低轨卫星、单星 20 MHz 带宽）下，SA-JORA 相比传统优化比特卸载（Bit-SEC Opt）**降低综合加权代价 53.0%**、**减少上行数据量 83.5%**、**节省上行带宽占用 66.4%**、**降低任务时延 32.2%**，且在极窄带宽（5 MHz）与 4 倍恶劣雨衰条件下仍保持最高的任务完成成功率（分别达 76.1% 与 67.8%）。

**关键词**：语义通信；低轨卫星边缘计算；计算卸载；资源分配；交替优化；带宽与能耗优化

---

## 1. 引言

低轨（Low Earth Orbit, LEO）卫星网络因覆盖广、传播时延远低于高轨卫星，正与移动边缘计算（MEC）深度融合形成**卫星边缘计算（Satellite Edge Computing, SEC）**架构。在遥感图像识别、无人机巡检、应急救灾感知等典型智能任务场景中，地面终端本地算力与电池容量受限，往往需要将计算密集型任务卸载至过顶 LEO 卫星的星载边缘服务器处理。

然而，传统面向“比特精确重构”的香农通信范式在卫星边缘计算中面临三大核心瓶颈：
1. **星地链路带宽稀缺**：海量原始感知数据（如高分辨率图像、视频帧）直接上行传输极易导致星地信道拥塞，传输时延与发射能耗剧增。
2. **恶劣信道下的“悬崖效应”**：Ka 频段星地链路易受低仰角与降雨衰减影响，传统信道编码在低信噪比（SNR）下误码率骤升，导致卸载任务失败。
3. **语义编码与资源分配强耦合**：在引入语义通信（SemCom）后，终端需付出额外的本地语义特征提取开销，而语义压缩比 $\rho$ 直接耦合了传输数据量、星地信道 SNR 与最终任务语义保真度（精度）$\Xi$，需要与卸载模式、带宽及星上算力进行联合优化。

针对上述问题，Zheng 等人在 *IEEE JSAC*（2024）[1] 中率先探索了星载边缘云中结合语义通信与分割学习的计算卸载框架；刘传宏等人在《通信学报》（2022）[2] 中系统奠定了面向智能任务的语义通信理论体系。在此基础上，本文进一步聚焦**多用户、多 LEO 卫星动态竞争场景下的带宽-能耗-时延-保真度多目标联合卸载优化**，主要贡献如下：
- **建立端-星语义计算卸载统一模型**：综合考虑 LEO 星地几何斜距、自由空间损耗与动态雨衰、终端语义编码计算开销、星上语义推理加速比，以及反映 DeepJSCC 无悬崖效应的解析语义保真度模型 $\Xi(\rho, \gamma)$。
- **设计 SA-JORA 联合优化算法**：针对混合整数非线性规划（MINLP）问题，将其解耦为（i）基于 KKT 条件的星上算力 DVFS 与上行带宽最优分配、（ii）面向保真度约束的闭式 SNR 自适应语义压缩比求解、（iii）基于瓶颈优先最佳响应的离散卸载模式与多星关联更新，实现快速收敛。
- **构建可复现仿真平台与多维验证**：实现包含 4 类基准算法的完整 Python 仿真工程，从收敛性、用户规模扩展性、带宽敏感性与雨衰鲁棒性四个维度验证所提算法的有效性。

---

## 2. 系统模型与问题建模

### 2.1 网络架构与任务模型

考虑一个由 $M$ 颗过顶 LEO 卫星（轨道高度 $H=550\text{ km}$，集合 $\mathcal{M}=\{1,\dots,M\}$）与 $K$ 个地面智能终端（集合 $\mathcal{K}=\{1,\dots,K\}$）组成的卫星边缘计算网络。每颗卫星 $m$ 拥有总上行可用带宽 $B_m^{\max}$ 和星载边缘计算频率 $F_m^{\max}$。每个终端 $k$ 在当前时隙产生一个智能计算任务 $\mathcal{T}_k = (D_k, C_k, T_k^{\max}, c_k)$，其中 $D_k$ 为原始数据量（bits），$C_k$ 为比特级计算密度（cycles/bit），$T_k^{\max}$ 为最大可容忍时延截止时间（s），$c_k$ 为任务语义复杂度因子。

每个终端 $k$ 可选择三种计算卸载模式之一 $a_k \in \{0, 1, 2\}$：
- $a_k = 0$：**本地执行**（Local-Only），不消耗星地带宽；
- $a_k = 1$：**传统比特级卫星卸载**（Bit-SEC），直接上传原始比特流至卫星 $s_k \in \mathcal{M}$ 处理；
- $a_k = 2$：**语义级卫星卸载**（SemCom-SEC），终端先执行语义编码器将原始数据压缩为占比 $\rho_k \in [\rho_{\min}, \rho_{\max}]$ 的紧凑语义特征，再经星地信道上传至卫星 $s_k$ 完成语义解码与智能任务推理。

### 2.2 Ka 频段 LEO 星地信道模型

给定卫星轨道高度 $H$、地球半径 $R_E=6371\text{ km}$ 及终端 $k$ 至卫星 $m$ 的仰角 $\theta_{k,m}$，星地斜距 $d_{k,m}$ 为：
$$d_{k,m} = \sqrt{(R_E \sin \theta_{k,m})^2 + 2 R_E H + H^2} - R_E \sin \theta_{k,m}$$

单向传播时延为 $t_{k,m}^{\text{prop}} = d_{k,m} / c_0$（$c_0 = 3\times 10^8\text{ m/s}$）。考虑自由空间路径损耗 $\text{FSPL}_{k,m}$、雨衰 $A_{k,m}^{\text{rain}}$ 及收发天线增益 $G_{\text{tx}}, G_{\text{rx}}$，线性信道增益 $|h_{k,m}|^2$ 与接收信噪比 $\gamma_{k,m}$ 为：
$$\gamma_{k,m} = \frac{P_k |h_{k,m}|^2}{N_0 \cdot F_{\text{nf}} \cdot B_{k,m}}, \quad R_{k,m} = B_{k,m} \log_2(1 + \gamma_{k,m})$$
其中 $P_k$ 为终端发射功率，$B_{k,m}$ 为分配给终端 $k$ 的上行带宽，$N_0$ 为热噪声功率谱密度，$F_{\text{nf}}$ 为接收机噪声系数。

### 2.3 面向任务的语义保真度模型

借鉴 Xie 等人 [5] 与 Zheng 等人 [1] 对深度联合信源信道编码（DeepJSCC）的实验特性，语义通信在压缩率 $\rho_k$ 与接收信噪比 $\gamma_{k,m}^{\text{dB}}$ 下的任务推理保真度 $\Xi_k$ 呈现“高压缩边际递减 + 低信噪比无悬崖平滑退化”的双重特征：
$$\Xi_k(\rho_k, \gamma_{k,m}^{\text{dB}}) = \Xi_{\max} \left(1 - e^{-\frac{\alpha \rho_k}{c_k}}\right) \cdot \frac{1}{1 + e^{-\beta(\gamma_{k,m}^{\text{dB}} - \gamma_0)}}$$
相比之下，传统比特级传输在信噪比低于门限（如 $3\text{ dB}$）时发生急剧的解码悬崖退化（见图 1(a)）。

### 2.4 时延与能耗计算模型

1. **本地执行（$a_k = 0$）**：
   $$T_k^{\text{loc}} = \frac{D_k C_k}{f_k^{\text{loc}}}, \quad E_k^{\text{loc}} = \kappa_l (f_k^{\text{loc}})^2 D_k C_k$$

2. **传统比特级卫星卸载（$a_k = 1$）**：
   $$T_k^{\text{bit}} = \frac{D_k}{R_{k,s_k}} + 2 t_{k,s_k}^{\text{prop}} + \frac{D_k C_k}{f_{k,s_k}}, \quad E_k^{\text{bit}} = P_k \frac{D_k}{R_{k,s_k}} + \eta_s \kappa_s f_{k,s_k}^2 D_k C_k$$

3. **语义级卫星卸载（$a_k = 2$）**：
   终端执行轻量级语义提取器产生编码开销 $C_k^{\text{enc}} = C_{\text{base}} + c_{\text{enc}} D_k$，上传数据量缩减为 $\rho_k D_k$，卫星端直接基于语义特征执行任务推理，计算量缩减为 $\mu_{\text{sem}} D_k C_k$（$\mu_{\text{sem}} = 0.55$）：
   $$T_k^{\text{sem}} = \frac{C_k^{\text{enc}}}{f_k^{\text{loc}}} + \frac{\rho_k D_k}{R_{k,s_k}} + 2 t_{k,s_k}^{\text{prop}} + \frac{\mu_{\text{sem}} D_k C_k}{f_{k,s_k}}$$
   $$E_k^{\text{sem}} = \kappa_l (f_k^{\text{loc}})^2 C_k^{\text{enc}} + P_k \frac{\rho_k D_k}{R_{k,s_k}} + \eta_s \kappa_s f_{k,s_k}^2 (\mu_{\text{sem}} D_k C_k)$$

### 2.5 多目标优化问题构建

以最小化全网加权时延、能耗、带宽占用及 QoS/保真度违约惩罚为目标，构建如下混合整数非线性规划（MINLP）问题 $\mathcal{P}_1$：
$$\min_{\mathbf{a}, \mathbf{s}, \boldsymbol{\rho}, \mathbf{B}, \mathbf{f}} \quad \sum_{k=1}^{K} \left( w_T \frac{T_k}{T_{\text{ref}}} + w_E \frac{E_k}{E_{\text{ref}}} + w_B \frac{B_k}{B_{\text{ref}}} + \lambda_T \left[\frac{T_k - T_k^{\max}}{T_k^{\max}}\right]^+ + \lambda_\Xi \left[\frac{\Xi_{\min} - \Xi_k}{\Xi_{\min}}\right]^+ \right)$$
$$\text{s.t.} \quad \sum_{k \in \mathcal{U}_m} B_{k,m} \le B_m^{\max}, \quad \sum_{k \in \mathcal{U}_m} f_{k,m} \le F_m^{\max}, \quad \forall m \in \mathcal{M}$$
$$\rho_{\min} \le \rho_k \le \rho_{\max}, \quad a_k \in \{0, 1, 2\}, \quad s_k \in \mathcal{M}, \quad \forall k \in \mathcal{K}$$

---

## 3. SA-JORA 算法设计

由于 $\mathcal{P}_1$ 同时包含离散变量 $(\mathbf{a}, \mathbf{s})$ 与强耦合连续变量 $(\boldsymbol{\rho}, \mathbf{B}, \mathbf{f})$，属于 NP-hard 问题。本文提出**语义感知联合卸载与资源分配算法（SA-JORA）**，采用交替优化框架将其分解为三个低复杂度子问题迭代求解：

1. **子问题一：基于 KKT 条件的星上算力与带宽最优分配（固定 $\mathbf{a}, \mathbf{s}, \boldsymbol{\rho}$）**
   - **星上算力分配**：利用柯西-施瓦茨不等式与 KKT 条件，星上算力按任务计算量与截止时间紧迫度开方比例分配 $f_{k,m} \propto \sqrt{W_k \cdot u_k}$，并结合星载处理器的能量-时延平衡最优频率 $f_{\text{opt}} = \left(\frac{w_T / T_{\text{ref}}}{2 \eta_s w_E \kappa_s / E_{\text{ref}}}\right)^{1/3}$ 进行 DVFS 限幅，避免无效高频能耗。
   - **上行带宽分配**：对每个卫星 $m$ 上的卸载用户，平衡传输时延/发射能耗边际收益与带宽成本 $w_B$，推导无约束最优带宽 $B_k^* = \sqrt{\frac{\alpha_k D_k^{\text{tx}}}{\text{SE}_k \cdot \beta_B}}$，并在总带宽不足时投影至单纯形 $\sum_{k \in \mathcal{U}_m} B_{k,m} \le B_m^{\max}$。

2. **子问题二：闭式 SNR 自适应语义压缩比求解（固定 $\mathbf{a}, \mathbf{s}, \mathbf{B}$）**
   在满足语义保真度底线 $\Xi_k(\rho_k, \gamma_{k,s_k}^{\text{dB}}) \ge \Xi_{\min} + \delta$ 的前提下，最小化传输量 $\rho_k D_k$。对保真度函数求逆可得闭式最优解：
   $$\rho_k^* = \text{clip}\left( -\frac{c_k}{\alpha} \ln\left(1 - \frac{\Xi_{\min} + \delta}{\Xi_{\max} \cdot \sigma(\gamma_{k,s_k}^{\text{dB}})}\right),\ \rho_{\min},\ \rho_{\max} \right)$$
   当星地信道优良时，自动采用更激进的压缩比以极致节省带宽；当遭遇雨衰导致 SNR 下降时，自动放宽 $\rho_k^*$ 以补偿信道噪声、守住任务精度底线。

3. **子问题三：瓶颈优先最佳响应离散卸载与多星关联更新**
   按当前单用户综合代价降序排列（优先化解瓶颈用户），依次评估本地执行、传统比特卸载及各候选 LEO 卫星的语义卸载收益，协同触发内部连续资源重算，单调降低全局目标函数直至收敛。

**复杂度分析**：设外层交替优化迭代次数为 $I_{\max}$（实验表明 2~3 次即收敛），每次迭代内星上 KKT 资源分配与闭式 $\rho_k^*$ 更新复杂度为 $O(K)$，离散最佳响应扫描复杂度为 $O(K M)$，故总体复杂度为 $O(I_{\max} K^2 M)$，可在毫秒级完成单时隙调度，满足低轨卫星动态拓扑的在线实时性要求。

---

## 4. 仿真实验与结果分析

### 4.1 实验参数与对比基准

仿真基于自研 Python 平台 [semcom-sec-offloading](../README.md) 实现，关键参数设置如下：LEO 卫星数 $M=3$、轨道高度 $H=550\text{ km}$、Ka 频段载波 $20\text{ GHz}$、单星上行带宽 $B_m^{\max}=20\text{ MHz}$、单星算力 $12\text{ GHz}$；地面用户默认 $K=12$、原始任务量 $D_k \in [2, 8]\text{ Mbits}$、截止时间 $T_k^{\max} \in [0.8, 2.2]\text{ s}$、最低语义保真度 $\Xi_{\min}=0.85$；加权系数 $w_T=0.45, w_E=0.35, w_B=0.20$。每组数据均取 15 次蒙特卡洛随机信道与任务快照的均值。

对比 4 种基准方案：
- **Local-Only**：全部任务在地面终端本地执行；
- **Bit-SEC (Equal)**：传统比特级卫星卸载 + 均分带宽与星上算力；
- **Bit-SEC (Opt)**：传统比特级与本地混合卸载 + KKT 最优资源分配；
- **SemCom-SEC (Fixed)**：固定语义压缩比（$\rho=0.25$）的卫星语义卸载 + 均分资源；
- **SA-JORA (Proposed)**：本文提出的语义感知联合卸载与资源分配算法。

### 4.2 语义保真度特性与算法收敛性

![语义保真度曲线与SA-JORA收敛性](../figures/fig1_semantic_fidelity_and_convergence.png)

- 如图 1(a) 所示，传统比特通信在 SNR 低于 $3\text{ dB}$ 时出现剧烈“悬崖跌落”，而语义通信在低 SNR 区间仍保持平滑退化；当 $\rho \ge 0.25$ 且 $\text{SNR} \ge 3\text{ dB}$ 时即可稳定越过 $\Xi_{\min}=0.85$ 的任务精度红线。
- 如图 1(b) 所示，在不同用户规模（$K=9, 12, 18$）下，SA-JORA 均在 **1~2 次外层迭代内快速单调收敛**，证明了交替优化框架的高效性与稳定性。

### 4.3 默认场景综合性能对比（$K=12, B=20\text{ MHz}$）

![默认场景综合性能对比](../figures/fig5_default_scenario_comparison.png)

| 算法 | 平均时延 (s) | 平均能耗 (J) | 总带宽占用 (MHz) | 上行数据缩减 (%) | 任务成功率 (%) | 综合加权代价 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Local-Only** | 2.54 | 5.63 | 0.00 | 100.0% | 22.8% | 7.76 |
| **Bit-SEC (Equal)** | 1.64 | 2.63 | 58.67 | 0.0% | 45.0% | 3.94 |
| **Bit-SEC (Opt)** | 1.62 | 1.49 | 38.29 | 0.2% | 45.0% | 3.04 |
| **SemCom-SEC (Fixed)** | **1.08** | 1.95 | 58.67 | 75.0% | **74.4%** | 2.09 |
| **SA-JORA (Proposed)** | 1.10 | **1.32** | **12.88** | **83.5%** | 71.1% | **1.43** |

数据表明：SA-JORA 获得了**最低的综合加权代价（1.43）**与**最低的平均能耗（1.32 J）**。相比传统优化比特卸载（Bit-SEC Opt），SA-JORA 降低综合代价 **53.0%**、降低时延 **32.2%**、降低能耗 **11.0%**、节省上行带宽 **66.4%**，同时任务成功率从 45.0% 跃升至 71.1%。相比固定压缩比语义卸载（SemCom-SEC Fixed），SA-JORA 以仅 0.02 s 的微小时延代价，**节省了 78.0% 的星地带宽占用**（12.88 MHz vs. 58.67 MHz）与 **32.2% 的能耗**。

### 4.4 用户规模扩展性分析（$K \in [6, 21]$）

![不同用户规模下的性能对比](../figures/fig2_varying_users_performance.png)

如图 2 所示，随着接入地面终端数量从 6 增至 21：
- 传统比特卸载（Bit-SEC Equal/Opt）因原始数据量庞大，带宽迅速饱和至 51~60 MHz，时延攀升至 1.86~2.50 s，任务成功率骤降至 20.6%~24.4%。
- 当网络处于高负载拥塞状态（$K=21$）时，SA-JORA 仍保持 **最低时延（1.39 s）**、**最高成功率（58.1%）**与**最低加权代价（1.82）**，而总带宽仅消耗 **21.10 MHz**（不及 3 颗卫星总带宽 60 MHz 的 36%），展现出极佳的系统容量扩展潜力。

### 4.5 带宽受限与恶劣雨衰鲁棒性分析

![不同卫星带宽下的性能对比](../figures/fig3_varying_bandwidth_performance.png)

![不同雨衰强度下的鲁棒性对比](../figures/fig4_rain_attenuation_robustness.png)

- **极窄带宽场景（图 3，$B=5\text{ MHz}$）**：传统 Bit-SEC 方案成功率跌至 25.0%~32.2%，而 SA-JORA 凭借高达 83.6% 的语义数据压缩，将任务成功率维持在 **76.1%**（高于 SemCom-SEC Fixed 的 66.1%），综合代价（1.60）较 Bit-SEC Opt（4.10）降低 **61.0%**。
- **恶劣雨衰场景（图 4，4 倍雨衰）**：当星地链路遭受强降雨衰减时，传统比特方案综合代价飙升至 4.57~5.84，成功率跌破 30%；固定压缩比语义方案因无法补偿 SNR 下降，成功率跌至 55.0%。SA-JORA 通过自适应调高语义压缩比 $\rho_k^*$ 补偿信道劣化，在 4 倍雨衰下仍实现 **67.8% 的成功率**与 **1.83 的最低代价**，验证了算法在动态恶劣卫星环境下的强鲁棒性。

---

## 5. 结论与未来展望

本文针对语义通信赋能的低轨卫星边缘网络计算卸载问题，构建了涵盖 Ka 频段动态信道、语义保真度及端-星计算能耗的系统模型，并提出了低复杂度的 SA-JORA 联合优化算法。大量仿真结果表明，该算法在大幅削减星地传输量（>82%）和上行带宽占用（>66%）的同时，显著降低了系统时延与能耗，并在高负载、窄带宽和强雨衰场景下保持了优异的 QoS 保障能力。

未来研究可进一步向以下方向拓展：
1. **星间链路（ISL）多跳语义协同卸载**：结合多跳语义编码（如 Multihop-DeepSC）实现跨星算力负载均衡；
2. **时变轨道拓扑下的深度强化学习（DRL）长时优化**：引入 PPO/MADDPG 处理跨时隙任务队列稳定性与卫星切换（Handover）开销；
3. **真实深度学习任务端到端验证**：接入真实遥感目标检测/图像分类 DeepJSCC 模型替换解析保真度曲线，开展硬件在环（HIL）验证。

---

## 参考文献

[1] G. Zheng, Q. Ni, K. Navaie, H. Pervaiz, G. Min, and C. Zarakovitis, "Semantic Communication in Satellite-Borne Edge Cloud Network for Computation Offloading," *IEEE Journal on Selected Areas in Communications (JSAC)*, 2024, doi: 10.1109/jsac.2024.3365879.  
[2] 刘传宏, 郭彩丽, 杨洋, 等. 面向智能任务的语义通信：理论、技术和挑战[J]. *通信学报*, 2022, 43(06): 41-57.  
[3] H. Xie, Z. Qin, G. Y. Li, and B.-H. Juang, "Deep Learning Enabled Semantic Communication Systems," *IEEE Transactions on Signal Processing*, vol. 69, pp. 2663-2675, 2021.  
[4] Y. Cang et al., "Computational Offloading in Semantic-Aware Cloud-Edge-End Collaborative Networks," *arXiv preprint arXiv:2402.18183*, 2024.  
[5] Z. Lu et al., "PBR: An Efficient Rounding and Branch-and-Bound-Based Task Offloading Approach for Low Earth Orbit Satellite Edge Computing," *IEEE*, 2024.  
[6] 一种用于天基低轨卫星网络边缘计算的 GA-DDPG 卸载算法[J]. *工程科学学报*, 2022.  
[7] "DDPG-based Intelligent Computation Offloading and Resource Allocation for LEO Satellite Edge Computing Network," *China Communications*, 2025.  
