# 面向语义通信的卫星边缘网络卸载算法研究：核心论文与开源代码整理

本文档围绕课题 **《面向语义通信的卫星边缘网络卸载算法研究》**，系统梳理了该交叉领域（语义通信 + 低轨卫星边缘计算 + 计算卸载与资源分配）的**必读核心论文**与**高质量开源代码仓库**，供开题综述、算法复现与实验基线构建参考。

---

## 一、 核心必读论文清单（按研究模块分类）

### 1. 课题核心主干文献（语义通信 × 卫星边缘计算卸载）

| 编号 | 论文信息 | 核心贡献与本课题关联度 |
| :--- | :--- | :--- |
| **[1]** | **G. Zheng**, Q. Ni, K. Navaie, H. Pervaiz, G. Min, and C. Zarakovitis, *"Semantic Communication in Satellite-Borne Edge Cloud Network for Computation Offloading,"* **IEEE Journal on Selected Areas in Communications (JSAC)**, 2024. DOI: [10.1109/jsac.2024.3365879](https://doi.org/10.1109/jsac.2024.3365879) | **核心基准文献**。提出将语义通信（SemCom）引入星载边缘云（SEC）计算卸载架构，结合模型剪枝与分割学习（Split Learning），显著降低星地链路传输开销并兼顾隐私保护，是本课题系统建模的直接出发点。 |
| **[2]** | **刘传宏, 郭彩丽, 杨洋, 等**, *《面向智能任务的语义通信：理论、技术和挑战》*, **通信学报**, 2022, 43(06): 41-57. | **中文权威综述**。系统阐述了面向智能任务的语义通信（Task-Oriented SemCom）信息论基础、语义提取/编解码架构、语义保真度度量以及在受限无线信道中的性能优势，奠定本课题理论框架。 |
| **[3]** | **星地一体化语义通信网络：探索与展望**, 中兴通讯技术 / 通信前沿综述 (2025). [PDF](https://www.zte.com.cn/content/dam/zte-site/res-www-zte-com-cn/mediares/magazine/publication/com_cn/article/202505/9.pdf) | 梳理了星地一体化语义通信在通信资源节约（节省约 40%+ 通信资源）、语义信息年龄（AoSI）、能耗优化与联邦/边缘学习融合方面的最新进展。 |
| **[4]** | Y. Cang et al., *"Computational Offloading in Semantic-Aware Cloud-Edge-End Collaborative Networks,"* **arXiv:2402.18183**, 2024. [arXiv](https://arxiv.org/html/2402.18183) | 研究端-边-云协同网络中基于 DNN 分割与语义通信的计算卸载联合优化，构建了语义压缩率与推理精度、通信时延之间的耦合关系模型。 |

### 2. 语义通信基础理论与经典编解码模型

| 编号 | 论文信息 | 核心贡献与本课题关联度 |
| :--- | :--- | :--- |
| **[5]** | **H. Xie**, Z. Qin, G. Y. Li, and B.-H. Juang, *"Deep Learning Enabled Semantic Communication Systems,"* **IEEE Transactions on Signal Processing (TSP)**, vol. 69, pp. 2663-2675, 2021. DOI: [10.1109/tsp.2021.3071210](https://doi.org/10.1109/tsp.2021.3071210) | **DeepSC 奠基之作**。首次基于 Transformer 构建端到端联合信源信道编码（JSCC）语义通信系统，验证了低信噪比（SNR）下语义通信无“悬崖效应”的平滑退化特性。本课题的语义保真度曲线 $\Xi(\rho, \gamma)$ 即源于此类特性建模。 |
| **[6]** | **H. Xie**, Z. Qin, G. Y. Li, and B.-H. Juang, *"Deep Learning based Semantic Communications: An Initial Investigation,"* **IEEE GLOBECOM**, 2020. DOI: [10.1109/globecom42002.2020.9322296](https://doi.org/10.1109/globecom42002.2020.9322296) | 语义通信早期实验与架构验证，适合用于综述中对比传统比特通信（香农范式）与语义通信（第二层次通信）的演进脉络。 |
| **[7]** | Z. Weng and Z. Qin, *"Semantic Communication Systems for Speech Transmission,"* **IEEE JSAC**, vol. 39, no. 8, pp. 2434-2444, 2021. | 提出面向语音任务的 DeepSC-S，展示多模态语义压缩在低带宽信道下的显著优势。 |

### 3. 低轨卫星边缘计算（LEO-SEC）卸载与资源分配

| 编号 | 论文信息 | 核心贡献与本课题关联度 |
| :--- | :--- | :--- |
| **[8]** | **张瑞鹏等**, *"Polynomial-Complexity Deadlock Avoidance Policy for Tasks Offloading in Satellite Edge Computing,"* **IEEE TAES**, 2023. | 针对卫星边缘计算多任务卸载的星间/星地协同调度与死锁避免，提供多项式复杂度卸载算法参考。 |
| **[9]** | Z. Lu et al., *"PBR: An Efficient Rounding and Branch-and-Bound-Based Task Offloading Approach for Low Earth Orbit Satellite Edge Computing,"* **IEEE**, 2023/2024. | 针对 LEO 卫星边缘计算的混合整数非线性规划（MINLP）卸载问题，提出舍入（Rounding）与分支定界求解框架，可与本课题的交替优化/KKT 方法作方法论对比。 |
| **[10]** | *"DDPG-based Intelligent Computation Offloading and Resource Allocation for LEO Satellite Edge Computing Network,"* **China Communications**, 2025. DOI: [10.23919/jcc.fa.2023-0337.202503](https://doi.org/10.23919/jcc.fa.2023-0337.202503) | 利用深度强化学习（DDPG）处理 LEO 卫星动态拓扑下的连续资源分配与计算卸载决策。 |
| **[11]** | *"一种用于天基低轨卫星网络边缘计算的 GA-DDPG 卸载算法,"* **工程科学学报**, 2022. [PDF](http://cje.ustb.edu.cn/cn/article/pdf/preview/10.13374/j.issn2095-9389.2022.11.30.002.pdf) | 结合遗传算法（GA）与 DDPG 解决低轨卫星高维动态卸载动作空间探索不足的问题，提供中文卫星边缘计算建模规范（星地斜距、传播时延、星上算力与能耗模型）。 |
| **[12]** | *"Joint Optimization of Computation Offloading and Resource Allocation for LEO Satellite Edge Computing Networks,"* **IEEE ICTC**, 2024. DOI: [10.1109/ictc61510.2024.10602189](https://doi.org/10.1109/ictc61510.2024.10602189) | 联合优化卸载决策、上行带宽与星上计算资源，优化时延与能耗加权代价。 |

---

## 二、 推荐开源代码项目整理（按功能分类）

由于“语义通信 + 卫星边缘卸载”属于前沿交叉方向，公开仓库通常拆分为 **语义通信编解码模块** 与 **卫星边缘计算卸载仿真框架** 两类。建议结合使用以下开源项目与本仓库提供的 `semcom-sec-offloading` 完整仿真工程：

### 1. 卫星边缘计算（SEC）任务卸载仿真代码

| 项目名称 | GitHub 链接 | 语言/框架 | 核心内容与复用建议 |
| :--- | :--- | :--- | :--- |
| **RA-SNC (LEO SEC Offloading)** | [luzhanyong/RA-SNC](https://github.com/luzhanyong/RA-SNC) | Python / 凸优化 | 论文 *PBR* 的官方代码，实现基于强负相关舍入与分支定界的低轨卫星边缘任务卸载。适合复用其 MINLP 建模与基线对比逻辑。 |
| **TAES-2023-SEC-LB** | [ZhangRuiPeng94/TAES-2023-SEC-LB](https://github.com/ZhangRuiPeng94/TAES-2023-SEC-LB) | Python / 仿真 | IEEE TAES 2023 卫星边缘计算卸载与负载均衡代码，可参考其多星拓扑与任务队列建模。 |
| **Dynamic-Parallel-Task-Offloading** | [ahmadyousefhus-hue/Dynamic-Parallel-Task-Offloading-](https://github.com/ahmadyousefhus-hue/Dynamic-Parallel-Task-Offloading-) | MATLAB | 面向截止时间（Deadline-aware）的卫星边缘计算卸载仿真框架，内置 6 种对比算法（LODPO、Local/Edge、Binary、DQN、Lyapunov-Greedy、GA），适合做实验对比参考。 |
| **CPA-HPPO-public** | [yiketuanzizizi/CPA-HPPO-public](https://github.com/yiketuanzizizi/CPA-HPPO-public) | Python / PyTorch | 卫星边缘计算中面向关键路径的层级 PPO（DRL）DAG 任务卸载公开示例，若后续扩展到深度强化学习求解器可直接借鉴。 |
| **IsoLink** | [fatiZaoui/IsoLink](https://github.com/fatiZaoui/IsoLink) | Python | 面向卫星边缘计算的任务分类与上下文感知卸载决策算法。 |
| **mec-research-wiki** | [EnosElinsa/mec-research-wiki](https://github.com/EnosElinsa/mec-research-wiki) | Markdown / Wiki | 移动与卫星边缘计算（MEC/SEC）系统模型卡片知识库，汇总了 UAV/卫星卸载、资源分配的标准公式模板。 |

### 2. 语义通信（DeepSC / JSCC）编解码参考代码

| 项目名称 | GitHub 链接 | 语言/框架 | 核心内容与复用建议 |
| :--- | :--- | :--- | :--- |
| **DeepSC (PyTorch 复现)** | [Dennis-Huangm/Duplicate-of-DeepSC](https://github.com/Dennis-Huangm/Duplicate-of-DeepSC) | Python / PyTorch | 经典论文 Xie et al. (IEEE TSP 2021) 的 PyTorch 复现，可实测不同压缩比与 SNR 下的真实语义相似度曲线，用于标定仿真中的 $\Xi(\rho, \gamma)$ 参数。 |
| **DeepSC-S** | [Zhenzi-Weng/DeepSC-S](https://github.com/Zhenzi-Weng/DeepSC-S) | Python / PyTorch | 语音语义通信官方仓库（⭐126），代码结构清晰，包含完整的语义编码器、无线信道层（AWGN/Rayleigh）和语义解码器。 |
| **Multihop-DeepSC** | [ZJU-IICNS-AICOMM/Multihop-DeepSC](https://github.com/ZJU-IICNS-AICOMM/Multihop-DeepSC) | Python / PyTorch | 浙江大学团队开源的多跳语义通信 JSCC 实现，特别适合扩展到**星间多跳（ISL）语义转发**场景。 |
| **DeepSC-RI** | [ndpage/DeepSC-RI](https://github.com/ndpage/DeepSC-RI) | Python / PyTorch | 面向图像传输的鲁棒语义通信系统，适合遥感图像星地卸载场景的端到端语义特征提取实验。 |
| **GESCO (Generative SemCom)** | [ispamm/GESCO](https://github.com/ispamm/gesco) | Python / PyTorch | 基于扩散模型的生成式语义通信官方仓库，代表下一代极低码率语义压缩前沿方向。 |

---

## 三、 本项目自研仿真代码定位

上述开源项目大多仅覆盖单一侧面（仅做比特级卫星卸载，或仅做地面单链路语义编解码）。本课题配套实现的 **[semcom-sec-offloading](../README.md)** 工程将两者深度耦合：
1. **物理层与语义层统一建模**：集成 Ka 频段 LEO 星地斜距/自由空间损耗/雨衰信道模型 + 无悬崖效应的语义保真度函数 $\Xi(\rho, \gamma)$ + 终端语义编码算力与能耗开销模型。
2. **提出 SA-JORA 联合优化算法**：联合优化离散卸载模式（本地 / 传统比特星载卸载 / 语义星载卸载）、多星接入关联、SNR 自适应语义压缩比 $\rho_k^*$、基于 KKT 条件的上行带宽 $B_{k,m}$ 与星上算力 $f_{k,m}$ 分配。
3. **完整实验闭环**：一键运行 4 组蒙特卡洛仿真实验（收敛性、用户规模扩展性、带宽敏感性、雨衰鲁棒性），自动输出结构化 CSV/JSON 数据与 5 张论文级对比图表。
