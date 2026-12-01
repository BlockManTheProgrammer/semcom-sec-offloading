# 面向语义通信的卫星边缘网络卸载算法研究 (SemCom-SEC Offloading)

本项目围绕课题 **《面向语义通信的卫星边缘网络卸载算法研究》** 构建了一套完整的**可运行仿真代码工程**、**研究论文正文**与**核心参考文献/开源代码整理指南**。

## 目录结构

```text
semcom-sec-offloading/
├── README.md                                  # 项目说明与快速上手指南
├── requirements.txt                           # Python 依赖（numpy, pandas, Pillow）
├── src/
│   ├── __init__.py
│   ├── config.py                              # LEO卫星、终端、语义任务与优化权重参数配置
│   ├── channel_semantic.py                    # Ka频段星地斜距/雨衰信道模型 & 语义保真度评估环境
│   ├── algorithms.py                          # SA-JORA(所提算法) + 4种对比基准算法实现
│   ├── run_experiments.py                     # 4组蒙特卡洛仿真实验主脚本
│   └── plot_results.py                        # 论文级高分辨率图表生成脚本（纯 Pillow + NumPy）
├── results/
│   ├── experiment_results.json                # 完整蒙特卡洛实验原始统计数据
│   └── summary_default_K12_B20.csv            # 默认场景（K=12, B=20MHz）核心指标汇总表
├── figures/
│   ├── fig1_semantic_fidelity_and_convergence.png  # 语义保真度-SNR曲线 & SA-JORA收敛性
│   ├── fig2_varying_users_performance.png          # 用户规模扩展性（时延/能耗/带宽/成功率）
│   ├── fig3_varying_bandwidth_performance.png      # 单星带宽敏感性分析
│   ├── fig4_rain_attenuation_robustness.png        # 恶劣雨衰信道鲁棒性分析
│   └── fig5_default_scenario_comparison.png        # 默认场景柱状图综合对比
└── docs/
    ├── research_paper.md                      # 完整结构化研究论文（含公式、实验图表与参考文献）
    └── literature_and_code_guide.md           # 必读核心论文清单与推荐开源代码项目整理
```

## 核心算法简介

本项目提出 **SA-JORA（Semantic-Aware Joint Offloading and Resource Allocation）** 算法，针对低轨卫星边缘计算中的混合整数非线性规划（MINLP）卸载问题，交替优化：
1. **基于 KKT 条件的星上算力 DVFS 与上行带宽分配**；
2. **闭式 SNR 自适应语义压缩比 $\rho_k^*$**（在满足 $\Xi_k \ge \Xi_{\min}$ 下最大化带宽节约，并在雨衰时自动补偿）；
3. **瓶颈优先最佳响应离散卸载模式（Local / Bit-SEC / SemCom-SEC）与多星关联更新**。

## 快速运行

在 `semcom-sec-offloading/` 目录下执行：

```bash
# 1. 运行全部 4 组蒙特卡洛仿真实验（输出至 results/）
python -m src.run_experiments

# 2. 生成全部 5 张论文级对比图表（输出至 figures/）
python -m src.plot_results
```

## 核心实验结论摘要（默认场景：$K=12, M=3, B=20\text{ MHz}$）

- 相比传统优化比特级卸载 **Bit-SEC (Opt)**：综合加权代价降低 **53.0%**，平均时延降低 **32.2%**，平均能耗降低 **11.0%**，上行数据量缩减 **83.5%**，总上行带宽占用减少 **66.4%**，任务成功率由 **45.0%** 提升至 **71.1%**。
- 在 **5 MHz 极窄带宽** 与 **4 倍恶劣雨衰** 场景下，SA-JORA 仍保持全场景最低综合代价与最高任务成功率（76.1% / 67.8%）。

## ----------

- Powered by Gemini 4 Neon
- Total cost:2724498Toks-77% with 13m59s
