# XY–Gamma 链数值计算

使用 Python、NumPy、SciPy、Matplotlib。安装 Numba 可加快大尺寸扫描。

在项目根目录运行：

```text
python C_ab/correlations.py
python F_ab/qfim.py
python phase/phase.py
python entanglement/entanglement.py --qstar-comparison
```

`phase/phase.py --plot-only` 使用现有 NPZ 归档重画图件。其他参数见各脚本的 `--help`。
`xy_gamma_core.py` 供四个入口共用。`entanglement/qstar_analysis.py` 由纠缠入口调用。

| 目录 | 结果 |
| --- | --- |
| C_ab | 九个连通自旋关联、距离数据 |
| F_ab | $q=0$、$q_\star(h)$、$q=\pi$ 三套归一化 QFIM，同一波矢的原始矩阵也保存在 CSV |
| phase | $N=256$ 的谱宽归一化相图、相内和相界尺寸标度、参数截线、各点拟合指数 |
| entanglement | 逐波矢的加权纠缠深度判据、认证比例、最优波矢与费米点的对照 |

生成元总谱宽固定为 $N$。数值搜索遍历周期余弦波矢 $q=2\pi m/N$，$m=0,\ldots,N/2$。这与旧脚本中的连续波矢搜索不同。
纠缠表的 `depth_lower_bound` 为整数下界 $D_{\rm cert}$，`depth_fraction` 为 $D_{\rm cert}/N$。
若最大被排除的 $k$-可制备阈值是 $k_{\max}$，则 $D_{\rm cert}=k_{\max}+1$。
可用 `--input` 重新读入完整的逐波矢归一化谱 CSV 来计算纠缠下界。

`phase/figures` 中的 `model_phase_source.png` 和 `epsilon_source.png` 是作者提供的两张原图，其余图由脚本生成。定量输出由 CSV 或 NPZ 提供。
