"""比较六组参数的原始 QFI 最优波矢和费米点预测。"""

import argparse
import csv
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from Fab_raw import form_factors, ground_state_correlations


J = 1.0
GAMMA_XY = 0.6
GAMMA = 0.6
PARAMETER_POINTS = (
    ("(-0.5, 0.4)", -0.5, 0.4),
    ("(-0.5, 1.1)", -0.5, 1.1),
    ("(-0.75, 0.4)", -0.75, 0.4),
    ("(-0.75, 1.1)", -0.75, 1.1),
    ("(-1, 0.4)", -1.0, 0.4),
    ("(-1, 1.1)", -1.0, 1.1),
)
TABLE_HEADER = ("point (alpha, h)", "q_num", "q_star", "abs_difference")


def maximum_qfi(Cab, q):
    """返回每个 q 的原始 QFI 矩阵最大特征值。"""
    matrices = form_factors(Cab, q).T.reshape(-1, 3, 3)
    matrices = 0.5 * (matrices + matrices.swapaxes(1, 2).conj())
    return np.linalg.eigvalsh(matrices)[:, -1]


def numerical_peak(Cab, q_grid):
    """先扫描 [0, pi]，再细化网格上的局部峰并比较两个端点。"""
    values = maximum_qfi(Cab, q_grid)
    best_index = int(values.argmax())
    best_q = float(q_grid[best_index])
    best_value = float(values[best_index])
    left, middle, right = values[:-2], values[1:-1], values[2:]
    peaks = np.flatnonzero(
        (middle >= left) & (middle >= right) & ((middle > left) | (middle > right))
    ) + 1

    for index in peaks:
        result = minimize_scalar(
            lambda q: -maximum_qfi(Cab, q)[0],
            bounds=(q_grid[index - 1], q_grid[index + 1]),
            method="bounded",
            options={"xatol": 1e-12},
        )
        if result.success and -result.fun > best_value:
            best_q = float(result.x)
            best_value = float(-result.fun)
    return best_q


def fermi_points(J, gamma, Gamma, alpha, h):
    """求本表参数下带符号能谱的零点，保留重合的两个费米端点。"""
    # 对本表的 h >= 0、Gamma(1-alpha) > 0，零点取在 [-pi, 0]。
    anisotropy_term = (J * gamma) ** 2
    gamma_term = 4 * alpha * Gamma**2
    radicand = -anisotropy_term - gamma_term
    tolerance = 1e-12 * max(J**2, anisotropy_term, abs(gamma_term))
    if radicand < -tolerance:
        # h=J 处可有单个闭合点，但没有参与预测的费米端点对。
        return (0.0,) if math.isclose(h, J, rel_tol=1e-12) else ()

    slope = math.sqrt(radicand) if radicand > tolerance else 0.0
    radius = math.hypot(J, slope)
    ratio = h / radius
    if ratio > 1.0 + 1e-12:
        return ()

    delta = math.atan2(slope, J)
    theta = 0.0 if abs(ratio - 1.0) <= 1e-12 else math.acos(ratio)
    return -theta - delta, -abs(theta - delta)


def predicted_peak(J, h, roots):
    """由 K_L、K_R 计算预测值，h=J 时取有实数端点一侧的连续极限。"""
    if len(roots) != 2:
        return None
    left, right = roots
    if abs(h) <= J:
        return math.pi - (right - left) / 2
    return math.pi - abs(left + right) / 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--N", type=int, default=100, help="有限链的格点数")
    parser.add_argument(
        "--output-dir", type=Path, default=Path(__file__).resolve().parent,
        help="CSV 保存目录，默认为脚本所在目录",
    )
    args = parser.parse_args()
    if args.N < 2 or args.N % 2:
        parser.error("--N 必须是正偶数。")

    q_grid = np.linspace(0.0, np.pi, max(8001, 80 * args.N + 1))
    rows = []
    for name, alpha, h in PARAMETER_POINTS:
        Cab = ground_state_correlations(J, GAMMA_XY, GAMMA, alpha, h, args.N)
        q_num = numerical_peak(Cab, q_grid)
        roots = fermi_points(J, GAMMA_XY, GAMMA, alpha, h)
        q_star = predicted_peak(J, h, roots)
        if q_star is None:
            rows.append((name, f"{q_num:.10f}", "N/A", "N/A"))
        else:
            rows.append((name, f"{q_num:.10f}", f"{q_star:.10f}", f"{abs(q_num - q_star):.10f}"))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "q_star_table.csv"
    with output_path.open("w", encoding="utf-8-sig", newline="") as table:
        writer = csv.writer(table)
        writer.writerow(TABLE_HEADER)
        writer.writerows(rows)

    print(f"{TABLE_HEADER[0]:<21} {TABLE_HEADER[1]:>14} {TABLE_HEADER[2]:>14} {TABLE_HEADER[3]:>16}")
    for name, q_num, q_star, error in rows:
        print(f"{name:<21} {q_num:>14} {q_star:>14} {error:>16}")
    print(f"已保存表格：{output_path}")


if __name__ == "__main__":
    main()
