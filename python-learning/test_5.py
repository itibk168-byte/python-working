
import numpy as np
import matplotlib.pyplot as plt

J = 1
gamma, Gamma, alpha, h = 0.6, 0.6, -0.5, 0.4

k = np.linspace(-np.pi, np.pi, 2001)
sin_k = np.sin(k)

energy_shift = 2 * Gamma * (1 - alpha) * sin_k
pairing_strength_sq = J**2 * gamma**2 + Gamma**2 * (alpha + 1)**2
half_splitting = 2 * np.sqrt(
    (J * np.cos(k) - h)**2 + pairing_strength_sq * sin_k**2
)

epsilon_plus = energy_shift + half_splitting
epsilon_minus = energy_shift - half_splitting

fig, ax = plt.subplots(figsize=(7, 4.2))

ax.plot(k, epsilon_plus, label=r"$\varepsilon_+(k)$", color="tab:blue")
ax.plot(k, epsilon_minus, label=r"$\varepsilon_-(k)$", color="tab:orange")
ax.axhline(0, color="0.55", linestyle="--", linewidth=0.8)

ax.set_xlim(-np.pi, np.pi)
ax.set_xticks(
    [-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi],
    [r"$-\pi$", r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$"],
)
ax.set_xlabel(r"$k$")
ax.set_ylabel(r"$\varepsilon(k)$")
ax.set_title(
    fr"$J={J:g},\ \gamma={gamma:g},\ \Gamma={Gamma:g},"
    fr"\ \alpha={alpha:g},\ h={h:g}$"
)
ax.legend(frameon=False)

fig.tight_layout()
plt.show()