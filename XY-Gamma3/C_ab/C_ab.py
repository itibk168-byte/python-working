"""这是一个计算C_ab(r)的文件"""

import  argparse
import numpy as np

def f_k(J,gamma,Gamma,alpha,h,N):
    """
    输入模型参数和粒子数，返回宇称空间，宇称是否修正，基态能量，k的取值，能谱，准粒子的占据分布,Bogoliubov准粒子的占据数量
    pair = 1对应奇宇称空间，pair=0对应偶宇称空间
    :param J:
    :param gamma:
    :param Gamma:
    :param alpha:
    :param h:
    :param N:
    :return:
    """
    if N % 2 == 1:
        raise ValueError("N must be even.")


    # 定义奇宇称和偶宇称的动量取值
    k_e = 2 * np.pi * np.linspace(-(N-1)/2,(N-1)/2,N) / N
    k_o = 2 * np.pi * np.linspace(-(N-2)/2,N/2,N) / N

    # 定义能谱
    epsilon_ke = 2 * Gamma * (1 - alpha) * np.sin(k_e) + 2 * np.sqrt((J * np.cos(k_e) - h) ** 2 + (J ** 2 * gamma ** 2 + Gamma ** 2 * (alpha + 1) ** 2) * np.sin(k_e) ** 2)
    epsilon_ko = 2 * Gamma * (1 - alpha) * np.sin(k_o) + 2 * np.sqrt((J * np.cos(k_o) - h) ** 2 + (J ** 2 * gamma ** 2 + Gamma ** 2 * (alpha + 1) ** 2) * np.sin(k_o) ** 2)

    # 偶宇称的基态能量
    E0_ke = np.sum(epsilon_ke) / 2
    for i in k_e:
        j = np.argmin(np.abs(k_e - i))
        if epsilon_ke[j] < 0:
            E0_ke += epsilon_ke[j]
    count_ke = np.count_nonzero(epsilon_ke < 0)
    f_ke = np.where(epsilon_ke < 0,1,0)
    flag = False
    if count_ke % 2 == 1:
        flag = True
        idx_ke = np.argmin(np.abs(epsilon_ke))
        f_ke[idx_ke] = 1 - f_ke[idx_ke]
        E0_ke += 2 * np.abs(epsilon_ke[idx_ke])
        if epsilon_ke[idx_ke] < 0:
            count_ke -= 1
        else:
            count_ke += 1

    # 奇宇称的基态能量
    E0_ko = np.sum(epsilon_ko) / 2
    for i in k_o:
        j = np.argmin(np.abs(k_e - i))
        if epsilon_ko[j] < 0:
            E0_ko += epsilon_ko[j]
    count_ko = np.count_nonzero(epsilon_ko < 0)
    f_ko = np.where(epsilon_ke < 0, 1, 0)
    flag = False
    if count_ko % 2 == 0:
        flag = True
        idx_ko = np.argmin(np.abs(epsilon_ko))
        f_ko[idx_ko] = 1 - f_ko[idx_ko]
        E0_ko += 2 * np.abs(epsilon_ke[idx_ko])
        if epsilon_ko[idx_ko] < 0:
            count_ko -= 1
        else:
            count_ko += 1

    # 寻找真正的基态能量以及对应的宇称空间
    if E0_ke < E0_ko:
        E0 = E0_ke
        k = k_e
        epsilon = epsilon_ke
        count = count_ke
        pair = "even"
        f = f_ke
    else:
        E0 = E0_ko
        k = k_o
        epsilon = epsilon_ko
        count = count_ko
        pair = "odd"
        f = f_ko
    return pair, flag, E0, k, epsilon, f, count





def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=0.6)
    parser.add_argument("--Gamma", type=float, default=0.6)
    parser.add_argument("--alpha", type=float, default=-0.5)
    parser.add_argument("--h", type=float, default=0.4)
    parser.add_argument("--N", type=int, default=8)
    args = parser.parse_args()
    pair,flag,E0,k,epsilon,f, count = f_k(args.J,args.gamma,args.Gamma,args.alpha,args.h,args.N)
    print(pair,flag,E0,k,epsilon,f,count)



if __name__ == "__main__":
    main()