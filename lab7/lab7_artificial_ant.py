import numpy as np

# Исходные данные (малая задача, m = 4, n = 3)
m = 4
n = 3
C = np.array([2.0, 7.0, 3.0, 9.0])
T = np.array([
    [5.0, 2.0, 4.0],
    [1.0, 3.0, 2.0],
    [4.0, 1.0, 4.0],
    [2.0, 5.0, 1.0]
])

# Параметры алгоритма искусственного муравья (АИМ)
alpha = np.full(m, 1.0 / m)  # alpha_i = 1 / 4 = 0.25
lam = 1.0
eps = 1e-3
n_runs = 40
F_OPT = 12.0


def calc_F(z_vec):
    """Вычисляет целевую функцию F для вектора открытых предприятий z."""
    open_indices = np.where(z_vec == 1)[0]
    if len(open_indices) == 0:
        return float("inf")
    fixed_cost = np.sum(C[open_indices])
    transport_cost = np.sum(np.min(T[open_indices, :], axis=0))
    return float(fixed_cost + transport_cost)


def run_artificial_ant():
    """Один запуск алгоритма искусственного муравья (Шаги 0 и 1)."""
    # Шаг 0
    I_s = set(range(m))
    z = np.ones(m, dtype=int)
    F_old = calc_F(z)

    # Шаг 1
    while len(I_s) > 1:
        delta_f = np.zeros(m)
        for i in I_s:
            z_temp = z.copy()
            z_temp[i] = 0
            F_new = calc_F(z_temp)
            delta_f[i] = F_old - F_new

        W_r = [i for i in sorted(I_s) if delta_f[i] > 0]
        if not W_r:
            break

        delta_f_max = max(delta_f[i] for i in W_r)
        V_r = [i for i in W_r if delta_f[i] > lam * delta_f_max]

        eta = np.zeros(m)
        for i in I_s:
            if i in V_r:
                eta[i] = delta_f[i]
            elif i in W_r:
                eta[i] = eps

        numerator = alpha * eta
        P_r = numerator / np.sum(numerator)
        i_0 = int(np.random.choice(m, p=P_r))

        I_s.remove(i_0)
        z[i_0] = 0
        F_old = calc_F(z)

    return [i + 1 for i in sorted(I_s)], tuple(int(v) for v in z), F_old


def print_step1_example():
    z = np.ones(m, dtype=int)
    F_0 = calc_F(z)
    delta_f = np.zeros(m)
    for i in range(m):
        z_temp = z.copy()
        z_temp[i] = 0
        delta_f[i] = F_0 - calc_F(z_temp)

    W_1 = [i + 1 for i in range(m) if delta_f[i] > 0]
    delta_f_max = max(delta_f)
    V_1 = [i + 1 for i in range(m) if delta_f[i] > 0 and delta_f[i] > lam * delta_f_max]

    eta = np.array([delta_f[i] if (i + 1) in V_1 else (eps if (i + 1) in W_1 else 0.0) for i in range(m)])
    P_1 = (alpha * eta) / np.sum(alpha * eta)

    print("=== Расчёт шага r = 1 (стартовое состояние z = (1, 1, 1, 1), F_0 = 24) ===")
    for i in range(m):
        print(f"  delta_f_{i + 1}^1 = {F_0:.0f} - {F_0 - delta_f[i]:.0f} = {delta_f[i]:.0f}")
    print(f"Множество W^1 = {W_1}")
    print(f"delta_f_max^1 = {delta_f_max:.0f}, порог lambda * delta_f_max^1 = {lam * delta_f_max:.0f}")
    print(f"Множество V^1(lambda = {lam}) = {V_1}")
    print(f"Привлекательность eta^1 = {[round(float(v), 4) for v in eta]}")
    print(f"Вероятности P^1 = {[round(float(v), 4) for v in P_1]}\n")


def main():
    np.random.seed(42)

    print("==========================================================================")
    print("ЛАБОРАТОРНАЯ РАБОТА 7. АЛГОРИТМ ИСКУССТВЕННОГО МУРАВЬЯ (m = 4, n = 3)")
    print("==========================================================================")
    print(f"Параметры: alpha_i = {alpha[0]:.2f}, lambda = {lam}, eps = {eps}, n_runs = {n_runs}, seed = 42\n")

    print_step1_example()

    results = []
    print(f"{'Прогон':<6} | {'Открыты':<8} | {'Вектор z':<14} | {'Итог F':<6}")
    print("-" * 44)
    for run in range(1, n_runs + 1):
        open_list, z_tuple, f_val = run_artificial_ant()
        results.append((open_list, z_tuple, f_val))
        print(f"{run:<6} | {str(open_list):<8} | {str(z_tuple):<14} | {f_val:<6.0f}")

    values = [r[2] for r in results]
    f_best = min(values)
    f_mean = float(np.mean(values))
    opt_hits = sum(1 for v in values if np.isclose(v, F_OPT))
    opt_pct = opt_hits / n_runs * 100.0
    delta_best = (f_best - F_OPT) / F_OPT * 100.0
    delta_mean = (f_mean - F_OPT) / F_OPT * 100.0

    freq = {}
    for open_list, z_tuple, f_val in results:
        key = (tuple(open_list), z_tuple, int(round(f_val)))
        freq[key] = freq.get(key, 0) + 1

    print("\n================ ИТОГОВАЯ СВОДКА ================")
    print(f"F_best = {f_best:.0f}")
    print(f"Попаданий в глобальный оптимум (F* = {F_OPT:.0f}): {opt_hits} / {n_runs} ({opt_pct:.2f}%)")
    print("Распределение уникальных итоговых конфигураций:")
    for (op_t, z_t, f_v), cnt in sorted(freq.items(), key=lambda x: (x[0][2], -x[1])):
        print(f"  откр. {list(op_t)}, z = {z_t}, F = {f_v}: {cnt} раз ({cnt / n_runs * 100:.2f}%)")
    print(f"F_mean = {f_mean:.2f}")
    print(f"delta_best = {delta_best:.2f}%")
    print(f"delta_mean = {delta_mean:.2f}%")


if __name__ == "__main__":
    main()
