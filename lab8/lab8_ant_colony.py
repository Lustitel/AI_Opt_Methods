from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.data_loader import evaluate_uFLP, load_gap_a

# Параметры АМК и внутреннего АИМ
ALPHA_MIN = 0.005
BETA = 0.90
Q = 0.50
N_ANTS = 15
L_BEST = 5
MAX_ITER = 25
LAM = 0.5
EPS = 1e-3
SEED = 42
OPT_FACILITIES_632 = [10, 13, 38, 52, 63, 64, 67, 75, 82, 85, 87, 93]


def run_artificial_ant(m, C, T, alpha, lam=LAM, eps=EPS):
    """Внутренний алгоритм искусственного муравья (АИМ) для построения допустимого решения."""
    open_list = list(range(m))
    z = np.ones(m, dtype=int)
    F_old = evaluate_uFLP(z, C, T)

    while len(open_list) > 1:
        sub_T = T[open_list, :]
        # Для быстрого расчёта delta_f находим лучшую и вторую лучшую стоимость обслуживания каждого клиента
        part = np.partition(sub_T, 1, axis=0)
        best1 = part[0]
        best2 = part[1]
        min_pos = np.argmin(sub_T, axis=0)
        min_sum = float(np.sum(best1))
        fixed_sum = float(np.sum(C[open_list]))

        delta_f = np.full(m, -np.inf)
        for pos, i in enumerate(open_list):
            # При закрытии предприятия i переназначаются только клиенты, для которых оно было единственным лучшим
            affected = (min_pos == pos)
            if np.any(affected):
                if not np.all(np.isfinite(best2[affected])):
                    continue
                new_transport = min_sum + float(np.sum(best2[affected] - best1[affected]))
            else:
                new_transport = min_sum
            F_new = (fixed_sum - C[i]) + new_transport
            delta_f[i] = F_old - F_new

        W_r = [i for i in open_list if delta_f[i] > 0]
        if not W_r:
            break

        delta_f_max = max(delta_f[i] for i in W_r)
        V_r = [i for i in W_r if delta_f[i] > lam * delta_f_max]

        eta = np.zeros(m)
        for i in W_r:
            eta[i] = delta_f[i] if i in V_r else eps

        numerator = alpha * eta
        total = float(np.sum(numerator))
        if total <= 0:
            break

        P_r = numerator / total
        i_0 = int(np.random.choice(m, p=P_r))

        open_list.remove(i_0)
        z[i_0] = 0
        F_old = F_old - delta_f[i_0]

    # Финальная проверка через общую функцию оценки
    return z, evaluate_uFLP(z, C, T)


def main():
    t_start = time.perf_counter()
    np.random.seed(SEED)

    data_path = ROOT / "data" / "632GapA.txt"
    code, m, n, C, T = load_gap_a(data_path)
    fixed_cost = int(C[0])

    # Шаг 0: Инициализация
    alpha = np.full(m, 1.0 / m, dtype=float)
    f_best = float("inf")
    S_best = None
    best_iter = 0

    print("==========================================================================")
    print(f"ЛАБОРАТОРНАЯ РАБОТА 8. АЛГОРИТМ МУРАВЬИНОЙ КОЛОНИИ (ЗАДАЧА {code})")
    print("==========================================================================")
    print(f"Размерность: m = {m}, n = {n}, c_i = {fixed_cost}")
    print(
        f"Параметры АМК: alpha_1 = {alpha[0]:.4f}, alpha_min = {ALPHA_MIN}, beta = {BETA}, "
        f"q = {Q}, n_ants = {N_ANTS}, l_best = {L_BEST}, max_iter = {MAX_ITER}"
    )
    print(f"Параметры АИМ: lambda = {LAM}, eps = {EPS}, seed = {SEED}")
    print(f"Шаг 0: alpha_i^1 = {alpha[0]:.4f} (> alpha_min = {ALPHA_MIN}), f_best = inf\n")

    print(f"{'k':<3} | {'Откр.':<5} | {'f^k':<7} | {'f_best':<7} | {'Диапазон alpha^k':<20} | Статус")
    print("-" * 74)

    for k in range(1, MAX_ITER + 1):
        # 1.1) Строим n_ants допустимых решений с помощью АИМ
        solutions = []
        for _ in range(N_ANTS):
            z_ant, f_ant = run_artificial_ant(m, C, T, alpha)
            solutions.append((z_ant, f_ant))

        # 1.2) Выбираем l_best лучших решений и вычисляем частоты gamma_i^k
        solutions.sort(key=lambda item: item[1])
        best_l = solutions[:L_BEST]
        S_k, f_k = best_l[0]

        gamma = np.zeros(m, dtype=float)
        for z_sol, _ in best_l:
            gamma += z_sol
        gamma /= L_BEST

        # 1.3) Обновление уровней феромона по формуле из конспекта
        alpha_new = (ALPHA_MIN + (Q ** gamma) * (alpha - ALPHA_MIN)) / BETA

        # 1.4) При обновлении глобального рекорда для открытых предприятий задаётся alpha_min
        status = ""
        if f_k < f_best:
            f_best = f_k
            S_best = S_k.copy()
            best_iter = k
            alpha_new[S_k == 1] = ALPHA_MIN
            status = "[НОВЫЙ РЕКОРД]"

        alpha = np.maximum(alpha_new, ALPHA_MIN)

        open_k = int(np.sum(S_k))
        alpha_range = f"[{alpha.min():.4f}; {alpha.max():.4f}]"
        print(f"{k:<3} | {open_k:<5} | {f_k:<7.0f} | {f_best:<7.0f} | {alpha_range:<20} | {status}")

    elapsed = time.perf_counter() - t_start

    open_best = [i + 1 for i in range(m) if S_best[i] == 1]
    fixed_part = len(open_best) * fixed_cost
    trans_part = f_best - fixed_part

    z_opt = np.zeros(m, dtype=int)
    for idx in OPT_FACILITIES_632:
        z_opt[idx - 1] = 1
    f_opt = evaluate_uFLP(z_opt, C, T)
    abs_dev = f_best - f_opt
    rel_dev = abs_dev / f_opt * 100.0

    print("\n================ ИТОГОВАЯ СТАТИСТИКА ================")
    print(f"Время выполнения: {elapsed:.2f} с")
    print(f"F_best = {f_best:.0f} (найдено на итерации k = {best_iter})")
    print(f"Открытые предприятия ({len(open_best)} шт.): {open_best}")
    print(f"Структура затрат: размещение = {fixed_part}, обслуживание = {trans_part:.0f}, всего = {f_best:.0f}")
    print(f"Глобальный оптимум задачи {code}: F* = {f_opt:.0f} ({len(OPT_FACILITIES_632)} предпр.: {OPT_FACILITIES_632})")
    print(f"Абсолютное отклонение: +{abs_dev:.0f}")
    print(f"Относительное отклонение: +{rel_dev:.2f}%")


if __name__ == "__main__":
    main()
