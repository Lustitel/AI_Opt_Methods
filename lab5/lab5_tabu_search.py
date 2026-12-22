from collections import deque
import random

import numpy as np

# Исходные данные (малая задача, m = 4, n = 3)
C = np.array([2, 7, 3, 9], dtype=int)
T = np.array([
    [5, 2, 4],
    [1, 3, 2],
    [4, 1, 4],
    [2, 5, 1]
], dtype=int)

# Параметры алгоритма поиска с запретами
SEED = 7
Z_0 = [1, 1, 0, 1]
P_INCLUDE = 0.5
L_MAX = 5
K_MAX = 15
K_NO_IMP = 6
F_OPT = 12
Z_OPT = [0, 0, 1, 0]


def calc_cost(Z, c, T_mat):
    """Вычисляет ЦФ с разбивкой (итог, размещение, обслуживание)."""
    open_list = [i for i, val in enumerate(Z) if val == 1]
    if not open_list:
        return float("inf"), 0, 0
    fixed = int(np.sum(c[open_list]))
    transport = int(np.sum(np.min(T_mat[open_list, :], axis=0)))
    return fixed + transport, fixed, transport


def get_probabilistic_neighborhood(Z, p):
    """Подшаг 1.1: случайная часть окрестности 1-flip с вероятностью p."""
    neighbors = []
    for i in range(len(Z)):
        if random.random() < p:
            neighbor = Z.copy()
            neighbor[i] = 1 - neighbor[i]
            neighbors.append(neighbor)
    return neighbors


def fmt_tabu(tabu_list):
    return "[" + ", ".join(str(list(x)) for x in tabu_list) + "]"


def tabu_search():
    random.seed(SEED)

    # Шаг 0: Инициализация
    Z_k = Z_0.copy()
    Z_b = Z_k.copy()
    f_k, _, _ = calc_cost(Z_k, C, T)
    f_b = f_k
    best_iter = 0

    tabu_list = deque([tuple(Z_k)], maxlen=L_MAX)
    k = 0
    no_improve = 0

    print("==========================================================================")
    print("ЛАБОРАТОРНАЯ РАБОТА 5. ПОИСК С ЗАПРЕТАМИ (МАЛАЯ ЗАДАЧА, m = 4, n = 3)")
    print("==========================================================================")
    print(f"Параметры: seed = {SEED}, p = {P_INCLUDE}, L_max = {L_MAX}, K_max = {K_MAX}, K_no_imp = {K_NO_IMP}")
    print(f"Стартовый вектор: Z_0 = {Z_0}, F(Z_0) = {f_k}")
    print(f"Шаг 0: Z_0 = {Z_k}, F(Z_0) = {f_k}, f^b = {f_b}, Tabu list = {fmt_tabu(tabu_list)}\n")

    print(f"{'k':<3} | {'Z_k':<13} | {'F(Z_k)':<6} | {'f^b':<4} | {'|N_p|':<5} | {'Статус действия':<28} | Tabu list")
    print("-" * 120)

    # Шаг 1: Основной цикл
    while k < K_MAX and no_improve < K_NO_IMP:
        # 1.1) Сформировать случайную окрестность N_p(Z_k)
        N_p = get_probabilistic_neighborhood(Z_k, P_INCLUDE)

        # 1.2) Фильтрация допустимых (sum >= 1) и незапрещённых кандидатов
        candidates = [
            z for z in N_p
            if sum(z) >= 1 and tuple(z) not in tabu_list
        ]

        if not N_p:
            Z_next = Z_k.copy()
            status = "остались (N_p пуста)"
        elif not candidates:
            Z_next = Z_k.copy()
            status = "остались (нет допустимых)"
        else:
            Z_next = min(candidates, key=lambda z: calc_cost(z, C, T)[0])
            status = "переход"

        f_next, _, _ = calc_cost(Z_next, C, T)

        # 1.3) Обновление рекорда
        if f_next < f_b:
            f_b = f_next
            Z_b = Z_next.copy()
            best_iter = k + 1
            no_improve = 0
            status += " [НОВЫЙ РЕКОРД]"
        else:
            no_improve += 1

        # 1.4) Обновление номера итерации и списка запретов
        k += 1
        Z_k = Z_next.copy()
        if tuple(Z_k) not in tabu_list:
            tabu_list.append(tuple(Z_k))

        print(
            f"{k:<3} | {str(Z_k):<13} | {f_next:<6} | {f_b:<4} | {len(N_p):<5} | "
            f"{status:<28} | {fmt_tabu(tabu_list)}"
        )

    if no_improve >= K_NO_IMP:
        stop_reason = f"достигнут лимит итераций без улучшения (no_improve = {no_improve} >= K_no_imp = {K_NO_IMP})"
    else:
        stop_reason = f"достигнут лимит общего числа итераций (k = {k} >= K_max = {K_MAX})"

    total_b, fixed_b, trans_b = calc_cost(Z_b, C, T)
    open_b = [i + 1 for i, v in enumerate(Z_b) if v == 1]

    print(f"\nПричина остановки: {stop_reason}")
    print("\n================ ИТОГ ПОИСКА С ЗАПРЕТАМИ ================")
    print(f"Лучший вектор: Z^b = {Z_b} (открыты пункты: {open_b})")
    print(f"Рекордное значение ЦФ: f^b = {total_b} (достигнуто на итерации k = {best_iter})")
    print(f"Структура затрат: размещение = {fixed_b}, обслуживание = {trans_b}")
    print(f"Глобальный оптимум: F* = {F_OPT}, Z* = {Z_OPT} (отклонение: +{total_b - F_OPT})")
    print(f"Глобальный оптимум найден: {total_b == F_OPT and Z_b == Z_OPT}")


if __name__ == "__main__":
    tabu_search()
