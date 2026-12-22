from itertools import combinations
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.data_loader import evaluate_uFLP, load_gap_a

OPT_FACILITIES_632 = [10, 13, 38, 52, 63, 64, 67, 75, 82, 85, 87, 93]


def load_small_problem():
    c = np.array([2, 7, 3, 9], dtype=float)
    T = np.array([
        [5, 2, 4],
        [1, 3, 2],
        [4, 1, 4],
        [2, 5, 1]
    ], dtype=float)
    return c, T


def get_1_flip(vec):
    neighbors = []
    for i in range(len(vec)):
        v = vec.copy()
        v[i] = 1 - v[i]
        action = "Закр." if vec[i] == 1 else "Откр."
        neighbors.append((f"{action} {i + 1}", v))
    return neighbors


def get_2_flip(vec):
    neighbors = []
    for i, j in combinations(range(len(vec)), 2):
        v = vec.copy()
        v[i] = 1 - v[i]
        v[j] = 1 - v[j]
        neighbors.append((f"Бит {i + 1}, {j + 1}", v))
    return neighbors


def get_1_swap(vec):
    neighbors = []
    ones = [i for i, val in enumerate(vec) if val == 1]
    zeros = [i for i, val in enumerate(vec) if val == 0]
    for i_close in ones:
        for j_open in zeros:
            v = vec.copy()
            v[i_close] = 0
            v[j_open] = 1
            neighbors.append((f"Закр.{i_close + 1}, Откр.{j_open + 1}", v))
    return neighbors


def local_search(x0, c, T, neighborhood_func, record_neighbors=False):
    x = list(x0)
    F_x = evaluate_uFLP(x, c, T)

    history = [(0, "Старт", x.copy(), sum(x), F_x, F_x)]
    details = []
    iteration = 0

    while True:
        iteration += 1
        N_x = neighborhood_func(x)

        x_prime = None
        F_x_prime = np.inf
        best_info = "-"
        iter_neighbors = []

        for info, y in N_x:
            F_y = evaluate_uFLP(y, c, T)
            if record_neighbors:
                iter_neighbors.append((info, y.copy(), sum(y), F_y))
            if F_y < F_x_prime:
                F_x_prime = F_y
                x_prime = y
                best_info = info

        if record_neighbors:
            details.append((iteration, x.copy(), F_x, best_info, F_x_prime, F_x_prime < F_x, iter_neighbors))

        if F_x_prime < F_x:
            x = x_prime
            F_x = F_x_prime
            history.append((iteration, best_info, x.copy(), sum(x), F_x_prime, F_x))
        else:
            break

    if record_neighbors:
        return x, F_x, history, details
    return x, F_x, history


def fmt_f(val):
    return "inf" if not np.isfinite(val) else f"{val:.0f}"


def print_small_result(title, history, details):
    print(f"\n{title}")
    print(f"{'№ итер.':<8} | {'Изменение':<16} | {'Вектор x':<14} | {'Откр.':<6} | {'Тек. ЦФ':<8} | {'Рекорд':<8}")
    print("-" * 74)
    for it, info, vec, cnt, curr_f, rec_f in history:
        print(f"{it:<8} | {info:<16} | {str(vec):<14} | {cnt:<6} | {fmt_f(curr_f):<8} | {fmt_f(rec_f):<8}")

    print("\nПодробный пошаговый перебор соседей:")
    for it, curr_x, curr_f, best_info, best_f, accepted, neighbors in details:
        status = f"переход к ({best_info}), F = {fmt_f(best_f)}" if accepted else f"улучшения нет (лучший сосед: {best_info}, F = {fmt_f(best_f)}), остановка"
        print(f"  Итерация {it} (текущий x = {curr_x}, F(x) = {fmt_f(curr_f)}) -> {status}:")
        for info, vec, cnt, f_val in neighbors:
            mark = " <-- лучший" if info == best_info else ""
            print(f"    {info:<16} | v = {str(vec):<14} | откр.: {cnt} | F(v) = {fmt_f(f_val)}{mark}")


def run_part1():
    print("=" * 74)
    print("ЧАСТЬ 1. МАЛАЯ ЗАДАЧА (m = 4, n = 3): СРАВНЕНИЕ 2-FLIP И 1-SWAP")
    print("=" * 74)

    c_small, T_small = load_small_problem()
    x0 = [1, 1, 0, 1]
    f0 = evaluate_uFLP(x0, c_small, T_small)
    print(f"Вектор c = {[int(v) for v in c_small]}")
    print("Матрица T:")
    print(T_small.astype(int))
    print(f"\nСтартовый вектор (p = 1/2): x0 = {x0}, F(x0) = {f0:.0f}")

    x_2f, f_2f, hist_2f, det_2f = local_search(x0, c_small, T_small, get_2_flip, record_neighbors=True)
    print_small_result("1. ХОД РАБОТЫ В ОКРЕСТНОСТИ 2-FLIP:", hist_2f, det_2f)

    x_1s, f_1s, hist_1s, det_1s = local_search(x0, c_small, T_small, get_1_swap, record_neighbors=True)
    print_small_result("2. ХОД РАБОТЫ В ОКРЕСТНОСТИ 1-SWAP:", hist_1s, det_1s)

    x_opt = [0, 0, 1, 0]
    f_opt = evaluate_uFLP(x_opt, c_small, T_small)
    print("\nСРАВНЕНИЕ РЕЗУЛЬТАТОВ (2-FLIP VS 1-SWAP):")
    print(f"Глобальный оптимум: F* = {f_opt:.0f}, x* = {x_opt} (открыто: [3])")
    print(f"Результат 2-flip: F = {f_2f:.0f}, x = {x_2f}, итераций: {len(hist_2f) - 1}, отклонение: +{f_2f - f_opt:.0f}")
    print(f"Результат 1-swap: F = {f_1s:.0f}, x = {x_1s}, итераций: {len(hist_1s) - 1}, отклонение: +{f_1s - f_opt:.0f}")


def run_part2():
    data_path = ROOT / "data" / "632GapA.txt"
    code, m, n, c, T = load_gap_a(data_path)
    fixed_cost = int(c[0])

    print("\n\n" + "=" * 74)
    print(f"ЧАСТЬ 2. ВАРИАНТ 4, ЗАДАЧА {code} (m = {m}, n = {n}, c_i = {fixed_cost}): 1-FLIP")
    print("=" * 74)

    x0 = [1] * m
    x_best, f_best, history, details = local_search(x0, c, T, get_1_flip, record_neighbors=True)

    print("Таблица итераций алгоритма локального поиска (окрестность 1-flip):")
    print(f"{'№ итер.':<8} | {'Измен. бит':<12} | {'Откр. предпр.':<14} | {'Тек. ЦФ':<10} | {'Рекорд':<10}")
    print("-" * 65)
    for it, info, _, count_open, curr_f, rec_f in history:
        print(f"{it:<8} | {info:<12} | {count_open:<14} | {curr_f:<10.0f} | {rec_f:<10.0f}")

    # Лучший сосед на последней (остановочной) итерации
    last_it, _, last_f, last_best_info, last_best_f, _, _ = details[-1]
    print(f"\nПроверка остановки (итерация {last_it}): лучший сосед '{last_best_info}' даёт F = {last_best_f:.0f} >= {last_f:.0f}.")

    open_1based = [i + 1 for i, val in enumerate(x_best) if val == 1]
    fixed_part = len(open_1based) * fixed_cost
    trans_part = f_best - fixed_part

    z_opt = [1 if (i + 1) in OPT_FACILITIES_632 else 0 for i in range(m)]
    f_opt = evaluate_uFLP(z_opt, c, T)
    abs_dev = f_best - f_opt
    rel_dev = abs_dev / f_opt * 100.0
    fac_diff = len(open_1based) - len(OPT_FACILITIES_632)

    print(f"\n================ РЕЗУЛЬТАТ ЛОКАЛЬНОГО ПОИСКА (1-FLIP, задача {code}) ================")
    print(f"Число итераций с улучшением: {len(history) - 1}")
    print(f"Открытые предприятия ({len(open_1based)} шт.): {open_1based}")
    print(f"Значение ЦФ (локальный минимум): {f_best:.0f} (размещение: {fixed_part:.0f}, обслуживание: {trans_part:.0f})")

    print("\n================ СРАВНЕНИЕ С ГЛОБАЛЬНЫМ ОПТИМУМОМ ================")
    print(f"Глобальный оптимум задачи {code}: F* = {f_opt:.0f} ({len(OPT_FACILITIES_632)} предпр.: {OPT_FACILITIES_632})")
    print(f"Абсолютное отклонение: +{abs_dev:.0f}")
    print(f"Относительное отклонение: +{rel_dev:.2f}%")
    print(f"Разница в числе открытых предприятий: {fac_diff:+d} ({len(open_1based)} против {len(OPT_FACILITIES_632)})")


if __name__ == "__main__":
    run_part1()
    run_part2()
