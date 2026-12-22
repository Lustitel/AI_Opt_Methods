import math
from pathlib import Path
import random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.data_loader import evaluate_uFLP, load_gap_a

# Параметры алгоритма имитации отжига
SEED = 42
T0 = 5000.0
T_MIN = 0.5
L0 = 150
ALPHA = 0.96
OPT_FACILITIES_632 = [10, 13, 38, 52, 63, 64, 67, 75, 82, 85, 87, 93]


def simulated_annealing(c, T):
    random.seed(SEED)
    np.random.seed(SEED)
    m = len(c)

    # Генерация допустимого стартового решения S (без штрафов)
    start_attempts = 0
    while True:
        start_attempts += 1
        S = [1 if random.random() < 0.5 else 0 for _ in range(m)]
        F_S = evaluate_uFLP(S, c, T)
        if np.isfinite(F_S):
            break

    S_start = S.copy()
    F_start = F_S

    S_best = S.copy()
    F_best = F_S
    best_step = 0
    best_level = 0
    best_temp = T0

    first_steps = []
    record_updates = []

    t_k = T0
    level = 0
    step = 0

    cnt_improve = 0
    cnt_accept_worse = 0
    cnt_reject_worse = 0
    cnt_reject_infeas = 0

    while t_k > T_MIN:
        level += 1
        for _ in range(L0):
            step += 1
            idx = random.randint(0, m - 1)
            S_prime = S.copy()
            S_prime[idx] = 1 - S_prime[idx]
            action = f"пункт {idx + 1} {'открыт' if S_prime[idx] == 1 else 'закрыт'}"

            F_S_prime = evaluate_uFLP(S_prime, c, T)

            if np.isinf(F_S_prime):
                cnt_reject_infeas += 1
                event = f"Отклонено (недопустимое решение, попытка: {action})"
            else:
                delta = F_S_prime - F_S
                if delta <= 0:
                    S = S_prime
                    F_S = F_S_prime
                    cnt_improve += 1
                    event = f"Принято улучшение ({action}, delta = {delta:+.0f})"
                    if F_S < F_best:
                        F_best = F_S
                        S_best = S.copy()
                        best_step = step
                        best_level = level
                        best_temp = t_k
                        record_updates.append((step, level, t_k, sum(S), F_best, action, delta))
                else:
                    p = math.exp(-delta / t_k)
                    if random.random() < p:
                        S = S_prime
                        F_S = F_S_prime
                        cnt_accept_worse += 1
                        event = f"Принято ухудшение ({action}, delta = {delta:+.0f}, p = {p:.4f})"
                    else:
                        cnt_reject_worse += 1
                        event = f"Отклонено ухудшение ({action}, delta = {delta:+.0f}, p = {p:.4f})"

            if step <= 20:
                first_steps.append((step, level, t_k, sum(S), F_S, event))

        t_k *= ALPHA

    stats = {
        "start_attempts": start_attempts,
        "S_start": S_start,
        "F_start": F_start,
        "levels": level,
        "total_steps": step,
        "t_final": t_k,
        "S_best": S_best,
        "F_best": F_best,
        "best_step": best_step,
        "best_level": best_level,
        "best_temp": best_temp,
        "first_steps": first_steps,
        "record_updates": record_updates,
        "cnt_improve": cnt_improve,
        "cnt_accept_worse": cnt_accept_worse,
        "cnt_reject_worse": cnt_reject_worse,
        "cnt_reject_infeas": cnt_reject_infeas,
    }
    return stats


def main():
    data_path = ROOT / "data" / "632GapA.txt"
    code, m, n, c, T = load_gap_a(data_path)
    fixed_cost = int(c[0])

    st = simulated_annealing(c, T)

    start_open = sum(st["S_start"])
    start_fixed = start_open * fixed_cost
    start_trans = st["F_start"] - start_fixed

    print("==========================================================================")
    print(f"ЛАБОРАТОРНАЯ РАБОТА 6. ИМИТАЦИЯ ОТЖИГА (ВАРИАНТ 4, ЗАДАЧА {code})")
    print("==========================================================================")
    print(f"Размерность: m = {m}, n = {n}, c_i = {fixed_cost}")
    print(f"Параметры: seed = {SEED}, t0 = {T0}, t_min = {T_MIN}, L0 = {L0}, alpha = {ALPHA}")
    print(
        f"Стартовое решение (попытка № {st['start_attempts']}): откр. {start_open} предпр., "
        f"F(S_0) = {st['F_start']:.0f} (размещение: {start_fixed}, обслуживание: {start_trans:.0f})"
    )
    print(f"Температурных уровней: {st['levels']} (конечная t = {st['t_final']:.4f})")
    print(f"Всего внутренних шагов: {st['total_steps']}")
    print(
        f"Статистика переходов: улучшений/равных принято = {st['cnt_improve']}, "
        f"ухудшений принято = {st['cnt_accept_worse']}, ухудшений отклонено = {st['cnt_reject_worse']}, "
        f"недопустимых отклонено = {st['cnt_reject_infeas']}"
    )

    print("\n--- ПЕРВЫЕ 20 ШАГОВ АЛГОРИТМА ---")
    print(f"{'Шаг':<4} | {'Темп. t_k':<9} | {'Откр.':<5} | {'F(S)':<7} | Событие")
    print("-" * 105)
    for step, level, temp, open_cnt, f_val, event in st["first_steps"]:
        print(f"{step:<4} | {temp:<9.2f} | {open_cnt:<5} | {f_val:<7.0f} | {event}")

    print(f"\n--- ВСЕ ОБНОВЛЕНИЯ ГЛОБАЛЬНОГО РЕКОРДА F_best (всего: {len(st['record_updates'])}) ---")
    print(f"{'Шаг':<6} | {'Уровень':<7} | {'Темп. t_k':<9} | {'Откр.':<5} | {'F_best':<7} | {'Изменение':<20} | {'delta':<7}")
    print("-" * 78)
    for step, level, temp, open_cnt, f_best, action, delta in st["record_updates"]:
        print(f"{step:<6} | {level:<7} | {temp:<9.2f} | {open_cnt:<5} | {f_best:<7.0f} | {action:<20} | {delta:+.0f}")

    open_1based = [i + 1 for i, v in enumerate(st["S_best"]) if v == 1]
    fixed_part = len(open_1based) * fixed_cost
    trans_part = st["F_best"] - fixed_part

    z_opt = [1 if (i + 1) in OPT_FACILITIES_632 else 0 for i in range(m)]
    f_opt = evaluate_uFLP(z_opt, c, T)
    abs_dev = st["F_best"] - f_opt
    rel_dev = abs_dev / f_opt * 100.0

    print("\n================ ИТОГ ИМИТАЦИИ ОТЖИГА ================")
    print(f"F_best = {st['F_best']:.0f}")
    print(f"Достигнуто на шаге: {st['best_step']} (уровень {st['best_level']}, t_k = {st['best_temp']:.4f})")
    print(f"Открытые предприятия ({len(open_1based)} шт.): {open_1based}")
    print(f"Структура затрат: размещение = {fixed_part}, обслуживание = {trans_part:.0f}, всего = {st['F_best']:.0f}")
    print(f"Глобальный оптимум задачи {code}: F* = {f_opt:.0f} ({len(OPT_FACILITIES_632)} предпр.: {OPT_FACILITIES_632})")
    print(f"Абсолютное отклонение: +{abs_dev:.0f}")
    print(f"Относительное отклонение: +{rel_dev:.2f}%")


if __name__ == "__main__":
    main()
