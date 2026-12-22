from pathlib import Path
import random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.data_loader import evaluate_uFLP, load_gap_a

SEED = 42
NUM_RUNS = 40
P_OPEN = 0.5
NEIGHBORHOOD_SIZE = 50
OPT_FACILITIES_632 = [10, 13, 38, 52, 63, 64, 67, 75, 82, 85, 87, 93]


def evaluate_with_unserved(z, c, T):
    """Возвращает пару (F, unserved), где unserved — число необслуженных клиентов."""
    n = T.shape[1]
    z_bool = np.asarray(z, dtype=bool)
    if not np.any(z_bool):
        return np.inf, n

    min_transport = np.min(T[z_bool], axis=0)
    unserved = int(np.sum(~np.isfinite(min_transport)))
    if unserved > 0:
        return np.inf, unserved

    return evaluate_uFLP(z, c, T), 0


def probabilistic_local_search(x0, c, T, neighborhood_size):
    """Вероятностный локальный поиск по случайной части окрестности 1-flip."""
    dim = len(x0)
    x = list(x0)
    F_x, unserved_x = evaluate_with_unserved(x, c, T)

    start_unserved = unserved_x
    repair_steps = []
    history = [(0, "Старт", sum(x), F_x, F_x, unserved_x)]
    iteration = 0

    while True:
        iteration += 1
        indices = random.sample(range(dim), neighborhood_size)

        if unserved_x > 0:
            best_idx = None
            best_unserved = unserved_x
            best_F = np.inf

            for idx in indices:
                y = x.copy()
                y[idx] = 1 - y[idx]
                F_y, unserved_y = evaluate_with_unserved(y, c, T)
                if (unserved_y < best_unserved) or (unserved_y == best_unserved and F_y < best_F):
                    best_unserved = unserved_y
                    best_F = F_y
                    best_idx = idx

            if best_idx is not None:
                action = "Откр." if x[best_idx] == 0 else "Закр."
                x[best_idx] = 1 - x[best_idx]
                repair_steps.append((iteration, f"{action} {best_idx + 1}", unserved_x, best_unserved))
                unserved_x = best_unserved
                F_x = best_F
                history.append((iteration, f"{action} {best_idx + 1}", sum(x), F_x, F_x, unserved_x))
            else:
                break
        else:
            best_idx = None
            best_F = F_x

            for idx in indices:
                y = x.copy()
                y[idx] = 1 - y[idx]
                F_y, unserved_y = evaluate_with_unserved(y, c, T)
                if unserved_y == 0 and F_y < best_F:
                    best_F = F_y
                    best_idx = idx

            if best_idx is not None:
                action = "Закр." if x[best_idx] == 1 else "Откр."
                x[best_idx] = 1 - x[best_idx]
                F_x = best_F
                history.append((iteration, f"{action} {best_idx + 1}", sum(x), F_x, F_x, 0))
            else:
                break

    return x, F_x, unserved_x, start_unserved, repair_steps, history


def fmt_f(val):
    return "inf" if not np.isfinite(val) else f"{val:.0f}"


def main():
    random.seed(SEED)

    data_path = ROOT / "data" / "632GapA.txt"
    code, m, n, c, T = load_gap_a(data_path)
    fixed_cost = int(c[0])

    print("=" * 74)
    print(f"ЛАБОРАТОРНАЯ РАБОТА 4. ВЕРОЯТНОСТНЫЙ ЛОКАЛЬНЫЙ ПОИСК (ЗАДАЧА {code})")
    print("=" * 74)
    print(f"Размерность: m = {m}, n = {n}, c_i = {fixed_cost}")
    print(f"Параметры: seed = {SEED}, NUM_RUNS = {NUM_RUNS}, p = {P_OPEN}, |N'(x)| = {NEIGHBORHOOD_SIZE}")

    runs = []
    for run_id in range(1, NUM_RUNS + 1):
        x0 = [1 if random.random() < P_OPEN else 0 for _ in range(m)]
        start_open = sum(x0)
        x_end, F_end, unserved_end, start_unserved, repair_steps, history = probabilistic_local_search(
            x0, c, T, NEIGHBORHOOD_SIZE
        )
        runs.append({
            "id": run_id,
            "start_open": start_open,
            "start_unserved": start_unserved,
            "repair_steps": repair_steps,
            "iters": len(history) - 1,
            "end_open": sum(x_end),
            "F": F_end,
            "unserved_end": unserved_end,
            "x_end": x_end,
            "history": history,
        })

    # 1. Информация о допустимости стартов
    feasible_starts = sum(1 for r in runs if r["start_unserved"] == 0)
    infeasible_runs = [r for r in runs if r["start_unserved"] > 0]
    print("\n1. ДОПУСТИМОСТЬ СТАРТОВЫХ РЕШЕНИЙ:")
    print(f"Допустимых стартов: {feasible_starts} из {NUM_RUNS}")
    print(f"Недопустимых стартов: {len(infeasible_runs)} из {NUM_RUNS}")
    if infeasible_runs:
        print("Запуски с недопустимым стартом и шаги восстановления допустимости:")
        for r in infeasible_runs:
            steps_str = ", ".join(
                f"итер. {it}: {act} (необсл.: {u0} -> {u1})"
                for it, act, u0, u1 in r["repair_steps"]
            )
            print(f"  Запуск {r['id']:>2} (откр. {r['start_open']}, необсл. {r['start_unserved']}): {steps_str}")

    # 2. Сводная таблица по всем 40 запускам
    print("\n2. СВОДНАЯ ТАБЛИЦА ПО ВСЕМ 40 ЗАПУСКАМ:")
    print(f"{'Запуск':<7} | {'Старт (откр.)':<13} | {'Итераций':<8} | {'Финиш (откр.)':<13} | {'Значение ЦФ':<11}")
    print("-" * 64)
    for r in runs:
        print(f"{r['id']:<7} | {r['start_open']:<13} | {r['iters']:<8} | {r['end_open']:<13} | {fmt_f(r['F']):<11}")

    # 3. Полная таблица итераций лучшего запуска
    feasible_runs = [r for r in runs if r["unserved_end"] == 0]
    best_run = min(feasible_runs, key=lambda r: (r["F"], r["id"]))
    best_F = best_run["F"]
    best_ids = [r["id"] for r in feasible_runs if r["F"] == best_F]

    print(f"\n3. ТАБЛИЦА ИТЕРАЦИЙ ЛУЧШЕГО ЗАПУСКА (ЗАПУСК № {best_run['id']}, F = {best_F:.0f}):")
    print(f"{'№ итер.':<8} | {'Измен. бит':<12} | {'Откр. предпр.':<14} | {'Тек. ЦФ':<10} | {'Рекорд':<10}")
    print("-" * 65)
    for it, info, open_cnt, curr_f, rec_f, _ in best_run["history"]:
        print(f"{it:<8} | {info:<12} | {open_cnt:<14} | {fmt_f(curr_f):<10} | {fmt_f(rec_f):<10}")

    # 4. Итоговая статистика
    values = [r["F"] for r in feasible_runs]
    mean_F = float(np.mean(values))
    worst_F = float(np.max(values))
    worst_run = max(feasible_runs, key=lambda r: (r["F"], -r["id"]))

    open_1based = [i + 1 for i, val in enumerate(best_run["x_end"]) if val == 1]
    fixed_part = len(open_1based) * fixed_cost
    trans_part = best_F - fixed_part

    z_opt = [1 if (i + 1) in OPT_FACILITIES_632 else 0 for i in range(m)]
    f_opt = evaluate_uFLP(z_opt, c, T)
    abs_dev = best_F - f_opt
    rel_dev = abs_dev / f_opt * 100.0

    print("\n4. ИТОГОВАЯ СТАТИСТИКА:")
    print(f"Допустимых итоговых решений: {len(feasible_runs)} из {NUM_RUNS}")
    print(f"Лучший запуск: № {best_run['id']} (всего запусков с F_best: {len(best_ids)}, номера: {best_ids})")
    print(f"F_best  = {best_F:.0f}")
    print(f"F_mean  = {mean_F:.2f}")
    print(f"F_worst = {worst_F:.0f} (запуск № {worst_run['id']})")
    print(f"Открытые предприятия лучшего решения ({len(open_1based)} шт.): {open_1based}")
    print(f"Структура затрат: размещение = {fixed_part:.0f}, обслуживание = {trans_part:.0f}, всего = {best_F:.0f}")
    print(f"Глобальный оптимум задачи {code}: F* = {f_opt:.0f} ({len(OPT_FACILITIES_632)} предпр.: {OPT_FACILITIES_632})")
    print(f"Абсолютное отклонение от оптимума: +{abs_dev:.0f}")
    print(f"Относительное отклонение от оптимума: +{rel_dev:.2f}%")


if __name__ == "__main__":
    main()
