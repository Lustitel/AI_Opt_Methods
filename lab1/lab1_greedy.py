import numpy as np

# Исходные данные задачи (m = 4, n = 3)
C = np.array([2, 7, 3, 9], dtype=int)

T = np.array([
    [5, 2, 4],
    [1, 3, 2],
    [4, 1, 4],
    [2, 5, 1]
], dtype=int)

m, n = T.shape


def calc_objective(open_set):
    """Вычисляет ЦФ F = размещение + обслуживание и назначения клиентов."""
    open_list = sorted(open_set)
    if not open_list:
        return float("inf"), 0, 0, []

    fixed = int(np.sum(C[open_list]))
    sub_T = T[open_list, :]
    min_idx = np.argmin(sub_T, axis=0)
    transport = int(np.sum(sub_T[min_idx, np.arange(n)]))
    assigned = [open_list[idx] + 1 for idx in min_idx]  # нумерация с 1
    return fixed + transport, fixed, transport, assigned


def print_result(name, open_set):
    total, fixed, transport, assigned = calc_objective(open_set)
    open_1based = [i + 1 for i in sorted(open_set)]

    z = np.zeros(m, dtype=int)
    for i in open_set:
        z[i] = 1

    X = np.zeros((m, n), dtype=int)
    for j, fac_1based in enumerate(assigned):
        X[fac_1based - 1, j] = 1

    print(f"\n=== Результат {name} ===")
    print(f"- Пункты размещения предприятий: {open_1based}")
    print(f"- Общие затраты: {total} (размещение: {fixed}, обслуживание: {transport})")
    print(f"- Обслуживание клиентов (1, 2, 3) из пунктов: {assigned}")
    print(f"- Z_{name} = {tuple(int(v) for v in z)}")
    print(f"- X_{name} =")
    print(X)


def algorithm_ADD():
    print("================ АЛГОРИТМ ADD ================")
    print("№ итер. | № шага | № откр. предп. | Тек. значение ЦФ | Рекорд")
    print("-" * 60)

    open_set = set()
    best_F = float("inf")
    it = 1

    while True:
        candidates = [i for i in range(m) if i not in open_set]
        if not candidates:
            break

        step = 1
        improved = False
        best_candidate = None
        record = best_F

        for i in candidates:
            f_val, _, _, _ = calc_objective(open_set | {i})
            if f_val < record:
                record = f_val
                best_candidate = i
                improved = True
            print(f"{it:^7d} | {step:^6d} | {i + 1:^14d} | {f_val:^16d} | {record:^6d}")
            step += 1

        if not improved:
            break

        open_set.add(best_candidate)
        best_F = record
        it += 1

    print_result("ADD", open_set)


def algorithm_DROP():
    print("\n================ АЛГОРИТМ DROP ================")
    open_set = set(range(m))
    f0, _, _, _ = calc_objective(open_set)
    print(f"Начальное состояние (итерация 0): z^0 = (1, 1, 1, 1), f_0 = {f0}\n")
    print("№ итер. | № шага | № закр. предп. | Тек. значение ЦФ | Рекорд")
    print("-" * 60)

    best_F = f0
    it = 1

    while len(open_set) > 1:
        step = 1
        improved = False
        best_candidate = None
        record = best_F

        for i in sorted(open_set):
            f_val, _, _, _ = calc_objective(open_set - {i})
            if f_val < record:
                record = f_val
                best_candidate = i
                improved = True
            print(f"{it:^7d} | {step:^6d} | {i + 1:^14d} | {f_val:^16d} | {record:^6d}")
            step += 1

        if not improved:
            break

        open_set.remove(best_candidate)
        best_F = record
        it += 1

    print_result("DROP", open_set)


if __name__ == "__main__":
    algorithm_ADD()
    algorithm_DROP()
