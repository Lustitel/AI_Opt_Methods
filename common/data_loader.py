from pathlib import Path
import numpy as np


def load_gap_a(filepath):
    """Загружает экземпляр UFLP формата GapA (код, m, n, вектор c, матрица T)."""
    lines = Path(filepath).read_text(encoding="utf-8").splitlines()
    non_empty = [line.strip() for line in lines if line.strip()]

    code = non_empty[0].split()[1]
    dim_parts = non_empty[2].split()
    m = n = int(dim_parts[0])
    fixed_cost = float(dim_parts[1])

    c = np.full(m, fixed_cost, dtype=float)
    T = np.full((m, n), np.inf, dtype=float)

    for line in non_empty[4:]:
        fac_str, cli_str, cost_str = line.split()
        i = int(fac_str) - 1
        j = int(cli_str) - 1
        T[i, j] = float(cost_str)

    return code, m, n, c, T


def evaluate_uFLP(z, c, T):
    """Вычисляет целевую функцию UFLP для бинарного вектора z длины m."""
    z_bool = np.asarray(z, dtype=bool)
    if not np.any(z_bool):
        return np.inf

    fixed_sum = float(np.sum(c[z_bool]))
    min_transport = np.min(T[z_bool], axis=0)
    if not np.all(np.isfinite(min_transport)):
        return np.inf

    return fixed_sum + float(np.sum(min_transport))


if __name__ == "__main__":
    data_path = Path(__file__).resolve().parent.parent / "data" / "632GapA.txt"
    code, m, n, c, T = load_gap_a(data_path)

    open_facilities_1based = [10, 13, 38, 52, 63, 64, 67, 75, 82, 85, 87, 93]
    z = np.zeros(m, dtype=int)
    for idx in open_facilities_1based:
        z[idx - 1] = 1

    z_bool = z.astype(bool)
    fixed_part = float(np.sum(c[z_bool]))
    transport_part = float(np.sum(np.min(T[z_bool], axis=0)))
    total = evaluate_uFLP(z, c, T)

    finite_arcs = int(np.sum(np.isfinite(T)))
    print(f"Код задачи: {code}")
    print(f"Размерность: m = {m}, n = {n}")
    print(f"Фиксированная стоимость c_i: {c[0]:.0f} (min={c.min():.0f}, max={c.max():.0f})")
    print(f"Разрешённых дуг: {finite_arcs} из {m * n}")
    print(f"Открытых предприятий: {len(open_facilities_1based)}")
    print(f"Фиксированные затраты: {fixed_part:.0f}")
    print(f"Транспортные затраты:  {transport_part:.0f}")
    print(f"Целевая функция:       {total:.0f}")
    print(f"Совпадение с 36162:    {total == 36162.0}")
