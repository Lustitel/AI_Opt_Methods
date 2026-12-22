from itertools import combinations


def hamming_distance(a, b):
    """Вычисляет расстояние Хэмминга между двумя булевыми векторами."""
    return sum(x != y for x, y in zip(a, b))


# Исходные данные
z = [0, 1, 1, 0, 0, 0, 1, 0, 1, 0, 0]
n = len(z)

ones = [i for i, val in enumerate(z) if val == 1]
zeros = [i for i, val in enumerate(z) if val == 0]
k = len(ones)

print(f"Вектор z: {tuple(z)}")
print(f"Длина n = {n}, вес k = {k} (позиции единиц: {[i + 1 for i in ones]})")
print(f"Нулей n - k = {n - k} (позиции нулей: {[i + 1 for i in zeros]})\n")


# 1. Окрестность N_1-flip(z)
n_1flip = []
for i in range(n):
    v = z.copy()
    v[i] = 1 - v[i]
    change = "0 -> 1" if z[i] == 0 else "1 -> 0"
    n_1flip.append((i + 1, tuple(v), change, sum(v)))

print(f"=== Окрестность N_1-flip(z) ({len(n_1flip)} элементов) ===")
print(f"{'№':>2} | {'Индекс':>6} | {'Вектор v':<33} | {'Переход':<7} | {'Вес w(v)'}")
print("-" * 68)
for num, (idx, v, change, w) in enumerate(n_1flip, start=1):
    print(f"{num:>2} | {idx:>6} | {str(v):<33} | {change:<7} | {w}")


# 2. Окрестность N_2-flip(z)
n_2flip = []
for i, j in combinations(range(n), 2):
    v = z.copy()
    v[i] = 1 - v[i]
    v[j] = 1 - v[j]
    n_2flip.append(((i + 1, j + 1), tuple(v), sum(v)))

print(f"\n=== Окрестность N_2-flip(z) ({len(n_2flip)} элементов) ===")
print(f"{'№':>2} | {'Позиции':<7} | {'Вектор v':<33} | {'Вес w(v)'}")
print("-" * 58)
for num, (pos, v, w) in enumerate(n_2flip, start=1):
    print(f"{num:>2} | {str(pos):<7} | {str(v):<33} | {w}")


# 3. Окрестность N_1-swap(z)
n_1swap = []
for i in ones:
    for j in zeros:
        v = z.copy()
        v[i], v[j] = v[j], v[i]
        n_1swap.append((f"{i + 1} <-> {j + 1}", tuple(v)))

print(f"\n=== Окрестность N_1-swap(z) ({len(n_1swap)} элементов) ===")
print(f"{'№':>2} | {'Обмен':<10} | {'Вектор v':<33}")
print("-" * 52)
for num, (swap_str, v) in enumerate(n_1swap, start=1):
    print(f"{num:>2} | {swap_str:<10} | {str(v):<33}")


# 4. Сравнение окрестностей N_2-flip(z) и N_1-swap(z)
set_1flip = {v for _, v, _, _ in n_1flip}
set_2flip = {v for _, v, _ in n_2flip}
set_1swap = {v for _, v in n_1swap}

weight_counts = {}
for _, _, w in n_2flip:
    weight_counts[w] = weight_counts.get(w, 0) + 1

set_2flip_w4 = {v for _, v, w in n_2flip if w == k}

d_1flip = {hamming_distance(z, v) for v in set_1flip}
d_2flip = {hamming_distance(z, v) for v in set_2flip}
d_1swap = {hamming_distance(z, v) for v in set_1swap}

print("\n=== Сравнение окрестностей N_2-flip(z) и N_1-swap(z) ===")
print(f"Мощность |N_1-flip(z)| = {len(n_1flip)} (уникальных векторов: {len(set_1flip)})")
print(f"Мощность |N_2-flip(z)| = {len(n_2flip)} (уникальных векторов: {len(set_2flip)})")
print(f"Мощность |N_1-swap(z)| = {len(n_1swap)} (уникальных векторов: {len(set_1swap)})")
print(f"Проверка N_1-swap(z) subset N_2-flip(z): {set_1swap.issubset(set_2flip)}")
print("Распределение весов в N_2-flip(z):")
for w in sorted(weight_counts):
    print(f"  w(v) = {w}: {weight_counts[w]} векторов")
print(f"Совпадение множества векторов веса {k} в N_2-flip(z) с N_1-swap(z): {set_2flip_w4 == set_1swap}")
print(f"Расстояния Хэмминга в N_1-flip(z): {sorted(d_1flip)} (все равны 1: {d_1flip == {1}})")
print(f"Расстояния Хэмминга в N_2-flip(z): {sorted(d_2flip)} (все равны 2: {d_2flip == {2}})")
print(f"Расстояния Хэмминга в N_1-swap(z): {sorted(d_1swap)} (все равны 2: {d_1swap == {2}})")
