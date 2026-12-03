import numpy as np

from cvrp_environment import distance_matrix


def route_length(route: list, dist: np.ndarray) -> float:
    return float(sum(dist[a, b] for a, b in zip(route[:-1], route[1:])))


def check_solution(route: list, instance: dict) -> bool:
    demands, capacity = instance["demands"], instance["capacity"]
    if route[0] != 0 or route[-1] != 0:
        return False
    if sorted(v for v in route if v != 0) != list(range(1, len(demands))):
        return False
    load = 0
    for node in route:
        load = 0 if node == 0 else load + demands[node]
        if load > capacity:
            return False
    return True


def random_policy(instance: dict, rng: np.random.Generator) -> list:
    demands, capacity = instance["demands"], instance["capacity"]
    left, route, load = set(range(1, len(demands))), [0], capacity
    while left:
        options = [v for v in left if demands[v] <= load]
        if route[-1] != 0:
            options.append(0)
        node = int(rng.choice(options))
        route.append(node)
        load = capacity if node == 0 else load - demands[node]
        left.discard(node)
    return route + [0]


def nearest_neighbour(instance: dict) -> list:
    demands, capacity = instance["demands"], instance["capacity"]
    dist = distance_matrix(instance["coords"])
    left, route, load = set(range(1, len(demands))), [0], capacity
    while left:
        options = [v for v in left if demands[v] <= load]
        if options:
            node = min(options, key=lambda v: dist[route[-1], v])
            load -= demands[node]
            left.remove(node)
        else:
            node, load = 0, capacity
        route.append(node)
    return route + [0]


def clarke_wright(instance: dict) -> list:
    demands, capacity = instance["demands"], instance["capacity"]
    dist = distance_matrix(instance["coords"])
    n = len(demands) - 1
    routes = {i: [i] for i in range(1, n + 1)}
    owner = {i: i for i in range(1, n + 1)}
    savings = sorted(
        ((dist[0, i] + dist[0, j] - dist[i, j], i, j) for i in range(1, n + 1) for j in range(i + 1, n + 1)),
        reverse=True,
    )
    for value, i, j in savings:
        a, b = owner[i], owner[j]
        if value <= 0 or a == b:
            continue
        first, second = routes[a], routes[b]
        if i not in (first[0], first[-1]) or j not in (second[0], second[-1]):
            continue
        if demands[first].sum() + demands[second].sum() > capacity:
            continue
        if first[-1] != i:
            first = first[::-1]
        if second[0] != j:
            second = second[::-1]
        routes[a] = first + second
        for node in routes.pop(b):
            owner[node] = a
    result = [0]
    for part in routes.values():
        result += part + [0]
    return result


def exact_optimum(instance: dict) -> tuple:
    # Точний розв'язок: Held-Karp для кожної підмножини клієнтів + розбиття на рейси
    demands, capacity = instance["demands"], instance["capacity"]
    dist = distance_matrix(instance["coords"])
    n = len(demands) - 1
    full = 1 << n
    bits = ((np.arange(full)[:, None] >> np.arange(n)) & 1).astype(bool)
    loads = bits @ demands[1:]

    path = np.full((full, n), np.inf)
    parent = np.zeros((full, n), dtype=int)
    for j in range(n):
        path[1 << j, j] = dist[0, j + 1]
    inner = dist[1:, 1:]
    for mask in range(1, full):
        if loads[mask] > capacity or mask & (mask - 1) == 0:
            continue
        for j in np.flatnonzero(bits[mask]):
            candidates = path[mask ^ (1 << j)] + inner[:, j]
            best = int(np.argmin(candidates))
            path[mask, j] = candidates[best]
            parent[mask, j] = best

    closing = path + dist[1:, 0]
    tour = np.where(loads <= capacity, closing.min(axis=1), np.inf)
    last = closing.argmin(axis=1)
    tour_list = tour.tolist()

    total = [0.0] + [np.inf] * (full - 1)
    choice = [0] * full
    for mask in range(1, full):
        low = mask & -mask
        rest = mask ^ low
        sub = rest
        while True:
            part = sub | low
            value = tour_list[part] + total[mask ^ part]
            if value < total[mask]:
                total[mask], choice[mask] = value, part
            if sub == 0:
                break
            sub = (sub - 1) & rest

    route, mask = [0], full - 1
    while mask:
        part = choice[mask]
        j, current, nodes = int(last[part]), part, []
        while current:
            nodes.append(j + 1)
            current, j = current ^ (1 << j), int(parent[current, j])
        route += nodes[::-1] + [0]
        mask ^= part
    return route, float(total[full - 1])
