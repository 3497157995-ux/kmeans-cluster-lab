"""K-means 的 Python 标准库实现，用于和浏览器版本交叉验证。

包含随机初始化、k-means++、分配 / 均值更新、轮廓系数、ARI、
多次重启和 K 值扫描。只用 random / math / statistics。
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path


def load_data(path: Path | None = None):
    if path is None:
        path = Path(__file__).resolve().parents[1] / "data" / "points.js"
    source = Path(path).read_text(encoding="utf-8")
    _, marker, payload = source.partition("window.KM_DATA =")
    if not marker:
        raise ValueError("未找到 window.KM_DATA")
    return json.loads(payload.strip().removesuffix(";"))


def dist2(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


def mean_vector(vectors):
    return [sum(values) / len(vectors) for values in zip(*vectors)]


def random_centers(points, k, rng):
    indices = rng.sample(range(len(points)), k)
    return [list(points[index]) for index in indices]


def kmeans_plus_plus(points, k, rng):
    chosen = [rng.randrange(len(points))]
    distances = [dist2(point, points[chosen[0]]) for point in points]
    while len(chosen) < k:
        total = sum(distances)
        if total <= 1e-12:
            remaining = [index for index in range(len(points)) if index not in chosen]
            index = rng.choice(remaining)
        else:
            target = rng.random() * total
            index = len(points) - 1
            for i, value in enumerate(distances):
                target -= value
                if target <= 0:
                    index = i
                    break
        chosen.append(index)
        for i, point in enumerate(points):
            distances[i] = min(distances[i], dist2(point, points[index]))
    return [list(points[index]) for index in chosen]


def assign(points, centers):
    labels = []
    for point in points:
        best = 0
        best_distance = dist2(point, centers[0])
        for index in range(1, len(centers)):
            distance = dist2(point, centers[index])
            if distance < best_distance:
                best = index
                best_distance = distance
        labels.append(best)
    return labels


def update_centers(points, labels, centers):
    sums = [[0.0] * len(points[0]) for _ in centers]
    counts = [0] * len(centers)
    for point, label in zip(points, labels):
        counts[label] += 1
        for d, value in enumerate(point):
            sums[label][d] += value
    return [
        [value / counts[index] for value in sums[index]] if counts[index] else list(centers[index])
        for index in range(len(centers))
    ]


def inertia(points, centers, labels):
    return sum(dist2(point, centers[label]) for point, label in zip(points, labels))


def run(points, k, init="kmeans++", seed=1, max_iter=100):
    rng = random.Random(seed)
    centers = random_centers(points, k, rng) if init == "random" else kmeans_plus_plus(points, k, rng)
    labels = assign(points, centers)
    iterations = 0
    for iteration in range(1, max_iter + 1):
        next_centers = update_centers(points, labels, centers)
        next_labels = assign(points, next_centers)
        moved = max(
            math.sqrt(dist2(a, b)) for a, b in zip(centers, next_centers)
        ) if centers else 0
        unchanged = labels == next_labels
        centers, labels = next_centers, next_labels
        iterations = iteration
        if unchanged or moved < 1e-10:
            break
    return {
        "centers": centers,
        "labels": labels,
        "inertia": inertia(points, centers, labels),
        "iterations": iterations,
    }


def silhouette(points, labels):
    n = len(points)
    k = max(labels) + 1
    if k < 2 or n < 2:
        return None
    groups = [[] for _ in range(k)]
    for index, label in enumerate(labels):
        groups[label].append(index)
    total = 0.0
    for i, point in enumerate(points):
        own = groups[labels[i]]
        a = 0.0
        if len(own) > 1:
            a = sum(math.sqrt(dist2(point, points[j])) for j in own if j != i) / (len(own) - 1)
        b = math.inf
        for c, group in enumerate(groups):
            if c == labels[i] or not group:
                continue
            average = sum(math.sqrt(dist2(point, points[j])) for j in group) / len(group)
            b = min(b, average)
        if not math.isfinite(b) or len(own) == 1:
            continue
        denominator = max(a, b)
        total += (b - a) / denominator if denominator > 1e-12 else 0
    return total / n


def choose2(n):
    return n * (n - 1) / 2


def adjusted_rand_index(true_labels, predicted_labels, ignore=None):
    pairs = [
        (a, b)
        for a, b in zip(true_labels, predicted_labels)
        if ignore is None or a != ignore
    ]
    n = len(pairs)
    if n < 2:
        return None
    true_counts = {}
    pred_counts = {}
    joint = {}
    for a, b in pairs:
        true_counts[a] = true_counts.get(a, 0) + 1
        pred_counts[b] = pred_counts.get(b, 0) + 1
        joint[a, b] = joint.get((a, b), 0) + 1
    joint_sum = sum(choose2(count) for count in joint.values())
    true_sum = sum(choose2(count) for count in true_counts.values())
    pred_sum = sum(choose2(count) for count in pred_counts.values())
    total = choose2(n)
    expected = true_sum * pred_sum / total
    maximum = (true_sum + pred_sum) / 2
    if abs(maximum - expected) < 1e-12:
        return 1.0
    return (joint_sum - expected) / (maximum - expected)


def best_of(points, k, seeds=20, init="kmeans++"):
    runs = [run(points, k, init=init, seed=seed) for seed in range(1, seeds + 1)]
    runs.sort(key=lambda row: (row["inertia"], row["iterations"]))
    return runs[0], runs


def scan_k(points, k_max=8, seeds=12):
    rows = []
    for k in range(2, k_max + 1):
        best, _ = best_of(points, k, seeds=seeds)
        rows.append(
            {
                "k": k,
                "inertia": best["inertia"],
                "silhouette": silhouette(points, best["labels"]),
                "iterations": best["iterations"],
                "labels": best["labels"],
            }
        )
    return rows


def compare_init(points, k, seeds=50):
    result = {}
    for init in ("random", "kmeans++"):
        rows = [run(points, k, init=init, seed=seed) for seed in range(1, seeds + 1)]
        values = sorted(row["inertia"] for row in rows)
        iterations = sorted(row["iterations"] for row in rows)
        result[init] = {
            "mean": sum(values) / len(values),
            "median": values[len(values) // 2],
            "best": values[0],
            "worst": values[-1],
            "median_iterations": iterations[len(iterations) // 2],
            "values": values,
        }
    return result
