"""K-means 实验的 Python 命令行版本。

运行：
    python3 python-lab/run.py
    python3 python-lab/run.py --json result.json
    python3 python-lab/run.py --seeds 50
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from kmeans import (
    adjusted_rand_index,
    best_of,
    compare_init,
    load_data,
    scan_k,
    silhouette,
)


def build_scenarios(data):
    campus_points = [[row["x"], row["y"]] for row in data["campus"]]
    campus_zones = [row["zone"] for row in data["campus"]]
    return {
        "campus": {
            "name": "校园需求点",
            "points": campus_points,
            "labels": campus_zones,
            "ignore": -1,
            "k": 5,
        },
        "stores": {
            "name": "课程门店",
            "points": data["stores"],
            "labels": None,
            "ignore": None,
            "k": 3,
        },
        "rings": {
            "name": "同心环",
            "points": [row["x"] for row in data["rings"]],
            "labels": [row["label"] for row in data["rings"]],
            "ignore": None,
            "k": 2,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20, help="每个 K 的重启次数")
    parser.add_argument("--json", type=Path, help="输出 JSON")
    args = parser.parse_args()

    data = load_data()
    scenarios = build_scenarios(data)
    report = {"scenarios": {}, "scan": [], "init": None}

    print("K-means 聚类实验 · Python 标准库实现")
    print("=" * 60)
    for key, scene in scenarios.items():
        points = scene["points"]
        best, runs = best_of(points, scene["k"], seeds=args.seeds)
        sizes = Counter(best["labels"])
        sil = silhouette(points, best["labels"])
        ari = (
            adjusted_rand_index(scene["labels"], best["labels"], scene["ignore"])
            if scene["labels"]
            else None
        )
        print(f"\n{scene['name']} · N={len(points)} · K={scene['k']}")
        print(f"  最优惯性：{best['inertia']:.6f}")
        print(f"  轮廓系数：{sil:.4f}")
        print(f"  ARI：{'—' if ari is None else f'{ari:.4f}'}")
        print(f"  簇大小：{[sizes.get(i, 0) for i in range(scene['k'])]}")
        print(f"  迭代次数：{best['iterations']}")
        report["scenarios"][key] = {
            "n": len(points),
            "k": scene["k"],
            "inertia": best["inertia"],
            "silhouette": sil,
            "ari": ari,
            "sizes": [sizes.get(i, 0) for i in range(scene["k"])],
            "iterations": best["iterations"],
            "centers": best["centers"],
        }

    campus = scenarios["campus"]
    print("\n校园需求点 · K 值扫描")
    print(f"{'K':>3} {'惯性':>10} {'轮廓系数':>10} {'ARI':>8} {'迭代':>6}")
    for row in scan_k(campus["points"], 8, seeds=12):
        ari = adjusted_rand_index(campus["labels"], row["labels"], -1)
        report["scan"].append(
            {
                "k": row["k"],
                "inertia": row["inertia"],
                "silhouette": row["silhouette"],
                "ari": ari,
                "iterations": row["iterations"],
            }
        )
        print(
            f"{row['k']:>3} {row['inertia']:>10.4f} "
            f"{row['silhouette']:>10.4f} {ari:>8.4f} {row['iterations']:>6}"
        )

    print("\n校园需求点 · 初始化对照（K=5，50 个种子）")
    init = compare_init(campus["points"], 5, seeds=50)
    report["init"] = init
    for name in ("random", "kmeans++"):
        row = init[name]
        print(
            f"  {name:>10}：平均 {row['mean']:.4f}，中位 {row['median']:.4f}，"
            f"最好 {row['best']:.4f}，最差 {row['worst']:.4f}，"
            f"中位迭代 {row['median_iterations']:.0f}"
        )

    if args.json:
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n已写入 {args.json}")


if __name__ == "__main__":
    main()
