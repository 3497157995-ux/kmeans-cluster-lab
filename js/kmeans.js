/*
 * kmeans.js — K-means 聚类的从零实现。
 *
 * 包含：
 *   - 随机初始化与 k-means++ 初始化
 *   - 最近中心分配、均值更新、空簇处理
 *   - 完整迭代历史（用于动画与轨迹）
 *   - 惯性、轮廓系数、调整兰德指数（ARI）
 *   - 多随机种子重启、K 值扫描、初始化方式对照
 *
 * 纯 JavaScript，无第三方依赖；浏览器与 Node 共用。
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.KM = api;
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  const EPS = 1e-12;

  function distance2(a, b) {
    let sum = 0;
    for (let i = 0; i < a.length; i += 1) {
      const diff = a[i] - b[i];
      sum += diff * diff;
    }
    return sum;
  }

  function meanVector(vectors) {
    const dimension = vectors[0].length;
    const mean = new Array(dimension).fill(0);
    for (const vector of vectors) {
      for (let i = 0; i < dimension; i += 1) mean[i] += vector[i];
    }
    return mean.map((value) => value / vectors.length);
  }

  // 固定种子的 PRNG，保证“同一组参数 + 同一种子”可复现。
  function mulberry32(seed) {
    let state = seed >>> 0;
    return function random() {
      state += 0x6d2b79f5;
      let value = state;
      value = Math.imul(value ^ (value >>> 15), value | 1);
      value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
      return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
    };
  }

  function pickDistinctIndices(count, k, rng) {
    if (k > count) throw new Error('簇数不能超过样本数');
    const indices = Array.from({ length: count }, (_, index) => index);
    // Fisher–Yates 只洗前 k 个位置，够用且开销小。
    for (let i = 0; i < k; i += 1) {
      const j = i + Math.floor(rng() * (count - i));
      [indices[i], indices[j]] = [indices[j], indices[i]];
    }
    return indices.slice(0, k);
  }

  function randomCenters(points, k, rng) {
    return pickDistinctIndices(points.length, k, rng).map((index) => points[index].slice());
  }

  // k-means++：第一个中心随机，后续中心以 D(x)^2 的概率偏向远离已有中心的点。
  function kmeansPlusPlus(points, k, rng) {
    if (k > points.length) throw new Error('簇数不能超过样本数');
    const chosen = [Math.floor(rng() * points.length)];
    const minDistances = points.map((point) => distance2(point, points[chosen[0]]));

    while (chosen.length < k) {
      let total = 0;
      for (let i = 0; i < points.length; i += 1) total += minDistances[i];
      let index = -1;
      if (!(total > EPS)) {
        // 所有点都和已选中心重合时，退回随机选择尚未使用的点。
        const available = [];
        for (let i = 0; i < points.length; i += 1) if (!chosen.includes(i)) available.push(i);
        index = available[Math.floor(rng() * available.length)];
      } else {
        let target = rng() * total;
        for (let i = 0; i < points.length; i += 1) {
          target -= minDistances[i];
          if (target <= 0) {
            index = i;
            break;
          }
        }
        if (index < 0) index = points.length - 1;
      }
      if (index < 0 || chosen.includes(index)) {
        // 极小概率的数值兜底：找第一个未使用的点。
        index = points.findIndex((_, i) => !chosen.includes(i));
      }
      chosen.push(index);
      for (let i = 0; i < points.length; i += 1) {
        minDistances[i] = Math.min(minDistances[i], distance2(points[i], points[index]));
      }
    }
    return chosen.map((index) => points[index].slice());
  }

  function initCenters(points, k, method, seed) {
    const rng = mulberry32(seed);
    if (method === 'random') return randomCenters(points, k, rng);
    if (method === 'kmeans++') return kmeansPlusPlus(points, k, rng);
    throw new Error('未知初始化方式：' + method);
  }

  // 把每个点分配给最近的中心；平局取编号较小的中心，保证可复现。
  function assign(points, centers) {
    const labels = new Array(points.length);
    for (let i = 0; i < points.length; i += 1) {
      let best = 0;
      let bestDistance = distance2(points[i], centers[0]);
      for (let j = 1; j < centers.length; j += 1) {
        const distance = distance2(points[i], centers[j]);
        if (distance < bestDistance) {
          bestDistance = distance;
          best = j;
        }
      }
      labels[i] = best;
    }
    return labels;
  }

  // 每个簇用成员均值更新中心；空簇保留上一轮中心（不会出现 NaN）。
  function updateCenters(points, labels, centers) {
    const k = centers.length;
    const sums = centers.map(() => new Array(points[0].length).fill(0));
    const counts = new Array(k).fill(0);
    for (let i = 0; i < points.length; i += 1) {
      const label = labels[i];
      counts[label] += 1;
      for (let d = 0; d < points[i].length; d += 1) sums[label][d] += points[i][d];
    }
    return centers.map((center, index) => {
      if (!counts[index]) return center.slice();
      return sums[index].map((value) => value / counts[index]);
    });
  }

  function inertiaOf(points, centers, labels) {
    let total = 0;
    for (let i = 0; i < points.length; i += 1) total += distance2(points[i], centers[labels[i]]);
    return total;
  }

  function sameLabels(a, b) {
    if (!a || a.length !== b.length) return false;
    for (let i = 0; i < a.length; i += 1) if (a[i] !== b[i]) return false;
    return true;
  }

  function maxCenterMove(previous, next) {
    let max = 0;
    for (let i = 0; i < previous.length; i += 1) {
      max = Math.max(max, Math.sqrt(distance2(previous[i], next[i])));
    }
    return max;
  }

  /*
   * 运行一次 K-means，返回完整历史。
   *
   * 状态序列：
   *   history[0] = 初始中心 + 初始分配；
   *   history[t] = 第 t 次“均值更新 + 重新分配”之后的状态。
   * 即使更新后分配不变，也会记录一帧最终中心，保证动画的最后一帧
   * 与返回的 centers / inertia 完全一致。
   */
  function run(points, k, options = {}) {
    if (!Array.isArray(points) || points.length === 0) throw new Error('样本不能为空');
    if (!Number.isInteger(k) || k < 1 || k > points.length) throw new Error('K 必须是 1 到样本数之间的整数');
    const method = options.init || 'kmeans++';
    const maxIter = options.maxIter === undefined ? 100 : options.maxIter;
    const seed = options.seed === undefined ? 1 : options.seed;

    let centers = initCenters(points, k, method, seed);
    let labels = assign(points, centers);
    const history = [
      {
        iteration: 0,
        centers: centers.map((center) => center.slice()),
        labels: labels.slice(),
        inertia: inertiaOf(points, centers, labels),
      },
    ];
    let converged = false;

    for (let iteration = 1; iteration <= maxIter; iteration += 1) {
      const nextCenters = updateCenters(points, labels, centers);
      const moved = maxCenterMove(centers, nextCenters);
      const nextLabels = assign(points, nextCenters);
      history.push({
        iteration,
        centers: nextCenters.map((center) => center.slice()),
        labels: nextLabels.slice(),
        inertia: inertiaOf(points, nextCenters, nextLabels),
      });
      const unchanged = sameLabels(labels, nextLabels);
      centers = nextCenters;
      labels = nextLabels;
      if (unchanged || moved < 1e-10) {
        converged = true;
        break;
      }
    }

    return {
      k,
      init: method,
      seed,
      centers: centers.map((center) => center.slice()),
      labels: labels.slice(),
      inertia: inertiaOf(points, centers, labels),
      history,
      iterations: Math.max(0, history.length - 1),
      converged,
    };
  }

  function clusterSizes(labels, k) {
    const sizes = new Array(k).fill(0);
    for (const label of labels) sizes[label] += 1;
    return sizes;
  }

  /*
   * 轮廓系数：a(i) 为同簇平均距离，b(i) 为最近其他簇平均距离，
   * s(i) = (b - a) / max(a, b)。单点簇记 0。
   */
  function silhouette(points, labels) {
    const n = points.length;
    const k = Math.max(...labels) + 1;
    if (k < 2 || n < 2) return null;
    const groups = Array.from({ length: k }, () => []);
    for (let i = 0; i < n; i += 1) groups[labels[i]].push(i);

    let total = 0;
    for (let i = 0; i < n; i += 1) {
      const own = groups[labels[i]];
      let a = 0;
      if (own.length > 1) {
        for (const j of own) if (j !== i) a += Math.sqrt(distance2(points[i], points[j]));
        a /= own.length - 1;
      }
      let b = Infinity;
      for (let c = 0; c < k; c += 1) {
        if (c === labels[i] || !groups[c].length) continue;
        let average = 0;
        for (const j of groups[c]) average += Math.sqrt(distance2(points[i], points[j]));
        average /= groups[c].length;
        b = Math.min(b, average);
      }
      if (!Number.isFinite(b) || own.length === 1) {
        total += 0;
      } else {
        const denominator = Math.max(a, b);
        total += denominator > EPS ? (b - a) / denominator : 0;
      }
    }
    return total / n;
  }

  function choose2(n) {
    return (n * (n - 1)) / 2;
  }

  // 调整兰德指数：评价两次划分的一致性；忽略标签 -1（噪声/无标签）。
  function adjustedRandIndex(trueLabels, predictedLabels, ignore = null) {
    if (trueLabels.length !== predictedLabels.length) throw new Error('两个标签数组长度不一致');
    const pairs = [];
    for (let i = 0; i < trueLabels.length; i += 1) {
      if (ignore !== null && trueLabels[i] === ignore) continue;
      pairs.push([trueLabels[i], predictedLabels[i]]);
    }
    const n = pairs.length;
    if (n < 2) return null;

    const trueMap = new Map();
    const predMap = new Map();
    const joint = new Map();
    for (const [a, b] of pairs) {
      trueMap.set(a, (trueMap.get(a) || 0) + 1);
      predMap.set(b, (predMap.get(b) || 0) + 1);
      const key = a + '\u0001' + b;
      joint.set(key, (joint.get(key) || 0) + 1);
    }
    let jointSum = 0;
    for (const count of joint.values()) jointSum += choose2(count);
    let trueSum = 0;
    for (const count of trueMap.values()) trueSum += choose2(count);
    let predSum = 0;
    for (const count of predMap.values()) predSum += choose2(count);
    const total = choose2(n);
    if (total === 0) return null;
    const expected = (trueSum * predSum) / total;
    const maximum = (trueSum + predSum) / 2;
    if (Math.abs(maximum - expected) < EPS) return 1;
    return (jointSum - expected) / (maximum - expected);
  }

  function summary(values) {
    const sorted = values.slice().sort((a, b) => a - b);
    const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
    return {
      mean,
      median: sorted[Math.floor(sorted.length / 2)],
      best: sorted[0],
      worst: sorted[sorted.length - 1],
      values: values.slice(),
    };
  }

  // 多次随机种子重启，按惯性选最好的一次。
  function bestOf(points, k, options = {}) {
    const seeds = options.seeds === undefined ? 20 : options.seeds;
    const init = options.init || 'kmeans++';
    const runs = [];
    for (let seed = 1; seed <= seeds; seed += 1) {
      runs.push(run(points, k, { init, seed, maxIter: options.maxIter }));
    }
    runs.sort((a, b) => a.inertia - b.inertia || a.iterations - b.iterations);
    return { best: runs[0], runs, stats: summary(runs.map((item) => item.inertia)) };
  }

  // 扫描 K=2..kMax，返回每个 K 的最优惯性、轮廓系数和迭代次数。
  function scanK(points, kMax, options = {}) {
    const seeds = options.seeds === undefined ? 12 : options.seeds;
    const rows = [];
    for (let k = 2; k <= kMax; k += 1) {
      const result = bestOf(points, k, { seeds, init: 'kmeans++', maxIter: options.maxIter });
      rows.push({
        k,
        inertia: result.best.inertia,
        silhouette: silhouette(points, result.best.labels),
        iterations: result.best.iterations,
        labels: result.best.labels,
        centers: result.best.centers,
      });
    }
    return rows;
  }

  // 对照随机初始化与 k-means++：每个种子都记录惯性、迭代次数、是否收敛。
  function compareInit(points, k, seeds = 30) {
    const collect = (init) => {
      const rows = [];
      for (let seed = 1; seed <= seeds; seed += 1) {
        const result = run(points, k, { init, seed });
        rows.push({
          seed,
          inertia: result.inertia,
          iterations: result.iterations,
          converged: result.converged,
        });
      }
      return {
        rows,
        inertia: summary(rows.map((row) => row.inertia)),
        iterations: summary(rows.map((row) => row.iterations)),
      };
    };
    return { random: collect('random'), kmeanspp: collect('kmeans++'), seeds };
  }

  function countWithinRadius(points, centers, radius) {
    let count = 0;
    for (const point of points) {
      const nearest = Math.min(...centers.map((center) => Math.sqrt(distance2(point, center))));
      if (nearest <= radius) count += 1;
    }
    return count;
  }

  return {
    distance2,
    mulberry32,
    initCenters,
    randomCenters,
    kmeansPlusPlus,
    assign,
    updateCenters,
    inertiaOf,
    run,
    clusterSizes,
    silhouette,
    adjustedRandIndex,
    bestOf,
    scanK,
    compareInit,
    countWithinRadius,
    meanVector,
  };
});
