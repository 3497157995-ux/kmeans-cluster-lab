/*
 * K-means 算法自检。
 * 运行：node tests/test.cjs
 *
 * 覆盖：初始化、分配、均值更新、历史一致性、惯性单调性、
 * 轮廓系数、ARI、K 值扫描、初始化稳定性、场景反例。
 */
'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const KM = require('../js/kmeans.js');

const sandbox = { window: {} };
vm.createContext(sandbox);
vm.runInContext(
  fs.readFileSync(path.join(__dirname, '..', 'data', 'points.js'), 'utf8'),
  sandbox
);
const DATA = sandbox.window.KM_DATA;

const campusObjects = DATA.campus;
const campus = campusObjects.map((p) => [p.x, p.y]);
const campusZones = campusObjects.map((p) => p.zone);
const stores = DATA.stores;
const rings = DATA.rings.map((row) => row.x);
const ringLabels = DATA.rings.map((row) => row.label);

let passed = 0;
const failures = [];

function test(name, fn) {
  try {
    fn();
    passed += 1;
    console.log('  ✓ ' + name);
  } catch (error) {
    failures.push({ name, error });
    console.log('  ✗ ' + name);
  }
}

function close(actual, expected, tolerance, label) {
  assert.ok(
    Math.abs(actual - expected) <= tolerance,
    `${label || 'value'}: expected ${expected}, got ${actual}`
  );
}

function varCount(labels) {
  return new Set(labels).size;
}

console.log('\n[1] 数据完整性');
test('校园数据 182 点、5 个功能区 + 8 个噪声点', () => {
  assert.strictEqual(campus.length, 182);
  const counts = {};
  for (const zone of campusZones) counts[zone] = (counts[zone] || 0) + 1;
  assert.deepStrictEqual(counts, { '-1': 8, 0: 42, 1: 42, 2: 34, 3: 28, 4: 28 });
  assert.strictEqual(DATA.zones.length, 5);
});
test('门店 40 点、同心环 40 点且两类均衡', () => {
  assert.strictEqual(stores.length, 40);
  assert.strictEqual(rings.length, 40);
  assert.strictEqual(ringLabels.filter((label) => label === 0).length, 20);
  assert.strictEqual(ringLabels.filter((label) => label === 1).length, 20);
});

console.log('\n[2] 初始化');
test('随机初始化选出 K 个不同的样本点', () => {
  const rng = KM.mulberry32(7);
  const centers = KM.randomCenters(campus, 5, rng);
  assert.strictEqual(centers.length, 5);
  const keys = new Set(centers.map((center) => JSON.stringify(center)));
  assert.strictEqual(keys.size, 5);
});
test('k-means++ 也选出 K 个不同的样本点', () => {
  const rng = KM.mulberry32(7);
  const centers = KM.kmeansPlusPlus(campus, 5, rng);
  assert.strictEqual(centers.length, 5);
  const keys = new Set(centers.map((center) => JSON.stringify(center)));
  assert.strictEqual(keys.size, 5);
});
test('同一随机种子可复现', () => {
  const a = KM.run(campus, 5, { init: 'kmeans++', seed: 42 });
  const b = KM.run(campus, 5, { init: 'kmeans++', seed: 42 });
  assert.strictEqual(JSON.stringify(a.centers), JSON.stringify(b.centers));
  assert.strictEqual(JSON.stringify(a.labels), JSON.stringify(b.labels));
});

console.log('\n[3] 迭代与收敛');
const best = KM.bestOf(campus, 5, { seeds: 30 }).best;
test('K=5 最优运行得到 5 个簇', () => {
  assert.strictEqual(best.centers.length, 5);
  assert.strictEqual(best.labels.length, 182);
  assert.strictEqual(varCount(best.labels), 5);
});
test('返回的惯性等于逐点距离平方和', () => {
  const manual = campus.reduce(
    (sum, point, index) => sum + KM.distance2(point, best.centers[best.labels[index]]),
    0
  );
  close(best.inertia, manual, 1e-9, 'inertia');
});
test('历史最后帧与返回的中心 / 标签一致', () => {
  const last = best.history[best.history.length - 1];
  assert.deepStrictEqual(last.centers, best.centers);
  assert.deepStrictEqual(last.labels, best.labels);
  close(last.inertia, best.inertia, 1e-9, 'last inertia');
});
test('每轮惯性单调不增', () => {
  for (let i = 1; i < best.history.length; i += 1) {
    assert.ok(
      best.history[i].inertia <= best.history[i - 1].inertia + 1e-9,
      `iteration ${i}: ${best.history[i - 1].inertia} -> ${best.history[i].inertia}`
    );
  }
});
test('每个点确实分给最近中心', () => {
  for (let i = 0; i < campus.length; i += 1) {
    const label = best.labels[i];
    const own = KM.distance2(campus[i], best.centers[label]);
    for (let c = 0; c < best.centers.length; c += 1) {
      assert.ok(own <= KM.distance2(campus[i], best.centers[c]) + 1e-9);
    }
  }
});
test('非空簇中心等于成员均值', () => {
  for (let c = 0; c < best.centers.length; c += 1) {
    const members = campus.filter((_, index) => best.labels[index] === c);
    if (!members.length) continue;
    const mean = KM.meanVector(members);
    close(mean[0], best.centers[c][0], 1e-9, `center ${c} x`);
    close(mean[1], best.centers[c][1], 1e-9, `center ${c} y`);
  }
});
test('空簇保留上一轮中心，不产生 NaN', () => {
  const centers = KM.updateCenters([[0, 0], [1, 0], [10, 10]], [0, 0, 0], [[0, 0], [5, 5]]);
  assert.deepStrictEqual(centers, [[3.6666666666666665, 3.3333333333333335], [5, 5]]);
});

console.log('\n[4] 聚类质量指标');
test('K=5 的轮廓系数约 0.640', () => {
  close(KM.silhouette(campus, best.labels), 0.6401, 0.002, 'silhouette');
});
test('K=5 的 ARI 约 0.987', () => {
  close(KM.adjustedRandIndex(campusZones, best.labels, -1), 0.9874, 0.002, 'ARI');
});
test('轮廓系数在 [-1, 1]，K=1 返回 null', () => {
  const value = KM.silhouette(campus, best.labels);
  assert.ok(value >= -1 && value <= 1);
  assert.strictEqual(KM.silhouette(campus, new Array(campus.length).fill(0)), null);
});
test('ARI 对标签置换不变，完全一致时为 1', () => {
  assert.strictEqual(KM.adjustedRandIndex([0, 1, 2, 0], [2, 0, 1, 2]), 1);
  assert.strictEqual(KM.adjustedRandIndex([0, 0, 1, 1], [1, 1, 0, 0]), 1);
  assert.strictEqual(KM.adjustedRandIndex([0, 1, 0, 1], [0, 1, 0, 1]), 1);
});

console.log('\n[5] K 值扫描');
const scan = KM.scanK(campus, 8, { seeds: 12 }).map((row) => ({
  ...row,
  ari: KM.adjustedRandIndex(campusZones, row.labels, -1),
}));
test('扫描包含 K=2..8', () => {
  assert.deepStrictEqual(scan.map((row) => row.k), [2, 3, 4, 5, 6, 7, 8]);
});
test('惯性随 K 增大而下降', () => {
  for (let i = 1; i < scan.length; i += 1) {
    assert.ok(scan[i].inertia < scan[i - 1].inertia, `K=${scan[i].k}`);
  }
});
test('K=5 的轮廓系数最高', () => {
  const peak = scan.reduce((a, b) => (b.silhouette > a.silhouette ? b : a), scan[0]);
  assert.strictEqual(peak.k, 5);
  close(peak.silhouette, 0.6401, 0.002, 'peak silhouette');
});
test('K=5 的 ARI 最高', () => {
  const peak = scan.reduce((a, b) => (b.ari > a.ari ? b : a), scan[0]);
  assert.strictEqual(peak.k, 5);
  close(peak.ari, 0.9874, 0.002, 'peak ARI');
});

console.log('\n[6] 初始化方式对照');
const compare = KM.compareInit(campus, 5, 50);
test('k-means++ 的平均/最差惯性优于随机初始化', () => {
  assert.ok(compare.kmeanspp.inertia.mean < compare.random.inertia.mean);
  assert.ok(compare.kmeanspp.inertia.worst < compare.random.inertia.worst);
});
test('k-means++ 的较差运行次数更少', () => {
  const bestInertia = Math.min(compare.random.inertia.best, compare.kmeanspp.inertia.best);
  const badRandom = compare.random.rows.filter((row) => row.inertia > bestInertia * 1.15).length;
  const badPlus = compare.kmeanspp.rows.filter((row) => row.inertia > bestInertia * 1.15).length;
  assert.ok(badPlus < badRandom, `random ${badRandom}, plus ${badPlus}`);
});

console.log('\n[7] 场景对照与覆盖率');
test('门店 K=3 的惯性约 4.217、轮廓系数约 0.771', () => {
  const model = KM.bestOf(stores, 3, { seeds: 20 }).best;
  close(model.inertia, 4.2169, 0.01, 'stores inertia');
  close(KM.silhouette(stores, model.labels), 0.771, 0.01, 'stores silhouette');
});
test('同心环 K=2 是 K-means 的反例（ARI 接近 0）', () => {
  const model = KM.bestOf(rings, 2, { seeds: 20 }).best;
  assert.ok(KM.adjustedRandIndex(ringLabels, model.labels) < 0.05);
});
test('覆盖半径统计正确', () => {
  const centers = [[0, 0], [10, 10]];
  const points = [[0, 0], [1, 0], [9, 10], [20, 20]];
  assert.strictEqual(KM.countWithinRadius(points, centers, 2), 3);
});

console.log('\n[8] 输入校验');
test('非法 K / 空样本会报错', () => {
  assert.throws(() => KM.run([], 2), /样本不能为空/);
  assert.throws(() => KM.run(campus, 0), /K 必须是/);
  assert.throws(() => KM.run(campus, 999), /K 必须是/);
  assert.throws(() => KM.initCenters(campus, 5, 'nope', 1), /未知初始化方式/);
});

console.log(`\n结果：${passed} 项通过，${failures.length} 项失败`);
if (failures.length) {
  for (const failure of failures) {
    console.error('\n✗ ' + failure.name);
    console.error(failure.error.stack || failure.error.message);
  }
  process.exit(1);
}
console.log('全部 K-means 自检通过。');
