/*
 * app.js — 把数据、K-means 引擎和界面接起来。
 *
 * 页面状态：
 *   scenario / k / init / seed → 一次 K-means 运行（run）
 *   run.history                → 可逐步回放的迭代轨迹
 *   step                       → 当前展示到第几帧
 *
 * 任何参数变化都会重新运行模型；单步/播放只切换历史帧，不重新训练。
 */
(function () {
  'use strict';

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
  const SVG_NS = 'http://www.w3.org/2000/svg';

  const CLUSTER_COLORS = [
    '#2563eb', '#e76f51', '#2a9d8f', '#e9a23b', '#7c3aed',
    '#d946ef', '#0ea5e9', '#84cc16',
  ];
  const ZONE_COLORS = ['#2563eb', '#e76f51', '#2a9d8f', '#e9a23b', '#7c3aed'];

  const SCENARIOS = {
    campus: {
      k: 5,
      title: '校园需求点与投放中心',
      short: '校园需求点',
      note: '固定种子 20261208 生成的 182 个二维需求点：5 个功能区 + 8 个散点。K-means 只使用坐标。',
      sub: '每个点是一名学生的用车需求；颜色表示当前簇。点击点查看归属，拖动 K 观察片区如何重组。',
      unit: '需求点',
      center: '投放点',
    },
    stores: {
      k: 3,
      title: '门店位置与配送中心',
      short: '课程门店',
      note: '来自课程第 5 章 data.json 的 40 个归一化门店坐标，没有真实标签。',
      sub: '40 个门店坐标，K=3 对应 3 支配送队。K-means 只看坐标，不看门店属性。',
      unit: '门店',
      center: '配送中心',
    },
    rings: {
      k: 2,
      title: '同心环与 K-means 的边界',
      short: '同心环',
      note: '来自课程第 5 章 data.json 的同心环数据；两类标签仅用于评估，不参与训练。',
      sub: '两类数据呈内外环结构。K-means 用直线边界切分空间，无法把环完整分开。',
      unit: '样本',
      center: '中心',
    },
  };

  const state = {
    scenario: 'campus',
    points: [],
    vectors: [],
    labels: null,
    k: 5,
    init: 'kmeans++',
    seed: 8,
    run: null,
    step: 0,
    playing: false,
    timer: null,
    showTruth: false,
    showLines: true,
    highlightCluster: null,
    selected: null,
    radiusFraction: 0.16,
    view: 'workbench',
    scanCache: {},
    initCache: {},
    bestCache: {},
    scenarioStats: null,
    diagReady: false,
  };

  /* ------------------------------------------------------------------ *
   * 小工具
   * ------------------------------------------------------------------ */
  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function svgElement(tag, attrs = {}, text) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function fmt(value, digits = 3) {
    if (value === null || value === undefined || !Number.isFinite(value)) return '—';
    return value.toFixed(digits);
  }

  function pct(value, digits = 1) {
    if (value === null || value === undefined || !Number.isFinite(value)) return '—';
    return (value * 100).toFixed(digits) + '%';
  }

  function colorFor(index) {
    return CLUSTER_COLORS[index % CLUSTER_COLORS.length];
  }

  // 真实分区模式下让簇的颜色跟随“该簇的主要真实区”，
  // 避免出现“C1 是蓝色、但教学区是珊瑚色”的双色混淆。
  function clusterDisplayColor(cluster, majorities = null) {
    if (state.showTruth && hasTruth()) {
      const maps = majorities || clusterMajorityZones();
      const item = maps[cluster];
      if (item && item.zone !== null) return ZONE_COLORS[item.zone % ZONE_COLORS.length];
      return '#b9b09f';
    }
    return colorFor(cluster);
  }

  function hexToRgba(hex, alpha) {
    const value = hex.replace('#', '');
    const r = parseInt(value.slice(0, 2), 16);
    const g = parseInt(value.slice(2, 4), 16);
    const b = parseInt(value.slice(4, 6), 16);
    return `rgba(${r}, ${g}, ${b}, ${alpha})`;
  }

  function zoneName(zone) {
    if (zone === null || zone === undefined || zone < 0) return '无标签';
    if (state.scenario === 'campus') return window.KM_DATA.zones[zone] || `区 ${zone}`;
    if (state.scenario === 'rings') return zone === 0 ? '环 A' : '环 B';
    return `类别 ${zone}`;
  }

  function scenarioPoints(name) {
    const data = window.KM_DATA;
    if (name === 'campus') {
      return data.campus.map((point, index) => ({
        id: index,
        x: [point.x, point.y],
        zone: point.zone,
      }));
    }
    if (name === 'stores') {
      return data.stores.map((point, index) => ({
        id: index,
        x: [point[0], point[1]],
        zone: null,
      }));
    }
    if (name === 'rings') {
      return data.rings.map((row, index) => ({
        id: index,
        x: [row.x[0], row.x[1]],
        zone: row.label,
      }));
    }
    throw new Error('未知场景：' + name);
  }

  function truthLabels(name) {
    if (name === 'stores') return null;
    return scenarioPoints(name).map((point) => point.zone);
  }

  function hasTruth() {
    return state.scenario !== 'stores';
  }

  function sizesText(sizes) {
    return sizes.join(' / ');
  }

  function clusterMajorityZones() {
    if (!hasTruth() || !state.run) return [];
    const frame = currentFrame();
    const counts = Array.from({ length: state.k }, () => new Map());
    for (let i = 0; i < state.points.length; i += 1) {
      const zone = state.points[i].zone;
      if (zone === null || zone < 0) continue;
      const label = frame.labels[i];
      counts[label].set(zone, (counts[label].get(zone) || 0) + 1);
    }
    return counts.map((map) => {
      let bestZone = null;
      let bestCount = 0;
      let total = 0;
      for (const [zone, count] of map) {
        total += count;
        if (count > bestCount) {
          bestZone = zone;
          bestCount = count;
        }
      }
      return { zone: bestZone, count: bestCount, total };
    });
  }

  function currentFrame() {
    return state.run.history[state.step];
  }

  function boundsOf(points) {
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (const point of points) {
      minX = Math.min(minX, point.x[0]);
      maxX = Math.max(maxX, point.x[0]);
      minY = Math.min(minY, point.x[1]);
      maxY = Math.max(maxY, point.x[1]);
    }
    const spanX = Math.max(maxX - minX, 1e-6);
    const spanY = Math.max(maxY - minY, 1e-6);
    const padX = spanX * 0.08;
    const padY = spanY * 0.08;
    return {
      minX: minX - padX,
      maxX: maxX + padX,
      minY: minY - padY,
      maxY: maxY + padY,
    };
  }

  function projection(width, height, bounds) {
    const pad = { left: 40, right: 16, top: 16, bottom: 30 };
    const plotW = Math.max(10, width - pad.left - pad.right);
    const plotH = Math.max(10, height - pad.top - pad.bottom);
    const x = (value) => pad.left + ((value - bounds.minX) / (bounds.maxX - bounds.minX)) * plotW;
    const y = (value) => pad.top + ((bounds.maxY - value) / (bounds.maxY - bounds.minY)) * plotH;
    const invX = (px) => bounds.minX + ((px - pad.left) / plotW) * (bounds.maxX - bounds.minX);
    const invY = (py) => bounds.maxY - ((py - pad.top) / plotH) * (bounds.maxY - bounds.minY);
    return { pad, plotW, plotH, x, y, invX, invY };
  }

  function niceStep(span) {
    const raw = span / 6;
    const candidates = [0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1, 2];
    return candidates.find((value) => value >= raw) || candidates[candidates.length - 1];
  }

  /* ------------------------------------------------------------------ *
   * 计算
   * ------------------------------------------------------------------ */
  function bestForCurrent() {
    const key = `${state.scenario}-${state.k}-${state.init}`;
    if (!state.bestCache[key]) {
      state.bestCache[key] = KM.bestOf(state.vectors, state.k, {
        init: state.init,
        seeds: 12,
      });
    }
    return state.bestCache[key];
  }

  function runModel(keepSeed = false) {
    stopPlay();
    const best = bestForCurrent();
    if (!keepSeed) {
      state.seed = best.best.seed;
      state.run = best.best;
    } else {
      state.run = KM.run(state.vectors, state.k, { init: state.init, seed: state.seed });
    }
    state.step = state.run.history.length - 1;
    state.highlightCluster = null;
  }

  function getScan(scenario) {
    if (state.scanCache[scenario]) return state.scanCache[scenario];
    const objects = scenarioPoints(scenario);
    const points = objects.map((point) => point.x);
    const truth = truthLabels(scenario);
    const rows = KM.scanK(points, 8, { seeds: 12 });
    if (truth) {
      rows.forEach((row) => {
        row.ari = KM.adjustedRandIndex(truth, row.labels, scenario === 'campus' ? -1 : null);
      });
    }
    state.scanCache[scenario] = rows;
    return rows;
  }

  function getInitCompare(scenario, k) {
    const key = `${scenario}-${k}`;
    if (!state.initCache[key]) {
      const points = scenarioPoints(scenario).map((point) => point.x);
      state.initCache[key] = KM.compareInit(points, k, 50);
    }
    return state.initCache[key];
  }

  function getScenarioStats() {
    if (state.scenarioStats) return state.scenarioStats;
    const configs = [
      ['campus', 5],
      ['stores', 3],
      ['rings', 2],
    ];
    state.scenarioStats = configs.map(([name, k]) => {
      const objects = scenarioPoints(name);
      const points = objects.map((point) => point.x);
      const truth = truthLabels(name);
      const best = KM.bestOf(points, k, { seeds: 20 }).best;
      return {
        name,
        k,
        n: points.length,
        inertia: best.inertia,
        silhouette: KM.silhouette(points, best.labels),
        ari: truth ? KM.adjustedRandIndex(truth, best.labels, name === 'campus' ? -1 : null) : null,
      };
    });
    return state.scenarioStats;
  }

  function silhouetteOfCurrent() {
    const frame = currentFrame();
    return KM.silhouette(state.vectors, frame.labels);
  }

  function ariOfCurrent() {
    if (!hasTruth()) return null;
    const frame = currentFrame();
    return KM.adjustedRandIndex(state.labels, frame.labels, state.scenario === 'campus' ? -1 : null);
  }

  function coverageInfo() {
    const frame = currentFrame();
    const bounds = boundsOf(state.points);
    const diagonal = Math.hypot(bounds.maxX - bounds.minX, bounds.maxY - bounds.minY);
    const radius = state.radiusFraction * diagonal;
    const covered = KM.countWithinRadius(state.vectors, frame.centers, radius);
    return { radius, diagonal, covered, total: state.points.length, ratio: covered / state.points.length };
  }

  /* ------------------------------------------------------------------ *
   * 场景切换
   * ------------------------------------------------------------------ */
  function switchScenario(name) {
    if (!SCENARIOS[name]) return;
    state.scenario = name;
    state.points = scenarioPoints(name);
    state.vectors = state.points.map((point) => point.x);
    state.labels = truthLabels(name);
    state.k = SCENARIOS[name].k;
    state.init = 'kmeans++';
    state.showTruth = false;
    state.selected = null;
    state.highlightCluster = null;
    state.radiusFraction = name === 'campus' ? 0.16 : 0.12;
    getScan(name);
    runModel();
    renderAll();
    requestAnimationFrame(drawMap);
  }

  function resetAll() {
    state.init = 'kmeans++';
    state.showTruth = false;
    state.showLines = true;
    state.selected = null;
    state.highlightCluster = null;
    state.k = SCENARIOS[state.scenario].k;
    state.radiusFraction = state.scenario === 'campus' ? 0.16 : 0.12;
    runModel();
    renderAll();
    requestAnimationFrame(drawMap);
  }

  /* ------------------------------------------------------------------ *
   * 地图绘制
   * ------------------------------------------------------------------ */
  function drawMap() {
    const canvas = $('#mapCanvas');
    if (!canvas || !state.run) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width < 20 || rect.height < 20) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (canvas.width !== Math.round(rect.width * dpr) || canvas.height !== Math.round(rect.height * dpr)) {
      canvas.width = Math.round(rect.width * dpr);
      canvas.height = Math.round(rect.height * dpr);
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, rect.width, rect.height);

    const width = rect.width;
    const height = rect.height;
    const bounds = boundsOf(state.points);
    const project = projection(width, height, bounds);
    const frame = currentFrame();
    const previous = state.step > 0 ? state.run.history[state.step - 1] : null;
    const sizes = KM.clusterSizes(frame.labels, state.k);
    const coverage = hasTruth() || state.scenario === 'stores' ? coverageInfo() : null;
    const majorities = state.showTruth && hasTruth() ? clusterMajorityZones() : null;
    const paint = (cluster) => clusterDisplayColor(cluster, majorities);

    ctx.fillStyle = '#fbf7ee';
    ctx.fillRect(0, 0, width, height);

    // 1) 背景：最近中心形成的 Voronoi 区域。用低透明度块状填充，
    //    不引入几何库，也足够看出“直线边界”的形状。
    const cell = 6;
    for (let px = project.pad.left; px < width - project.pad.right; px += cell) {
      for (let py = project.pad.top; py < height - project.pad.bottom; py += cell) {
        const x = project.invX(px + cell / 2);
        const y = project.invY(py + cell / 2);
        let best = 0;
        let bestDistance = KM.distance2([x, y], frame.centers[0]);
        for (let c = 1; c < state.k; c += 1) {
          const distance = KM.distance2([x, y], frame.centers[c]);
          if (distance < bestDistance) {
            bestDistance = distance;
            best = c;
          }
        }
        ctx.fillStyle = hexToRgba(paint(best), 0.055);
        ctx.fillRect(px, py, cell, cell);
      }
    }

    // 2) 网格与坐标轴
    const step = niceStep(Math.max(bounds.maxX - bounds.minX, bounds.maxY - bounds.minY));
    ctx.lineWidth = 1;
    ctx.font = '9px ' + getComputedStyle(document.body).fontFamily;
    ctx.fillStyle = '#98a2b3';
    ctx.strokeStyle = '#eee7da';
    const startX = Math.ceil(bounds.minX / step) * step;
    for (let value = startX; value <= bounds.maxX; value += step) {
      const px = project.x(value);
      ctx.beginPath();
      ctx.moveTo(px, project.pad.top);
      ctx.lineTo(px, height - project.pad.bottom);
      ctx.stroke();
      ctx.fillText(value.toFixed(step < 0.1 ? 2 : 1), px - 8, height - 12);
    }
    const startY = Math.ceil(bounds.minY / step) * step;
    for (let value = startY; value <= bounds.maxY; value += step) {
      const py = project.y(value);
      ctx.beginPath();
      ctx.moveTo(project.pad.left, py);
      ctx.lineTo(width - project.pad.right, py);
      ctx.stroke();
      ctx.fillText(value.toFixed(step < 0.1 ? 2 : 1), 6, py + 3);
    }
    ctx.strokeStyle = '#ddd3c2';
    ctx.beginPath();
    ctx.moveTo(project.pad.left, height - project.pad.bottom);
    ctx.lineTo(width - project.pad.right, height - project.pad.bottom);
    ctx.moveTo(project.pad.left, project.pad.top);
    ctx.lineTo(project.pad.left, height - project.pad.bottom);
    ctx.stroke();
    ctx.fillStyle = '#8d8375';
    ctx.font = '10px ' + getComputedStyle(document.body).fontFamily;

    // 3) 覆盖半径（虚线圆）
    if (coverage && state.scenario !== 'rings') {
      const radius = coverage.radius;
      const rx = (radius / (bounds.maxX - bounds.minX)) * project.plotW;
      const ry = (radius / (bounds.maxY - bounds.minY)) * project.plotH;
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 1;
      for (let c = 0; c < state.k; c += 1) {
        ctx.strokeStyle = hexToRgba(paint(c), 0.45);
        ctx.beginPath();
        ctx.ellipse(project.x(frame.centers[c][0]), project.y(frame.centers[c][1]), rx, ry, 0, 0, Math.PI * 2);
        ctx.stroke();
      }
      ctx.restore();
    }

    // 4) 真实分区标签（仅评估模式；同心环的两类均值几乎重合，跳过）
    if (state.showTruth && hasTruth() && state.scenario !== 'rings') {
      const groups = new Map();
      for (const point of state.points) {
        if (point.zone === null || point.zone < 0) continue;
        if (!groups.has(point.zone)) groups.set(point.zone, []);
        groups.get(point.zone).push(point.x);
      }
      ctx.save();
      ctx.font = '11px ' + getComputedStyle(document.body).fontFamily;
      ctx.textAlign = 'center';
      for (const [zone, vectors] of groups) {
        const mean = KM.meanVector(vectors);
        const label = zoneName(zone);
        const px = project.x(mean[0]);
        const py = project.y(mean[1]);
        ctx.strokeStyle = 'rgba(251, 247, 238, 0.92)';
        ctx.lineWidth = 4;
        ctx.strokeText(label, px, py);
        ctx.fillStyle = hexToRgba(ZONE_COLORS[zone % ZONE_COLORS.length], 0.72);
        ctx.fillText(label, px, py);
      }
      ctx.restore();
    }

    // 5) 点
    for (let i = 0; i < state.points.length; i += 1) {
      const point = state.points[i];
      const label = frame.labels[i];
      const isHighlighted = state.highlightCluster === null || state.highlightCluster === label;
      const useTruth = state.showTruth && point.zone !== null;
      const color = useTruth
        ? point.zone < 0
          ? '#b9b09f'
          : ZONE_COLORS[point.zone % ZONE_COLORS.length]
        : colorFor(label);
      const px = project.x(point.x[0]);
      const py = project.y(point.x[1]);
      ctx.globalAlpha = isHighlighted ? 1 : 0.16;
      ctx.beginPath();
      ctx.arc(px, py, 4.3, 0, Math.PI * 2);
      if (useTruth && point.zone < 0) {
        ctx.fillStyle = '#fbf7ee';
        ctx.fill();
        ctx.strokeStyle = '#b9b09f';
        ctx.lineWidth = 1.4;
        ctx.stroke();
      } else {
        ctx.fillStyle = color;
        ctx.fill();
        ctx.strokeStyle = '#fffdf8';
        ctx.lineWidth = 1.2;
        ctx.stroke();
      }
      if (state.selected === i) {
        ctx.globalAlpha = 1;
        ctx.beginPath();
        ctx.arc(px, py, 8.2, 0, Math.PI * 2);
        ctx.strokeStyle = '#14213d';
        ctx.lineWidth = 1.8;
        ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;

    // 6) 选中点的归属连线
    if (state.selected !== null && state.showLines) {
      const point = state.points[state.selected];
      const label = frame.labels[state.selected];
      const center = frame.centers[label];
      ctx.save();
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = hexToRgba(paint(label), 0.85);
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(project.x(point.x[0]), project.y(point.x[1]));
      ctx.lineTo(project.x(center[0]), project.y(center[1]));
      ctx.stroke();
      ctx.restore();
    }

    // 7) 上一轮中心 → 当前中心
    if (previous) {
      ctx.save();
      ctx.setLineDash([3, 4]);
      ctx.strokeStyle = 'rgba(20, 33, 61, 0.32)';
      ctx.lineWidth = 1.2;
      for (let c = 0; c < state.k; c += 1) {
        const from = previous.centers[c];
        const to = frame.centers[c];
        if (KM.distance2(from, to) < 1e-12) continue;
        ctx.beginPath();
        ctx.moveTo(project.x(from[0]), project.y(from[1]));
        ctx.lineTo(project.x(to[0]), project.y(to[1]));
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(project.x(from[0]), project.y(from[1]), 5, 0, Math.PI * 2);
        ctx.strokeStyle = hexToRgba(paint(c), 0.55);
        ctx.stroke();
        ctx.strokeStyle = 'rgba(20, 33, 61, 0.32)';
      }
      ctx.restore();
    }

    // 8) 当前中心：菱形 + 标签
    for (let c = 0; c < state.k; c += 1) {
      const center = frame.centers[c];
      const px = project.x(center[0]);
      const py = project.y(center[1]);
      const color = paint(c);
      ctx.save();
      ctx.translate(px, py);
      ctx.rotate(Math.PI / 4);
      ctx.fillStyle = color;
      ctx.fillRect(-5.6, -5.6, 11.2, 11.2);
      ctx.strokeStyle = '#fffdf8';
      ctx.lineWidth = 2;
      ctx.strokeRect(-5.6, -5.6, 11.2, 11.2);
      ctx.restore();

      const label = 'C' + (c + 1);
      ctx.font = '700 10px ' + getComputedStyle(document.body).fontFamily;
      ctx.textAlign = 'left';
      ctx.strokeStyle = 'rgba(251, 247, 238, 0.95)';
      ctx.lineWidth = 3.5;
      ctx.strokeText(label, px + 8, py - 8);
      ctx.fillStyle = color;
      ctx.fillText(label, px + 8, py - 8);
      ctx.textAlign = 'start';
      ctx.strokeStyle = '';
    }

    // 9) 空簇警告
    const empty = sizes.filter((size) => size === 0).length;
    if (empty) {
      ctx.fillStyle = 'rgba(194, 84, 58, 0.9)';
      ctx.font = '10px ' + getComputedStyle(document.body).fontFamily;
      ctx.fillText(`${empty} 个空簇（保留上轮中心）`, project.pad.left + 4, project.pad.top + 12);
    }

  }

  /* ------------------------------------------------------------------ *
   * 渲染：控件、指标、簇摘要
   * ------------------------------------------------------------------ */
  function renderControls() {
    const meta = SCENARIOS[state.scenario];
    $('#scenarioNote').textContent = meta.note;
    $('#mapTitle').textContent = meta.title;
    $('#mapSub').textContent = meta.sub;
    $('#mapBadge').textContent = `K = ${state.k}`;

    $$('#scenarioTabs button').forEach((button) => {
      button.classList.toggle('active', button.dataset.scenario === state.scenario);
    });
    $('#kOut').textContent = String(state.k);
    $('#kRange').value = String(state.k);
    $('#seedOut').textContent = String(state.seed);
    $$('#initSeg button').forEach((button) => {
      button.classList.toggle('active', button.dataset.init === state.init);
    });

    const last = state.run.history.length - 1;
    $('#prevStep').disabled = state.step <= 0;
    $('#nextStep').disabled = state.step >= last;
    $('#playBtn').textContent = state.playing ? '暂停' : '播放轨迹';
    $('#truthToggle').checked = state.showTruth;
    $('#truthToggle').disabled = !hasTruth();
    $('#truthToggle').parentElement.style.opacity = hasTruth() ? '1' : '0.45';
    $('#linesToggle').checked = state.showLines;
    $('#clearSelection').hidden = state.selected === null;
    renderTruthLegend();

    const track = $('#stepTrack');
    track.textContent = '';
    state.run.history.forEach((_, index) => {
      const button = element('button', 'step-chip' + (index === state.step ? ' active' : ''), String(index));
      button.type = 'button';
      button.dataset.step = String(index);
      button.title = `第 ${index} 帧`;
      track.append(button);
    });
    track.scrollLeft = Math.max(0, (state.step - 2) * 32);
  }

  function renderTruthLegend() {
    const legend = $('#truthLegend');
    if (!legend) return;
    const visible = state.showTruth && hasTruth();
    legend.hidden = !visible;
    legend.textContent = '';
    if (!visible) return;
    if (state.scenario === 'campus') {
      window.KM_DATA.zones.forEach((name, index) => {
        const item = element('span');
        const dot = element('i');
        dot.style.background = ZONE_COLORS[index % ZONE_COLORS.length];
        item.append(dot, document.createTextNode(name));
        legend.append(item);
      });
    } else {
      for (const [label, color] of [['环 A', ZONE_COLORS[0]], ['环 B', ZONE_COLORS[1]]]) {
        const item = element('span');
        const dot = element('i');
        dot.style.background = color;
        item.append(dot, document.createTextNode(label));
        legend.append(item);
      }
    }
  }

  function renderMetrics() {
    const frame = currentFrame();
    const sizes = KM.clusterSizes(frame.labels, state.k);
    const silhouette = silhouetteOfCurrent();
    const ari = ariOfCurrent();
    const strip = $('#metricStrip');
    strip.textContent = '';
    const items = [
      ['簇内平方和', fmt(frame.inertia), '惯性 SSE'],
      ['轮廓系数', fmt(silhouette), '越接近 1 越好'],
      ['ARI', fmt(ari), '与真实分区的一致性'],
      ['当前帧', `${state.step} / ${state.run.history.length - 1}`, '迭代轮次'],
      ['簇大小', sizesText(sizes), '各簇样本数'],
    ];
    for (const [label, value, title] of items) {
      const cell = element('div');
      cell.title = title;
      cell.append(element('span', null, label), element('b', null, value));
      strip.append(cell);
    }
  }

  function renderClusters() {
    const frame = currentFrame();
    const sizes = KM.clusterSizes(frame.labels, state.k);
    const majorities = clusterMajorityZones();
    const container = $('#clusterTable');
    container.textContent = '';
    const list = element('div', 'cluster-list');
    for (let c = 0; c < state.k; c += 1) {
      const row = element('div', 'cluster-row' + (state.highlightCluster === c ? ' active' : ''));
      row.dataset.cluster = String(c);
      const swatch = element('i', 'cluster-swatch');
      swatch.style.background = clusterDisplayColor(c, majorities);
      row.append(swatch);
      row.append(element('span', 'cluster-name', 'C' + (c + 1)));
      const meta = element('span', 'cluster-meta');
      meta.append(
        document.createTextNode(
          `中心 (${frame.centers[c][0].toFixed(2)}, ${frame.centers[c][1].toFixed(2)})`
        )
      );
      if (hasTruth() && majorities[c] && majorities[c].zone !== null) {
        meta.append(
          document.createTextNode(
            ` · 主要 ${zoneName(majorities[c].zone)} ${majorities[c].count}/${majorities[c].total}`
          )
        );
      }
      row.append(meta);
      row.append(element('span', 'cluster-size', String(sizes[c])));
      list.append(row);
    }
    container.append(list);
    $('#clusterCount').textContent = `${state.k} 簇 · ${state.points.length} 点`;
  }

  function renderPointInfo() {
    const container = $('#pointInfo');
    container.textContent = '';
    if (state.selected === null) {
      container.textContent = '点击地图上的点，查看它属于哪个簇、离中心多远。';
      return;
    }
    const point = state.points[state.selected];
    const frame = currentFrame();
    const label = frame.labels[state.selected];
    const center = frame.centers[label];
    const distance = Math.sqrt(KM.distance2(point.x, center));
    const majorities = clusterMajorityZones();

    const head = element('p');
    head.append(document.createTextNode('点 #' + (point.id + 1) + ' 属于 '));
    head.append(element('b', null, '簇 C' + (label + 1)));
    head.append(document.createTextNode(`，到中心距离 ${distance.toFixed(3)}。`));
    container.append(head);

    const coords = element('div', 'point-coords');
    for (const [name, value] of [['x₁', point.x[0]], ['x₂', point.x[1]]]) {
      const chip = element('div', 'coord-chip');
      chip.append(element('span', null, name), document.createTextNode(value.toFixed(3)));
      coords.append(chip);
    }
    container.append(coords);

    if (hasTruth() && point.zone !== null && point.zone >= 0) {
      const majority = majorities[label];
      const match = majority && majority.zone === point.zone;
      const badge = element('span', 'zone-match ' + (match ? 'ok' : 'bad'));
      badge.textContent = match ? '聚类与真实分区一致' : '聚类与真实分区不一致';
      const line = element('p');
      line.append(
        document.createTextNode(
          `真实分区：${zoneName(point.zone)} · 该簇主要对应 ${majority && majority.zone !== null ? zoneName(majority.zone) : '无'} `
        )
      );
      line.append(badge);
      container.append(line);
    }
  }

  function renderCoverage() {
    const card = $('#coverageCard');
    const applicable = state.scenario !== 'rings';
    card.style.display = applicable ? '' : 'none';
    if (!applicable) return;
    const info = coverageInfo();
    $('#radiusRange').value = String(state.radiusFraction);
    $('#radiusOut').textContent = state.radiusFraction.toFixed(2);
    $('#coverageValue').textContent = pct(info.ratio);
    $('#coverageText').textContent =
      `以 ${state.k} 个${SCENARIOS[state.scenario].center}为圆心，半径 ${state.radiusFraction.toFixed(2)} × 数据对角线` +
      `（约 ${info.radius.toFixed(3)} 坐标单位），覆盖 ${info.covered} / ${info.total} 个${SCENARIOS[state.scenario].unit}。`;
  }

  function renderStepCaption() {
    const frame = currentFrame();
    const previous = state.step > 0 ? state.run.history[state.step - 1] : null;
    const sizes = KM.clusterSizes(frame.labels, state.k);
    const caption = $('#stepCaption');
    caption.textContent = '';
    const strong = element('b');
    if (state.step === 0) {
      strong.textContent = '第 0 帧：初始中心。';
      caption.append(strong);
      caption.append(
        document.createTextNode(
          ` ${state.init === 'kmeans++' ? 'k-means++' : '随机初始化'}选出了 ${state.k} 个起点；接下来每个点会分给最近的中心。`
        )
      );
    } else {
      const delta = previous.inertia - frame.inertia;
      const maxMove = Math.max(
        ...frame.centers.map((center, index) =>
          Math.sqrt(KM.distance2(previous.centers[index], center))
        )
      );
      const unchanged = frame.labels.every((label, index) => label === previous.labels[index]);
      strong.textContent = `第 ${state.step} 次更新：`;
      caption.append(strong);
      caption.append(
        document.createTextNode(
          `中心移动到簇内均值，再重新分配。惯性 ${previous.inertia.toFixed(3)} → ${frame.inertia.toFixed(3)}` +
            `（${delta >= 0 ? '下降' : '上升'} ${Math.abs(delta).toFixed(3)}），最大中心位移 ${maxMove.toFixed(3)}。`
        )
      );
      if (unchanged) caption.append(document.createTextNode(' 分配不再变化，算法收敛。'));
    }
    const tail = element('div');
    tail.className = 'tiny';
    tail.style.marginTop = '3px';
    tail.textContent = `当前簇大小：${sizesText(sizes)}。`;
    caption.append(tail);
  }

  function renderBusinessNote() {
    const frame = currentFrame();
    const sizes = KM.clusterSizes(frame.labels, state.k);
    const ari = ariOfCurrent();
    const note = $('#businessNote');
    if (state.scenario === 'campus') {
      note.textContent =
        `K=${state.k} 时得到 ${state.k} 个片区，大小 ${sizesText(sizes)}；` +
        (ari !== null ? `与 5 个真实功能区的 ARI = ${ari.toFixed(3)}。` : '') +
        ` 把 ${state.k} 个中心作为${SCENARIOS.campus.center}初稿，再结合覆盖半径、预算和实地道路微调。`;
    } else if (state.scenario === 'stores') {
      note.textContent =
        `K=${state.k} 时得到 ${state.k} 个配送片区，大小 ${sizesText(sizes)}。` +
        ' 课程数据里有两个离群门店；如果 K 继续增大，它们可能单独成簇，轮廓系数会升高，但业务上未必需要更多配送队。';
    } else {
      note.textContent =
        `K=${state.k} 时 K-means 仍按直线边界切分同心环，ARI = ${ari === null ? '—' : ari.toFixed(3)}。` +
        ' 这不是参数没调好，而是“团状、凸簇”的假设与同心环结构不匹配。';
    }
  }

  /* ------------------------------------------------------------------ *
   * 图表
   * ------------------------------------------------------------------ */
  function chartSvg(container, width, height, label) {
    container.textContent = '';
    const svg = svgElement('svg', {
      viewBox: `0 0 ${width} ${height}`,
      role: 'img',
      'aria-label': label,
    });
    container.append(svg);
    return svg;
  }

  function chartGradient(svg, id, color) {
    const defs = svgElement('defs');
    const gradient = svgElement('linearGradient', { id, x1: '0', y1: '0', x2: '0', y2: '1' });
    gradient.append(svgElement('stop', { offset: '0%', 'stop-color': color, 'stop-opacity': '0.22' }));
    gradient.append(svgElement('stop', { offset: '100%', 'stop-color': color, 'stop-opacity': '0.01' }));
    defs.append(gradient);
    svg.append(defs);
  }

  function drawElbowChart(container, rows, currentK) {
    const width = 520;
    const height = 226;
    const pad = { left: 44, right: 16, top: 18, bottom: 30 };
    const max = Math.max(...rows.map((row) => row.inertia));
    const y = (value) =>
      pad.top + (1 - value / (max * 1.06)) * (height - pad.top - pad.bottom);
    const x = (k) =>
      pad.left + ((k - rows[0].k) / (rows[rows.length - 1].k - rows[0].k)) * (width - pad.left - pad.right);
    const svg = chartSvg(container, width, height, '肘部法则：惯性随 K 变化');
    chartGradient(svg, 'areaOrange', '#e76f51');

    for (let i = 0; i <= 4; i += 1) {
      const value = (max * 1.06 * i) / 4;
      const py = y(value);
      svg.append(svgElement('line', { class: 'chart-gridline', x1: pad.left, x2: width - pad.right, y1: py, y2: py }));
      svg.append(
        svgElement('text', { class: 'chart-label', x: pad.left - 7, y: py + 3, 'text-anchor': 'end' }, value.toFixed(1))
      );
    }
    const points = rows.map((row) => `${x(row.k)},${y(row.inertia)}`).join(' ');
    const area = `${chartPointString(rows, x, y, height, pad)}`;
    svg.append(svgElement('polygon', { class: 'chart-area', points: area }));
    svg.append(svgElement('polyline', { class: 'chart-line', points }));

    const best = rows.reduce((a, b) => (b.inertia < a.inertia ? b : a), rows[0]);
    rows.forEach((row) => {
      const isCurrent = row.k === currentK;
      svg.append(
        svgElement('circle', {
          class: 'chart-point' + (isCurrent ? ' current' : ''),
          cx: x(row.k),
          cy: y(row.inertia),
          r: isCurrent ? 5 : 3.4,
        })
      );
      svg.append(
        svgElement('text', { class: 'chart-label', x: x(row.k), y: height - 8, 'text-anchor': 'middle' }, 'K' + row.k)
      );
      if (isCurrent || row === best) {
        svg.append(
          svgElement(
            'text',
            { class: 'chart-value', x: x(row.k), y: y(row.inertia) - 9, 'text-anchor': 'middle' },
            row.inertia.toFixed(2)
          )
        );
      }
    });
    return svg;
  }

  function chartPointString(rows, x, y, height, pad) {
    const base = height - pad.bottom;
    const points = rows.map((row) => `${x(row.k)},${y(row.inertia)}`);
    return [`${x(rows[0].k)},${base}`, ...points, `${x(rows[rows.length - 1].k)},${base}`].join(' ');
  }

  function drawSilhouetteChart(container, rows, currentK) {
    const width = 520;
    const height = 226;
    const pad = { left: 44, right: 16, top: 18, bottom: 30 };
    const values = rows.map((row) => row.silhouette).filter((value) => value !== null);
    const max = Math.max(0.3, ...values) * 1.1;
    const y = (value) => pad.top + (1 - value / max) * (height - pad.top - pad.bottom);
    const x = (k) =>
      pad.left + ((k - rows[0].k) / (rows[rows.length - 1].k - rows[0].k)) * (width - pad.left - pad.right);
    const slot = (width - pad.left - pad.right) / rows.length;
    const svg = chartSvg(container, width, height, '轮廓系数随 K 变化');

    for (let i = 0; i <= 4; i += 1) {
      const value = (max * i) / 4;
      const py = y(value);
      svg.append(svgElement('line', { class: 'chart-gridline', x1: pad.left, x2: width - pad.right, y1: py, y2: py }));
      svg.append(
        svgElement('text', { class: 'chart-label', x: pad.left - 7, y: py + 3, 'text-anchor': 'end' }, value.toFixed(2))
      );
    }
    const best = rows.reduce((a, b) => ((b.silhouette || 0) > (a.silhouette || 0) ? b : a), rows[0]);
    rows.forEach((row) => {
      if (row.silhouette === null) return;
      const isCurrent = row.k === currentK;
      const barHeight = height - pad.bottom - y(row.silhouette);
      const barWidth = slot * 0.56;
      svg.append(
        svgElement('rect', {
          class: 'chart-bar' + (isCurrent ? ' current' : ''),
          x: x(row.k) - barWidth / 2,
          y: y(row.silhouette),
          width: barWidth,
          height: Math.max(1, barHeight),
          rx: 3,
        })
      );
      svg.append(
        svgElement('text', { class: 'chart-label', x: x(row.k), y: height - 8, 'text-anchor': 'middle' }, 'K' + row.k)
      );
      if (isCurrent || row === best) {
        svg.append(
          svgElement(
            'text',
            { class: 'chart-value', x: x(row.k), y: y(row.silhouette) - 8, 'text-anchor': 'middle' },
            row.silhouette.toFixed(3)
          )
        );
      }
    });
    return svg;
  }

  function renderCharts() {
    const rows = state.scanCache[state.scenario] || getScan(state.scenario);
    drawElbowChart($('#elbowChart'), rows, state.k);
    drawSilhouetteChart($('#silChart'), rows, state.k);
    const current = rows.find((row) => row.k === state.k);
    const bestSil = rows.reduce((a, b) => ((b.silhouette || 0) > (a.silhouette || 0) ? b : a), rows[0]);
    $('#elbowHint').textContent = current ? `K=${state.k} · SSE ${current.inertia.toFixed(2)}` : '—';
    $('#silHint').textContent = bestSil ? `峰值 K=${bestSil.k} · ${bestSil.silhouette.toFixed(3)}` : '—';
  }

  function renderTrace() {
    const container = $('#traceTable');
    container.textContent = '';
    const table = element('table', 'data-table');
    const thead = element('thead');
    const headRow = element('tr');
    for (const text of ['帧', '惯性 SSE', '最大中心位移', '簇大小']) {
      headRow.append(element('th', null, text));
    }
    thead.append(headRow);
    table.append(thead);
    const tbody = element('tbody');
    state.run.history.forEach((frame, index) => {
      const tr = element('tr', 'hoverable' + (index === state.step ? ' current' : ''));
      tr.dataset.step = String(index);
      const previous = index > 0 ? state.run.history[index - 1] : null;
      const move = previous
        ? Math.max(
            ...frame.centers.map((center, c) =>
              Math.sqrt(KM.distance2(previous.centers[c], center))
            )
          )
        : null;
      tr.append(
        element('td', null, String(index)),
        element('td', null, frame.inertia.toFixed(4)),
        element('td', null, move === null ? '—' : move.toFixed(4)),
        element('td', null, sizesText(KM.clusterSizes(frame.labels, state.k)))
      );
      tbody.append(tr);
    });
    table.append(tbody);
    container.append(table);
    $('#traceHint').textContent = `共 ${state.run.history.length - 1} 次更新 · 当前第 ${state.step} 帧`;
  }

  /* ------------------------------------------------------------------ *
   * 诊断视图
   * ------------------------------------------------------------------ */
  function metricCard(label, value, sub, accent, suffix) {
    const card = element('article', 'metric-card');
    card.style.setProperty('--accent', accent);
    const head = element('div', 'metric-label');
    const dot = element('i');
    head.append(dot, document.createTextNode(label));
    card.append(head);
    const main = element('div', 'metric-value');
    main.append(document.createTextNode(value));
    if (suffix) main.append(element('small', null, suffix));
    card.append(main);
    const detail = element('div', 'metric-sub');
    detail.append(document.createTextNode(sub));
    card.append(detail);
    return card;
  }

  function renderDiagnostics() {
    const scan = getScan('campus');
    const bestSil = scan.reduce((a, b) => ((b.silhouette || 0) > (a.silhouette || 0) ? b : a), scan[0]);
    const bestK = bestSil.k;
    const bestAri = scan.find((row) => row.k === bestK).ari;
    const init = getInitCompare('campus', 5);
    const stats = getScenarioStats();

    const metrics = $('#diagMetrics');
    metrics.textContent = '';
    metrics.append(
      metricCard('推荐 K', String(bestK), '轮廓系数最高；肘部拐点也在附近', '#e76f51', ''),
      metricCard('轮廓系数', bestSil.silhouette.toFixed(3), `K=${bestK} 时簇内紧、簇间远`, '#2a9d8f', ''),
      metricCard('ARI', bestAri === null ? '—' : bestAri.toFixed(3), '与 5 个真实功能区的一致性', '#2563eb', ''),
      metricCard(
        'k-means++ 最差惯性',
        init.kmeanspp.inertia.worst.toFixed(2),
        `随机初始化最差 ${init.random.inertia.worst.toFixed(2)}`,
        '#7c3aed',
        ''
      )
    );

    // K 扫描图：轮廓系数与 ARI 两条线。
    const width = 720;
    const height = 260;
    const pad = { left: 44, right: 42, top: 18, bottom: 30 };
    const svg = chartSvg($('#fullScanChart'), width, height, 'K 值扫描：轮廓系数与 ARI');
    chartGradient(svg, 'areaOrange', '#e76f51');
    const x = (k) => pad.left + ((k - scan[0].k) / (scan[scan.length - 1].k - scan[0].k)) * (width - pad.left - pad.right);
    const y = (value) => pad.top + (1 - (value + 0.05) / 1.1) * (height - pad.top - pad.bottom);
    for (let i = 0; i <= 4; i += 1) {
      const value = i / 4;
      const py = y(value);
      svg.append(svgElement('line', { class: 'chart-gridline', x1: pad.left, x2: width - pad.right, y1: py, y2: py }));
      svg.append(svgElement('text', { class: 'chart-label', x: pad.left - 7, y: py + 3, 'text-anchor': 'end' }, value.toFixed(2)));
    }
    const series = [
      { key: 'silhouette', color: '#e76f51', label: '轮廓系数' },
      { key: 'ari', color: '#2563eb', label: 'ARI' },
    ];
    for (const item of series) {
      const points = scan
        .filter((row) => row[item.key] !== null && row[item.key] !== undefined)
        .map((row) => `${x(row.k)},${y(row[item.key])}`)
        .join(' ');
      svg.append(
        svgElement('polyline', {
          class: 'chart-line',
          points,
          style: `stroke:${item.color}`,
        })
      );
      for (const row of scan) {
        if (row[item.key] === null || row[item.key] === undefined) continue;
        svg.append(
          svgElement('circle', {
            class: 'chart-point' + (row.k === bestK ? ' current' : ''),
            cx: x(row.k),
            cy: y(row[item.key]),
            r: row.k === bestK ? 4.5 : 3,
            style: `stroke:${item.color};fill:${row.k === bestK ? item.color : '#fffdf8'}`,
          })
        );
      }
    }
    for (const row of scan) {
      svg.append(svgElement('text', { class: 'chart-label', x: x(row.k), y: height - 8, 'text-anchor': 'middle' }, 'K' + row.k));
    }
    // 图例放在图内右上角，避免和 K 轴标签重叠。
    series.forEach((item, index) => {
      const lx = width - pad.right - 126 + index * 68;
      svg.append(svgElement('circle', { cx: lx, cy: 14, r: 3.5, fill: item.color }));
      svg.append(
        svgElement('text', { class: 'chart-label', x: lx + 8, y: 17 }, item.label)
      );
    });

    // 扫描表
    const scanTable = $('#scanTable');
    scanTable.textContent = '';
    const table = element('table', 'data-table');
    const thead = element('thead');
    const head = element('tr');
    for (const text of ['K', '惯性', '轮廓系数', 'ARI', '迭代']) head.append(element('th', null, text));
    thead.append(head);
    table.append(thead);
    const tbody = element('tbody');
    scan.forEach((row) => {
      const tr = element('tr', (row.k === bestK ? 'best' : '') + ' hoverable');
      tr.dataset.k = String(row.k);
      tr.append(
        element('td', null, String(row.k)),
        element('td', null, row.inertia.toFixed(3)),
        element('td', null, row.silhouette === null ? '—' : row.silhouette.toFixed(3)),
        element('td', null, row.ari === null || row.ari === undefined ? '—' : row.ari.toFixed(3)),
        element('td', null, String(row.iterations))
      );
      tbody.append(tr);
    });
    table.append(tbody);
    scanTable.append(table);

    // 初始化对照图
    renderInitChart($('#initChart'), init);
    $('#initTag').textContent = `50 个种子 · K=5`;
    const initTable = $('#initTable');
    initTable.textContent = '';
    const iTable = element('table', 'data-table');
    const iHead = element('thead');
    const iHeadRow = element('tr');
    for (const text of ['初始化', '平均惯性', '中位惯性', '最好', '最差', '中位迭代', '较差运行']) {
      iHeadRow.append(element('th', null, text));
    }
    iHead.append(iHeadRow);
    iTable.append(iHead);
    const iBody = element('tbody');
    const bestInertia = Math.min(init.random.inertia.best, init.kmeanspp.inertia.best);
    for (const [name, data, color] of [
      ['随机', init.random, '#e9a23b'],
      ['k-means++', init.kmeanspp, '#2a9d8f'],
    ]) {
      const bad = data.rows.filter((row) => row.inertia > bestInertia * 1.15).length;
      const tr = element('tr');
      const method = element('td');
      const dot = element('i');
      dot.style.cssText = `display:inline-block;width:7px;height:7px;border-radius:2px;margin-right:5px;background:${color}`;
      method.append(dot, document.createTextNode(name));
      tr.append(
        method,
        element('td', null, data.inertia.mean.toFixed(4)),
        element('td', null, data.inertia.median.toFixed(4)),
        element('td', null, data.inertia.best.toFixed(4)),
        element('td', null, data.inertia.worst.toFixed(4)),
        element('td', null, data.iterations.median.toFixed(0)),
        element('td', null, `${bad} / ${data.rows.length}`)
      );
      iBody.append(tr);
    }
    iTable.append(iBody);
    initTable.append(iTable);

    // 场景对照表
    const scenarioTable = $('#scenarioTable');
    scenarioTable.textContent = '';
    const sTable = element('table', 'data-table');
    const sHead = element('thead');
    const sHeadRow = element('tr');
    for (const text of ['场景', '样本数', 'K', '惯性', '轮廓系数', 'ARI', '说明']) {
      sHeadRow.append(element('th', null, text));
    }
    sHead.append(sHeadRow);
    sTable.append(sHead);
    const sBody = element('tbody');
    const notes = {
      campus: '5 个功能区 + 8 个散点；K=5 与真实分区高度一致',
      stores: '课程门店，无标签；K=3 对应 3 支配送队',
      rings: '同心环反例；直线边界无法分开内外环',
    };
    for (const row of stats) {
      const tr = element('tr');
      tr.append(
        element('td', null, SCENARIOS[row.name].short),
        element('td', null, String(row.n)),
        element('td', null, String(row.k)),
        element('td', null, row.inertia.toFixed(3)),
        element('td', null, row.silhouette === null ? '—' : row.silhouette.toFixed(3)),
        element('td', null, row.ari === null ? '—' : row.ari.toFixed(3)),
        element('td', null, notes[row.name])
      );
      sBody.append(tr);
    }
    sTable.append(sBody);
    scenarioTable.append(sTable);

    const ringsRow = stats.find((row) => row.name === 'rings');
    const storesRow = stats.find((row) => row.name === 'stores');
    $('#scenarioConclusion').textContent =
      `校园数据在 K=5 时轮廓系数 ${bestSil.silhouette.toFixed(3)}、ARI ${bestAri.toFixed(3)}；` +
      `门店数据在 K=3 时轮廓系数 ${storesRow.silhouette.toFixed(3)}（K=4 会因两个离群点更高）；` +
      `同心环在 K=2 时 ARI 仅 ${ringsRow.ari.toFixed(3)}，是算法假设失效的典型反例。`;
    state.diagReady = true;
  }

  function renderInitChart(container, init) {
    const width = 700;
    const height = 250;
    const pad = { left: 78, right: 24, top: 30, bottom: 38 };
    const values = [...init.random.inertia.values, ...init.kmeanspp.inertia.values];
    const min = Math.min(...values);
    const max = Math.max(...values);
    const span = max - min || 1;
    const x = (value) => pad.left + ((value - min) / span) * (width - pad.left - pad.right);
    const rows = [
      { name: '随机', data: init.random, color: '#e9a23b', y: pad.top + 52 },
      { name: 'k-means++', data: init.kmeanspp, color: '#2a9d8f', y: pad.top + 132 },
    ];
    const svg = chartSvg(container, width, height, '随机初始化与 k-means++ 的惯性分布');
    // 轴线
    svg.append(svgElement('line', { class: 'chart-axis', x1: pad.left, x2: width - pad.right, y1: height - pad.bottom, y2: height - pad.bottom }));
    for (let i = 0; i <= 4; i += 1) {
      const value = min + (span * i) / 4;
      svg.append(
        svgElement('text', {
          class: 'chart-label',
          x: x(value),
          y: height - pad.bottom + 14,
          'text-anchor': 'middle',
        }, value.toFixed(2))
      );
    }
    for (const row of rows) {
      svg.append(
        svgElement('text', { class: 'chart-label', x: pad.left - 10, y: row.y + 3, 'text-anchor': 'end' }, row.name)
      );
      svg.append(
        svgElement('line', {
          x1: pad.left,
          x2: width - pad.right,
          y1: row.y,
          y2: row.y,
          stroke: '#eee7da',
          'stroke-width': 1,
        })
      );
      // 中位线
      const medianX = x(row.data.inertia.median);
      svg.append(
        svgElement('line', {
          x1: medianX,
          x2: medianX,
          y1: row.y - 22,
          y2: row.y + 22,
          stroke: row.color,
          'stroke-width': 1.4,
          'stroke-dasharray': '3 3',
        })
      );
      row.data.inertia.values.forEach((value, index) => {
        const jitter = ((index * 37) % 17) - 8;
        svg.append(
          svgElement('circle', {
            class: 'init-dot',
            cx: x(value),
            cy: row.y + jitter,
            r: 3.1,
            fill: row.color,
          })
        );
      });
      svg.append(
        svgElement('text', {
          class: 'chart-value',
          x: medianX,
          y: row.y - 28,
          'text-anchor': 'middle',
        }, `中位 ${row.data.inertia.median.toFixed(2)}`)
      );
    }
    svg.append(
      svgElement('text', { class: 'chart-label', x: pad.left, y: height - 4 }, '每次运行的最终惯性（左→右：更好 → 更差）')
    );
  }

  /* ------------------------------------------------------------------ *
   * 播放
   * ------------------------------------------------------------------ */
  function stopPlay() {
    if (state.timer) clearInterval(state.timer);
    state.timer = null;
    state.playing = false;
  }

  function togglePlay() {
    if (state.playing) {
      stopPlay();
      renderControls();
      return;
    }
    if (state.step >= state.run.history.length - 1) state.step = 0;
    state.playing = true;
    renderControls();
    renderFrame();
    state.timer = setInterval(() => {
      if (state.step >= state.run.history.length - 1) {
        stopPlay();
        renderControls();
        return;
      }
      state.step += 1;
      renderControls();
      renderFrame();
    }, 720);
  }

  function setStep(index) {
    stopPlay();
    state.step = Math.max(0, Math.min(state.run.history.length - 1, index));
    renderControls();
    renderFrame();
  }

  function renderFrame() {
    drawMap();
    renderMetrics();
    renderClusters();
    renderPointInfo();
    renderCoverage();
    renderStepCaption();
    renderBusinessNote();
    renderTrace();
    renderControls();
  }

  function renderAll() {
    renderControls();
    renderMetrics();
    renderClusters();
    renderPointInfo();
    renderCoverage();
    renderStepCaption();
    renderBusinessNote();
    renderCharts();
    renderTrace();
    requestAnimationFrame(drawMap);
  }

  /* ------------------------------------------------------------------ *
   * 视图
   * ------------------------------------------------------------------ */
  function setView(view) {
    if (!['workbench', 'diagnostics', 'about'].includes(view)) return;
    state.view = view;
    $$('.view').forEach((section) => section.classList.toggle('active', section.id === 'view-' + view));
    $$('.nav-btn').forEach((button) => button.classList.toggle('active', button.dataset.view === view));
    window.scrollTo({ top: 0, behavior: 'auto' });
    if (view === 'diagnostics') renderDiagnostics();
    if (view === 'workbench') requestAnimationFrame(drawMap);
  }

  /* ------------------------------------------------------------------ *
   * 导出与交互
   * ------------------------------------------------------------------ */
  function exportResult() {
    const frame = currentFrame();
    const payload = {
      generatedAt: new Date().toISOString(),
      scenario: state.scenario,
      n: state.points.length,
      k: state.k,
      init: state.init,
      seed: state.seed,
      step: state.step,
      inertia: frame.inertia,
      silhouette: silhouetteOfCurrent(),
      ari: ariOfCurrent(),
      centers: frame.centers,
      sizes: KM.clusterSizes(frame.labels, state.k),
      labels: frame.labels,
      coverage: state.scenario === 'rings' ? null : coverageInfo(),
      disclaimer: '仅用于课程教学，不构成真实校园规划或商业决策建议。',
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `kmeans-${state.scenario}-k${state.k}.json`;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function pointAtEvent(event) {
    const canvas = $('#mapCanvas');
    const rect = canvas.getBoundingClientRect();
    const px = event.clientX - rect.left;
    const py = event.clientY - rect.top;
    const bounds = boundsOf(state.points);
    const project = projection(rect.width, rect.height, bounds);
    let best = null;
    let bestDistance = 12;
    for (let i = 0; i < state.points.length; i += 1) {
      const sx = project.x(state.points[i].x[0]);
      const sy = project.y(state.points[i].x[1]);
      const distance = Math.hypot(sx - px, sy - py);
      if (distance < bestDistance) {
        bestDistance = distance;
        best = i;
      }
    }
    return best;
  }

  function goToK(k) {
    state.scenario = 'campus';
    state.points = scenarioPoints('campus');
    state.vectors = state.points.map((point) => point.x);
    state.labels = truthLabels('campus');
    state.k = k;
    state.init = 'kmeans++';
    state.showTruth = false;
    state.selected = null;
    state.highlightCluster = null;
    state.radiusFraction = 0.16;
    runModel();
    renderAll();
    setView('workbench');
  }

  function bindEvents() {
    document.addEventListener('click', (event) => {
      const target = event.target.closest('[data-view]');
      if (!target) return;
      if (target.tagName === 'A' && target.getAttribute('href')?.startsWith('http')) return;
      event.preventDefault();
      setView(target.dataset.view);
    });

    $('#scenarioTabs').addEventListener('click', (event) => {
      const button = event.target.closest('button[data-scenario]');
      if (button) switchScenario(button.dataset.scenario);
    });

    $('#kRange').addEventListener('input', (event) => {
      state.k = Number(event.target.value);
      runModel();
      renderAll();
    });

    $('#initSeg').addEventListener('click', (event) => {
      const button = event.target.closest('button[data-init]');
      if (!button) return;
      state.init = button.dataset.init;
      runModel();
      renderAll();
    });

    $('#nextSeed').addEventListener('click', () => {
      state.seed = (state.seed % 30) + 1;
      runModel(true);
      renderAll();
    });

    $('#prevStep').addEventListener('click', () => setStep(state.step - 1));
    $('#nextStep').addEventListener('click', () => setStep(state.step + 1));
    $('#playBtn').addEventListener('click', togglePlay);

    $('#stepTrack').addEventListener('click', (event) => {
      const button = event.target.closest('button[data-step]');
      if (button) setStep(Number(button.dataset.step));
    });

    $('#truthToggle').addEventListener('change', (event) => {
      state.showTruth = event.target.checked;
      renderTruthLegend();
      drawMap();
      renderPointInfo();
      renderClusters();
      renderStepCaption();
    });
    $('#linesToggle').addEventListener('change', (event) => {
      state.showLines = event.target.checked;
      drawMap();
    });

    $('#clusterTable').addEventListener('click', (event) => {
      const row = event.target.closest('.cluster-row');
      if (!row) return;
      const cluster = Number(row.dataset.cluster);
      state.highlightCluster = state.highlightCluster === cluster ? null : cluster;
      renderClusters();
      drawMap();
    });

    $('#clearSelection').addEventListener('click', () => {
      state.selected = null;
      renderPointInfo();
      drawMap();
    });

    $('#mapCanvas').addEventListener('click', (event) => {
      const index = pointAtEvent(event);
      state.selected = index;
      renderPointInfo();
      drawMap();
    });
    $('#mapCanvas').addEventListener('mousemove', (event) => {
      $('#mapCanvas').style.cursor = pointAtEvent(event) === null ? 'crosshair' : 'pointer';
    });
    $('#mapCanvas').addEventListener('mouseleave', () => {
      $('#mapCanvas').style.cursor = 'crosshair';
    });

    $('#radiusRange').addEventListener('input', (event) => {
      state.radiusFraction = Number(event.target.value);
      renderCoverage();
      drawMap();
    });

    $('#resetBtn').addEventListener('click', resetAll);
    $('#exportBtn').addEventListener('click', exportResult);

    $('#traceTable').addEventListener('click', (event) => {
      const row = event.target.closest('tr[data-step]');
      if (row) setStep(Number(row.dataset.step));
    });

    $('#scanTable').addEventListener('click', (event) => {
      const row = event.target.closest('tr[data-k]');
      if (row) goToK(Number(row.dataset.k));
    });

    window.addEventListener('resize', () => requestAnimationFrame(drawMap));
    if (typeof ResizeObserver !== 'undefined') {
      new ResizeObserver(() => requestAnimationFrame(drawMap)).observe($('.map-wrap'));
    }
  }

  /* ------------------------------------------------------------------ *
   * 启动
   * ------------------------------------------------------------------ */
  function fatal(error) {
    console.error(error);
    const box = element('div');
    box.style.cssText =
      'position:fixed;inset:16px 16px auto 16px;z-index:999;background:#fff1f2;border:1px solid #fecdd3;color:#9f1239;border-radius:12px;padding:14px 18px;font:13px/1.6 system-ui;box-shadow:0 12px 30px rgba(0,0,0,.12)';
    box.textContent = '页面初始化失败：' + (error && error.message ? error.message : String(error));
    document.body.prepend(box);
  }

  function init() {
    if (!window.KM_DATA) throw new Error('未找到 data/points.js 中的数据');
    state.points = scenarioPoints('campus');
    state.vectors = state.points.map((point) => point.x);
    state.labels = truthLabels('campus');
    bindEvents();
    switchScenario('campus');
    setView('workbench');
  }

  try {
    init();
  } catch (error) {
    fatal(error);
  }
})();
