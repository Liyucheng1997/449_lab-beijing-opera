import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { DRACOLoader } from 'three/addons/loaders/DRACOLoader.js';
import { MASKS, COSTUMES, COLOR_MEANINGS, STEPS, ROLES } from './data.js';
import { createStage } from './stage.js';
import { buildScenery } from './scenery.js';
import { prepare } from './looks.js';
import * as gong from './gong.js';

const $ = (s) => document.querySelector(s);
const h = (tag, attrs = {}, ...kids) => {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') el.className = v;
    else if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else if (k === 'style') el.style.cssText = v;
    else el.setAttribute(k, v);
  }
  for (const c of kids.flat()) if (c != null) el.append(c.nodeType ? c : document.createTextNode(c));
  return el;
};
const FLOOR = 0.055, HEAD_Y = 1.70;
const still = matchMedia('(prefers-reduced-motion: reduce)').matches;

const state = { mode: 'mask', id: 'guanyu', face: null, gear: true, beard: true, flags: true, weapon: true, light: 'stage', step: 4, spots: false, spot: null };
const listOf = (m = state.mode) => (m === 'mask' ? MASKS : COSTUMES);
const item = () => listOf().find((x) => x.id === state.id);

const canvas = $('#view');
const stage = createStage(canvas);
const scenery = buildScenery(stage);
const holder = new THREE.Group();
holder.position.y = FLOOR;
stage.turntable.add(holder);
if (still) stage.rig.auto = false;

// ------------------------------------------------------------ 载入
const draco = new DRACOLoader().setDecoderPath('https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/libs/draco/gltf/');
const loader = new GLTFLoader().setDRACOLoader(draco);
const cache = new Map();
let progress = {};
function load(url) {
  if (!cache.has(url)) {
    const p = new Promise((res, rej) => loader.load(url, (g) => res(prepare(g.scene)), (e) => { if (e.total) { progress[url] = e.loaded / e.total; drawBar(); } }, rej));
    p.catch(() => cache.delete(url));
    cache.set(url, p);
  }
  return cache.get(url);
}
function drawBar() {
  const v = wanted.map((u) => progress[u] ?? 0);
  $('#bar').style.transform = `scaleX(${v.reduce((a, b) => a + b, 0) / Math.max(1, v.length)})`;
}
let wanted = [], loadTimer = 0;
const setLoading = (on) => {
  clearTimeout(loadTimer);
  if (on) loadTimer = setTimeout(() => $('#loading').classList.add('show'), 160);
  else $('#loading').classList.remove('show', 'first');
};
$('#loading').classList.add('first');

// ------------------------------------------------------------ 换人
let token = 0, current = null;
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
async function show({ keepView = false } = {}) {
  const my = ++token;
  closeSpot(true);
  const c = state.mode === 'costume' ? item() : null;
  const headUrl = `models/head_${c ? state.face || c.head : state.id}.glb`;
  wanted = c ? [`models/costume_${state.id}.glb`, headUrl] : [headUrl];
  setLoading(wanted.some((u) => (progress[u] ?? 0) < 1));
  if (current) stage.setDim(0);
  let head, body;
  try {
    [head, body] = await Promise.all([load(headUrl), c ? load(wanted[0]) : null, current ? wait(230) : null]);
  } catch (err) {
    console.error(err);
    if (my === token) { $('#loadingText').textContent = '模型没有加载成功，请刷新重试'; $('#loading').classList.add('show'); }
    return;
  }
  if (my !== token) return;
  holder.clear();
  if (c) {
    const socket = body.getObjectByName('HeadSocket');
    socket.clear();
    head.position.set(0, 0, 0);
    socket.add(head);
    holder.add(body);
  } else {
    head.position.set(0, HEAD_Y, 0);
    holder.add(head);
  }
  current = { head, body };
  scenery.setMode(!c);
  applyVisibility();
  applyStep();
  buildSpots();
  if (!keepView) reframe(true);
  setLoading(false);
  stage.setDim(1);
  if (!keepView) gong.play('liangxiang');
}

const FRAMES = {
  mask: { y: 1.655, h: 0.64, w: 0.60, r: 0.46, pitch: 0.045, yaw: 0.36 },
  'mask:baozheng': { w: 0.80 }, 'mask:caocao': { w: 0.80, yaw: 0.28 }, 'mask:sunwukong': { y: 1.72, h: 0.78 }, 'mask:xiangyu': { y: 1.69, h: 0.72 },
  'mask:yangguifei': { yaw: 0.30 }, 'mask:zhangfei': { yaw: 0.30 }, 'mask:douerdun': { yaw: 0.30 },
  costume: { y: 1.03, h: 2.06, w: 1.7, r: 1.12, pitch: 0.03, yaw: 0.22 },
  'costume:guanyu': { y: 1.10, h: 2.26, w: 1.95, yaw: 0.16 }, 'costume:xiangyu': { y: 1.17, h: 2.44, w: 2.1, yaw: 0.24 }, 'costume:sunwukong': { y: 1.18, h: 2.46, w: 1.9, yaw: 0.12 }, 'costume:yangguifei': { yaw: 0.1 },
};
function reframe(enter = false) {
  const f = { ...FRAMES[state.mode], ...FRAMES[`${state.mode}:${state.id}`] };
  const r = canvas.getBoundingClientRect(), i = insets();
  const vh = Math.max(0.3, (r.height - i.t - i.b) / r.height), vw = Math.max(0.3, (r.width - i.l - i.r) / r.width);
  const tan = Math.tan(THREE.MathUtils.degToRad(stage.camera.fov / 2));
  const dist = Math.max(f.h / 2 / tan / vh, f.w / 2 / tan / (r.width / r.height) / vw);
  stage.setInset(i);
  stage.frame({ target: new THREE.Vector3(0, f.y + FLOOR, 0), dist, pitch: f.pitch, yaw: f.yaw, radius: f.r, min: dist * 0.18, max: dist * 1.18 });
  if (enter) {
    // 亮相：转台带着人转上半圈，定在四分之三侧
    stage.rig.yaw = f.yaw - (still ? 0 : 2.3);
    stage.rig.goalYaw = f.yaw;
    stage.rig.vyaw = 0;
    stage.rig.hold = 4;
  }
}
function insets() {
  const w = innerWidth;
  if (w <= 860) return { l: 0, r: 0, t: 60, b: state.mode === 'mask' ? 190 : 170 };
  return { l: 70, r: 210, t: 58, b: w > 1240 ? (state.mode === 'mask' ? 96 : 118) : 168 };
}

function nodes(re) { const out = []; holder.traverse((o) => { if (re.test(o.name)) out.push(o); }); return out; }
function applyVisibility() {
  const bare = state.mode === 'mask' && state.step < 4;
  for (const n of nodes(/^Headgear$/)) n.visible = state.gear && !bare;
  for (const n of nodes(/^Beard$/)) n.visible = state.beard && !bare;
  for (const n of nodes(/^Kaoqi$/)) n.visible = state.flags;
  for (const n of nodes(/^Weapon$/)) n.visible = state.weapon;
  for (const n of nodes(/^Bust$/)) n.visible = state.mode === 'mask';
}

// ------------------------------------------------------------ 勾脸步骤
const texLoader = new THREE.TextureLoader();
const stepTex = new Map();
function applyStep() {
  if (!current) return;
  const id = state.mode === 'mask' ? state.id : null;
  current.head.traverse((o) => {
    if (!o.isMesh || !/^Face_/.test(o.material.name)) return;
    const m = o.material;
    m.userData.full ??= { map: m.map, normalMap: m.normalMap, roughnessMap: m.roughnessMap, metalnessMap: m.metalnessMap };
    const full = m.userData.full;
    if (!id || state.step === 4) { Object.assign(m, full); m.metalness = 1; } else {
      const k = `${id}_s${state.step}`;
      if (!stepTex.has(k)) { const t = texLoader.load(`textures/face_${k}.webp`); t.flipY = false; t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; stepTex.set(k, t); }
      Object.assign(m, { map: stepTex.get(k), normalMap: null, roughnessMap: null, metalnessMap: null });
      m.metalness = 0; m.roughness = 0.46;
    }
    m.needsUpdate = true;
  });
}
function setStep(n) {
  state.step = n;
  applyVisibility();
  applyStep();
  renderSteps();
  gong.play('small');
}
function renderSteps() {
  const s = $('#steps');
  s.innerHTML = '';
  for (const it of STEPS) s.append(h('button', { class: it.n === state.step ? 'active' : '', 'aria-pressed': String(it.n === state.step), onclick: () => setStep(it.n) }, it.t));
  s.append(h('span', {}, STEPS[state.step - 1].d));
}

// ------------------------------------------------------------ 讲解热点
let spots = [];
const spotLayer = $('#spots');
function buildSpots() {
  spotLayer.innerHTML = '';
  spots = [];
  const c = state.mode === 'costume' ? item() : null;
  $('#spotBtn').style.display = c ? '' : 'none';
  if (!c) return;
  for (const [k, [t, d]] of Object.entries(c.spots)) {
    const a = current.body.getObjectByName(`A_${k}`);
    if (!a) continue;
    const el = h('button', { class: 'spot', onclick: () => openSpot(spots.findIndex((s) => s.k === k)) }, h('b', {}, t));
    spotLayer.append(el);
    spots.push({ k, t, d, a, el });
  }
  spotLayer.classList.toggle('off', !state.spots);
}
const v3 = new THREE.Vector3(), q3 = new THREE.Vector3();
stage.onUpdate(() => {
  if (!state.spots || !spots.length) return;
  const w = canvas.clientWidth, hh = canvas.clientHeight;
  spots.forEach((s, i) => {
    s.a.getWorldPosition(v3);
    q3.set(v3.x, 0, v3.z);
    const front = q3.lengthSq() < 0.01 ? 1 : q3.normalize().z;   // 转到背面就隐去
    v3.project(stage.camera);
    s.el.style.transform = `translate(${((v3.x + 1) / 2) * w}px, ${((1 - v3.y) / 2) * hh}px)`;
    const on = front > -0.15 && Math.abs(v3.x) < 0.98 && Math.abs(v3.y) < 0.98;
    s.el.classList.toggle('show', on && state.spot === null);
    s.el.classList.toggle('dim', on && state.spot !== null && state.spot !== i);
    s.el.classList.toggle('active', state.spot === i);
    if (state.spot === i) s.el.classList.add('show');
    s.el.style.pointerEvents = on ? 'auto' : 'none';
  });
});
function openSpot(i) {
  i = (i + spots.length) % spots.length;
  state.spot = i;
  const s = spots[i];
  $('#spotTitle').textContent = s.t;
  $('#spotText').textContent = s.d;
  $('#spotCount').textContent = `${i + 1} / ${spots.length}`;
  $('#spotCard').hidden = false;
  document.body.classList.add('reading');
  const p = s.a.getWorldPosition(new THREE.Vector3());
  stage.turntable.worldToLocal(p);
  const yaw = Math.hypot(p.x, p.z) < 0.08 ? 0 : -Math.atan2(p.x, p.z) * 0.8;
  const w = p.clone().applyAxisAngle(new THREE.Vector3(0, 1, 0), yaw);
  stage.flyTo(new THREE.Vector3(w.x * 0.9, p.y, 0), { yaw, dist: innerWidth <= 860 ? 2.6 : 1.9, pitch: 0.06 });
  gong.play('small');
}
function closeSpot(silent) {
  if (state.spot === null) return;
  state.spot = null;
  $('#spotCard').hidden = true;
  document.body.classList.remove('reading');
  if (!silent) reframe();
  stage.rig.hold = 2;
}
$('#spotClose').onclick = () => closeSpot();
$('#spotPrev').onclick = () => openSpot(state.spot - 1);
$('#spotNext').onclick = () => openSpot(state.spot + 1);
function setSpots(on) {
  state.spots = on;
  if (!on) closeSpot();
  spotLayer.classList.toggle('off', !on);
  $('#spotBtn').classList.toggle('on', on);
}
$('#spotBtn').onclick = () => setSpots(!state.spots);

// ------------------------------------------------------------ 界面
function renderPlaque() {
  const it = item(), m = MASKS.find((x) => x.id === state.id);
  $('#plaqueName').textContent = state.mode === 'mask' ? it.name : it.wearer;
  $('#plaqueStamp').textContent = state.mode === 'mask' ? it.type : it.name;
  $('#plaqueMotto').textContent = state.mode === 'mask' ? m.motto : it.pose;
  const p = $('#plaque');
  p.classList.remove('in'); void p.offsetWidth; p.classList.add('in');
}
function renderGrid() {
  const g = $('#grid');
  g.innerHTML = '';
  for (const it of listOf()) {
    const name = state.mode === 'mask' ? it.name : it.wearer;
    g.append(h('button', { class: 'tile' + (it.id === state.id ? ' active' : ''), 'data-id': it.id, title: `${name} · ${state.mode === 'mask' ? it.type : it.name}`, onclick: () => select(it.id) },
      h('img', { src: `thumbs/${state.mode === 'mask' ? 'head' : 'costume'}_${it.id}.webp`, alt: '' }), h('span', {}, name)));
  }
}
function renderInfo() {
  const it = item(), f = $('#facts');
  f.innerHTML = '';
  const row = (k, v) => f.append(h('dt', {}, k), h('dd', {}, v));
  $('#infoSwatch').style.background = it.swatch;
  $('#infoDesc').textContent = it.desc;
  if (state.mode === 'mask') {
    $('#infoType').textContent = it.type;
    row('行当', it.role); row('穿戴', it.gear);
  } else {
    $('#infoType').textContent = `${it.name} · ${it.category}`;
    row('身段', it.pose);
  }
  row('剧目', it.plays.map((p) => `《${p}》`).join(''));
  renderToggles();
}
function sw(label, prop) {
  const b = h('button', { class: 'switch' + (state[prop] ? ' on' : ''), role: 'switch', 'aria-checked': String(state[prop]), 'aria-label': label });
  b.onclick = () => {
    state[prop] = !state[prop];
    b.classList.toggle('on', state[prop]);
    b.setAttribute('aria-checked', String(state[prop]));
    if (state.mode === 'mask' && state.step < 4 && state[prop]) setStep(4);
    applyVisibility();
  };
  return h('div', { class: 'toggle' }, h('span', {}, label), b);
}
function renderToggles() {
  const t = $('#toggles');
  t.innerHTML = '';
  const c = state.mode === 'costume' ? item() : null;
  const face = c ? state.face || c.head : state.id;
  if (c) {
    const sel = h('select', { class: 'select', 'aria-label': '换一张脸' }, MASKS.map((m) => {
      const o = h('option', { value: m.id }, m.name);
      if (face === m.id) o.selected = true;
      return o;
    }));
    sel.onchange = () => { state.face = sel.value === c.head ? null : sel.value; renderToggles(); show({ keepView: true }); syncHash(); };
    t.append(h('div', { class: 'toggle' }, h('span', {}, '换一张脸'), sel));
  }
  t.append(sw(face === 'yangguifei' ? '凤冠' : '盔头', 'gear'));
  if (!['sunwukong', 'yangguifei'].includes(face)) t.append(sw('髯口', 'beard'));
  if (state.id === 'xiangyu' && c) t.append(sw('靠旗', 'flags'));
  const w = c && { guanyu: '青龙偃月刀', xiangyu: '霸王枪', sunwukong: '金箍棒', yangguifei: '折扇' }[state.id];
  if (w) t.append(sw(w, 'weapon'));
}
function renderPage() {
  $('#colors').append(...COLOR_MEANINGS.map((c) => h('div', { class: 'color-card' + (/^#(ef|d6|c9)/.test(c.c) ? ' light' : ''), style: `background:${c.c}` },
    h('div', { class: 'color-name' }, c.n), h('div', { class: 'color-mean' }, c.m), h('div', { class: 'color-eg' }, c.e))));
  $('#roles').append(...ROLES.map((r) => h('div', { class: 'role' }, h('b', {}, r.c), h('p', {}, r.d), h('small', {}, r.e.join('、')))));
}

function select(id) {
  if (id === state.id) return;
  Object.assign(state, { id, face: null, step: 4 });
  document.querySelectorAll('.tile').forEach((el) => el.classList.toggle('active', el.dataset.id === id));
  renderPlaque(); renderInfo(); renderSteps(); show(); syncHash(); prefetch();
}
function setMode(mode) {
  if (mode === state.mode) return;
  state.mode = mode;
  if (!listOf().some((x) => x.id === state.id)) state.id = listOf()[0].id;
  Object.assign(state, { face: null, step: 4 });
  renderAll(); show(); syncHash();
}
function renderAll() {
  document.body.classList.toggle('costume-mode', state.mode === 'costume');
  for (const b of document.querySelectorAll('#modeSeg button')) { b.classList.toggle('active', b.dataset.mode === state.mode); b.setAttribute('aria-selected', String(b.dataset.mode === state.mode)); }
  renderPlaque(); renderGrid(); renderInfo(); renderSteps();
}
function syncHash() {
  const f = state.mode === 'costume' && state.face ? `/${state.face}` : '';
  history.replaceState(null, '', `#${state.mode}/${state.id}${f}`);
}
function readHash() {
  const [mode, id, face] = location.hash.replace('#', '').split('/');
  if (mode !== 'mask' && mode !== 'costume') return false;
  state.mode = mode;
  if (listOf().some((x) => x.id === id)) state.id = id;
  state.face = mode === 'costume' && MASKS.some((m) => m.id === face) ? face : null;
  return true;
}
function prefetch() {
  const l = listOf(), i = l.findIndex((x) => x.id === state.id), n = l[(i + 1) % l.length];
  (window.requestIdleCallback || ((f) => setTimeout(f, 1500)))(() => load(`models/${state.mode === 'mask' ? 'head' : 'costume'}_${n.id}.glb`).catch(() => {}));
}

for (const b of document.querySelectorAll('#modeSeg button')) b.onclick = () => setMode(b.dataset.mode);
for (const b of document.querySelectorAll('#lightSeg button')) b.onclick = () => {
  state.light = b.dataset.light;
  stage.setLook(state.light);
  document.querySelectorAll('#lightSeg button').forEach((x) => x.classList.toggle('active', x === b));
};
$('#rotBtn').onclick = () => { stage.rig.auto = !stage.rig.auto; stage.rig.hold = 0; $('#rotBtn').classList.toggle('on', stage.rig.auto); };
$('#rotBtn').classList.toggle('on', stage.rig.auto);
$('#resetBtn').onclick = () => { closeSpot(true); reframe(); stage.reset(); };
$('#infoBtn').onclick = () => $('#info').classList.toggle('open');
$('#infoGrip').onclick = () => $('#info').classList.remove('open');
$('#downBtn').onclick = (e) => { e.preventDefault(); $('#read').scrollIntoView(); };
$('#soundBtn').onclick = () => { gong.setEnabled(!gong.enabled); $('#soundBtn').classList.toggle('on', gong.enabled); $('#soundBtn').setAttribute('aria-pressed', String(gong.enabled)); gong.play('liangxiang'); };
$('#shotBtn').onclick = () => {
  const n = state.mode === 'mask' ? item().name : `${item().wearer}-${item().name}`;
  h('a', { download: `京剧-${n}.png`, href: stage.snapshot() }).click();
};
$('#themeBtn').onclick = () => {
  const t = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
  document.documentElement.dataset.theme = t;
  try { localStorage.setItem('theme', t); } catch (e) {}
};
stage.setTap(() => { $('#info').classList.remove('open'); if (state.spot !== null) closeSpot(); });
addEventListener('keydown', (e) => {
  if (/SELECT|INPUT/.test(e.target.tagName)) return;
  if (e.key === 'Escape') closeSpot();
  if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
  const d = e.key === 'ArrowRight' ? 1 : -1;
  if (state.spot !== null) return openSpot(state.spot + d);
  const l = listOf();
  select(l[(l.findIndex((x) => x.id === state.id) + d + l.length) % l.length].id);
});
new ResizeObserver(() => { const r = canvas.getBoundingClientRect(); stage.resize(r.width, r.height); if (current && state.spot === null) reframe(); }).observe(canvas);
new IntersectionObserver(([e]) => stage.setRunning(e.isIntersecting)).observe(canvas);
addEventListener('hashchange', () => {
  const k = () => `${state.mode}/${state.id}/${state.face}`, b = k();
  if (readHash() && k() !== b) { state.step = 4; renderAll(); show(); }
});

readHash();
renderPage();
renderAll();
{ const r = canvas.getBoundingClientRect(); stage.resize(r.width, r.height); }
show().then(prefetch);
window.__stage = { stage, state, scenery, setSpots, openSpot, setStep };
