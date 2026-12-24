// 锣鼓经：用 WebAudio 合成大锣、铙钹、小锣、板鼓，“仓、才、台、大”。不依赖任何音频文件。
let ctx = null, out = null, noise = null;
export let enabled = false;
export function setEnabled(v) {
  enabled = v;
  if (v && !ctx) {
    ctx = new (window.AudioContext || window.webkitAudioContext)();
    out = ctx.createGain(); out.gain.value = 0.5;
    const c = ctx.createDynamicsCompressor(); out.connect(c).connect(ctx.destination);
    noise = ctx.createBuffer(1, ctx.sampleRate * 2, ctx.sampleRate);
    const d = noise.getChannelData(0); for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1;
  }
  ctx?.resume();
}
const env = (t, a, d, v) => { const g = ctx.createGain(); g.gain.setValueAtTime(0, t); g.gain.linearRampToValueAtTime(v, t + a); g.gain.exponentialRampToValueAtTime(0.0004, t + a + d); g.connect(out); return g; };
function partials(t, f0, ratios, dec, v, bend = 0) {
  ratios.forEach((r, i) => {
    const o = ctx.createOscillator(); o.type = 'sine';
    o.frequency.setValueAtTime(f0 * r, t); if (bend) o.frequency.exponentialRampToValueAtTime(f0 * r * bend, t + dec * 0.7);
    o.connect(env(t, 0.003 + i * 0.004, dec / (1 + i * 0.22), v / (1 + i * 0.55))); o.start(t); o.stop(t + dec + 0.1);
  });
}
function hiss(t, f, q, dec, v, type = 'bandpass') {
  const s = ctx.createBufferSource(); s.buffer = noise; const b = ctx.createBiquadFilter(); b.type = type; b.frequency.value = f; b.Q.value = q;
  s.connect(b).connect(env(t, 0.002, dec, v)); s.start(t, Math.random()); s.stop(t + dec + 0.05);
}
const daluo = (t, v = 0.5) => { partials(t, 196, [1, 1.48, 2.03, 2.71, 3.4, 4.6, 5.9], 2.2, v, 0.82); hiss(t, 1500, 0.6, 0.6, v * 0.35); };          // 仓：京锣音头高、随即滑落
const naobo = (t, v = 0.3) => { hiss(t, 5200, 0.7, 0.32, v, 'highpass'); partials(t, 1170, [1, 1.34, 1.87, 2.41], 0.3, v * 0.14); };                   // 才
const xiaoluo = (t, v = 0.3) => { partials(t, 640, [1, 1.52, 2.35, 3.3], 0.5, v, 1.16); hiss(t, 3200, 1, 0.08, v * 0.4); };                              // 台：小锣上滑
const bangu = (t, v = 0.4) => { partials(t, 920, [1, 1.7], 0.05, v); hiss(t, 2600, 1.2, 0.04, v); };                                                      // 大
const P = {
  liangxiang: [[0, bangu], [0.09, bangu], [0.18, bangu], [0.34, daluo], [0.58, naobo], [0.80, daluo], [1.04, naobo], [1.32, xiaoluo], [1.6, daluo, 0.62]],
  small: [[0, bangu, 0.25], [0.1, xiaoluo, 0.22]],
};
export function play(name) {
  if (!enabled || !ctx) return;
  const t = ctx.currentTime + 0.05;
  for (const [d, f, v] of P[name]) f(t + d, v);
}
