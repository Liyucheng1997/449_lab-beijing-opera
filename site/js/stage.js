// 戏台：渲染器、灯光、镜头、后期。模型立在转台上，拖动转的是转台，灯光不动，金线与绸缎随转动流光。
import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

const lerp = THREE.MathUtils.lerp;
const clamp = THREE.MathUtils.clamp;
const damp = (a, b, k, dt) => lerp(a, b, 1 - Math.exp(-k * dt));

// 给金饰、珠玉看的“反射世界”：暗场里几块暖白柔光板和一圈烛火
function buildEnvironment(renderer) {
  const s = new THREE.Scene();
  s.background = new THREE.Color(0x0b0706);
  const panel = (w, h, x, y, z, c, i) => {
    const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color: new THREE.Color(c).multiplyScalar(i), side: THREE.DoubleSide }));
    m.position.set(x, y, z);
    m.lookAt(0, 0, 0);
    s.add(m);
  };
  panel(4, 5, -6, 4.5, 6, 0xffe2b8, 15);
  panel(2.2, 6, 7.5, 2, 4, 0xffcf96, 8);
  panel(7, 2, 0, 8, 0, 0xfff0da, 9);
  panel(1.6, 6, -7.5, 1.5, -4, 0xffa860, 11);
  panel(1.6, 6, 7.5, 1.5, -5, 0x9cc4ff, 11);
  panel(14, 1.2, 0, -5, 6, 0x8a2016, 3);
  for (let i = 0; i < 16; i++) {
    const a = (i / 16) * Math.PI * 2;
    panel(0.35, 0.5, Math.cos(a) * 8, 0.6 + (i % 2), Math.sin(a) * 8, 0xffb45a, 26);
  }
  const wall = new THREE.Mesh(new THREE.SphereGeometry(14, 32, 16), new THREE.MeshBasicMaterial({ color: 0x2a100b, side: THREE.BackSide }));
  s.add(wall);
  const g = new THREE.PMREMGenerator(renderer);
  const t = g.fromScene(s, 0.02).texture;
  g.dispose();
  return t;
}

const Grade = {
  uniforms: { tDiffuse: { value: null }, uTime: { value: 0 }, uVig: { value: 1 }, uFade: { value: 1 }, uAspect: { value: 1.6 } },
  vertexShader: 'varying vec2 vUv; void main(){ vUv=uv; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0); }',
  fragmentShader: `
    varying vec2 vUv; uniform sampler2D tDiffuse; uniform float uTime,uVig,uFade,uAspect;
    float h(vec2 p){ return fract(sin(dot(p,vec2(12.9898,78.233)))*43758.5453); }
    void main(){
      vec4 c=texture2D(tDiffuse,vUv);
      vec2 q=(vUv-.5)*vec2(min(uAspect,1.9)*.62,1.);
      float v=smoothstep(.95,.28,length(q));
      c.rgb*=mix(1.,.30+.70*v,uVig);
      float l=dot(c.rgb,vec3(.299,.587,.114));
      c.rgb=mix(c.rgb,c.rgb*vec3(1.05,.99,.93),smoothstep(.0,.5,l));      // 高光偏暖
      c.rgb+=vec3(.010,.004,.007)*(1.-smoothstep(0.,.25,l));              // 暗部不死黑
      c.rgb+=(h(vUv*vec2(1920.,1080.)+fract(uTime)*61.)-.5)*.012;
      gl_FragColor=vec4(c.rgb*uFade,c.a);
    }`,
};

export const LIGHTS = {
  stage: { env: 0.42, key: 1, keyC: 0xfff0de, warm: 1, cool: 1, fill: 0.35, foot: 1, back: 1, expo: 1.0 },
  soft: { env: 0.80, key: 0.62, keyC: 0xfff6ea, warm: 0.45, cool: 0.5, fill: 1.2, foot: 0.6, back: 1.35, expo: 1.0 },
  moon: { env: 0.24, key: 0.42, keyC: 0xa9c6ff, warm: 1.5, cool: 1.9, fill: 0.22, foot: 0.25, back: 0.42, expo: 1.05 },
};

export function createStage(canvas) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: false, powerPreference: 'high-performance' });
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.shadowMap.autoUpdate = false;
  let dpr = Math.min(devicePixelRatio || 1, 2);
  renderer.setPixelRatio(dpr);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x070405);
  scene.fog = new THREE.Fog(0x0a0506, 7.5, 17);
  scene.environment = buildEnvironment(renderer);

  const camera = new THREE.PerspectiveCamera(28, 1, 0.05, 40);

  // ---- 灯
  const spot = (c, ang, pen) => { const l = new THREE.SpotLight(c, 0, 0, ang, pen, 1.6); scene.add(l, l.target); return l; };
  const key = spot(0xffe9cb, 0.42, 0.7);
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  key.shadow.bias = -0.00025;
  key.shadow.normalBias = 0.012;
  key.shadow.radius = 5;
  const warm = spot(0xffa860, 0.6, 0.9);
  const cool = spot(0x9cc2ff, 0.6, 0.9);
  const foot = new THREE.PointLight(0xffb066, 0, 5, 1.8);
  const fill = new THREE.HemisphereLight(0xffeedd, 0x2a0f0a, 0);
  scene.add(foot, fill);

  // ---- 后期
  const rt = new THREE.WebGLRenderTarget(4, 4, { type: THREE.HalfFloatType, samples: 4 });
  const composer = new EffectComposer(renderer, rt);
  composer.addPass(new RenderPass(scene, camera));
  const bloom = new UnrealBloomPass(new THREE.Vector2(4, 4), 0.22, 0.75, 0.92);
  composer.addPass(bloom);
  composer.addPass(new OutputPass());
  const grade = new ShaderPass(Grade);
  composer.addPass(grade);

  // ---- 转台与镜头
  const turntable = new THREE.Group();
  scene.add(turntable);
  const rig = {
    yaw: -0.3, vyaw: 0, pitch: 0.06, dist: 3, goalYaw: null, goalPitch: 0.06, goalDist: 3,
    target: new THREE.Vector3(0, 1.6, 0), goalTarget: new THREE.Vector3(0, 1.6, 0),
    auto: true, hold: 0, min: 0.5, max: 8, dragging: false, snap: 3.2,
  };
  const cur = { env: 0, key: 0, warm: 0, cool: 0, fill: 0, foot: 0, back: 0, expo: 1, dim: 0 };
  let look = LIGHTS.stage, dimGoal = 1, size = 1, inset = { l: 0, r: 0, t: 0, b: 0 }, curInset = { x: 0, y: 0 }, H = 1.6, first = true;
  const keyC = new THREE.Color(LIGHTS.stage.keyC);

  function placeLights(cy, R) {
    size = R;
    key.position.set(-R * 1.5, cy + R * 1.9, R * 2.6);
    key.target.position.set(0, cy, 0);
    key.angle = Math.atan(1.25 / 2.9) + 0.06;
    key.shadow.camera.near = R * 0.8;
    key.shadow.camera.far = R * 7;
    key.shadow.camera.updateProjectionMatrix();
    warm.position.set(-R * 2.2, cy + R * 1.3, -Math.min(R * 1.8, 2.3));
    warm.target.position.set(0, cy + R * 0.1, 0);
    cool.position.set(R * 2.1, cy + R * 1.5, -Math.min(R * 1.9, 2.3));
    cool.target.position.set(0, cy + R * 0.1, 0);
    foot.position.set(0, Math.max(0.08, cy - R * 1.5), R * 2.0);
    foot.distance = R * 7;
  }

  // ---- 手势
  const ptr = new Map();
  let pinch = 0, moved = 0, last = [0, 0], onTap = null;
  canvas.addEventListener('pointerdown', (e) => {
    canvas.setPointerCapture(e.pointerId);
    ptr.set(e.pointerId, [e.clientX, e.clientY]);
    moved = 0; rig.dragging = true; rig.goalYaw = null; last = [e.clientX, e.clientY];
    pinch = 0;
  });
  canvas.addEventListener('pointermove', (e) => {
    const p = ptr.get(e.pointerId);
    if (!p) return;
    const dx = e.clientX - p[0], dy = e.clientY - p[1];
    ptr.set(e.pointerId, [e.clientX, e.clientY]);
    moved += Math.abs(dx) + Math.abs(dy);
    if (ptr.size === 2) {
      const [a, b] = [...ptr.values()];
      const d = Math.hypot(a[0] - b[0], a[1] - b[1]);
      if (pinch) rig.goalDist = clamp(rig.goalDist * (pinch / d), rig.min, rig.max);
      pinch = d;
      rig.goalTarget.y = clamp(rig.goalTarget.y + (dy * 0.5 * rig.dist) / H * 0.5, 0.2, 2.6);
      return;
    }
    if (e.buttons & 2 || e.shiftKey) {
      rig.goalTarget.y = clamp(rig.goalTarget.y + (dy * rig.dist * 0.5) / H, 0.2, 2.6);
    } else {
      rig.yaw += dx * 0.0062;
      rig.vyaw = dx * 0.0062 * 60;
      rig.goalPitch = clamp(rig.goalPitch + dy * 0.0032, -0.16, 0.95);
    }
  });
  const up = (e) => {
    if (!ptr.delete(e.pointerId)) return;
    pinch = 0;
    if (!ptr.size) { rig.dragging = false; rig.hold = 3; if (moved < 6 && onTap) onTap(e); }
  };
  canvas.addEventListener('pointerup', up);
  canvas.addEventListener('pointercancel', up);
  canvas.addEventListener('contextmenu', (e) => e.preventDefault());
  canvas.addEventListener('wheel', (e) => {
    // 整屏舞台：按住 Ctrl 或指针在模型区滚动才缩放；到达极限后把滚动还给页面
    const d = clamp(rig.goalDist * Math.exp(e.deltaY * 0.0011), rig.min, rig.max);
    if (Math.abs(d - rig.goalDist) < 1e-4) return;
    e.preventDefault();
    rig.goalDist = d;
    rig.hold = 2;
  }, { passive: false });

  let home = null;
  function frame({ target, dist, pitch = 0.06, yaw = -0.3, radius, min, max }, instant = false) {
    home = { target: target.clone(), dist, pitch, yaw };
    rig.goalTarget.copy(target);
    rig.goalDist = dist; rig.goalPitch = pitch;
    rig.min = min ?? dist * 0.22; rig.max = max ?? dist * 1.5;
    if (instant || first) { rig.target.copy(target); rig.dist = dist * 1.35; rig.pitch = pitch + 0.1; first = false; }
    placeLights(target.y, radius);
  }
  const wrap = (a) => Math.atan2(Math.sin(a), Math.cos(a));
  function flyTo(p, { yaw = 0, dist, pitch = 0.05 }) {
    rig.goalTarget.copy(p); rig.goalDist = dist; rig.goalPitch = pitch; rig.goalYaw = rig.yaw + wrap(yaw - rig.yaw); rig.vyaw = 0; rig.hold = 1e9;
  }
  function reset() {
    if (!home) return;
    rig.goalTarget.copy(home.target); rig.goalDist = home.dist; rig.goalPitch = home.pitch; rig.goalYaw = rig.yaw + wrap(home.yaw - rig.yaw); rig.hold = 1.5;
  }

  let W = 1, slow = 0;
  function resize(w, h) {
    W = Math.max(1, w); H = Math.max(1, h);
    renderer.setSize(W, H, false);
    composer.setPixelRatio(dpr);
    composer.setSize(W, H);
    camera.aspect = W / H;
    grade.uniforms.uAspect.value = W / H;
    camera.updateProjectionMatrix();
  }

  const updaters = [];
  let time = 0, tick = 0;
  function step(dt) {
    dt = Math.min(dt, 0.05);
    time += dt;
    if (!rig.dragging) {
      if (rig.goalYaw !== null) {
        rig.yaw = damp(rig.yaw, rig.goalYaw, rig.snap, dt);
        if (Math.abs(rig.yaw - rig.goalYaw) < 0.002) rig.goalYaw = null;
      } else {
        rig.hold = Math.max(0, rig.hold - dt);
        const v = rig.auto && rig.hold === 0 ? 0.20 : 0;
        rig.vyaw = damp(rig.vyaw, v, 2.4, dt);
        rig.yaw += rig.vyaw * dt;
      }
    } else rig.vyaw *= Math.exp(-6 * dt);
    turntable.rotation.y = rig.yaw;
    rig.pitch = damp(rig.pitch, rig.goalPitch, 5, dt);
    rig.dist = damp(rig.dist, rig.goalDist, 3.6, dt);
    rig.target.x = damp(rig.target.x, rig.goalTarget.x, 3.6, dt);
    rig.target.y = damp(rig.target.y, rig.goalTarget.y, 3.6, dt);
    rig.target.z = damp(rig.target.z, rig.goalTarget.z, 3.6, dt);
    const sway = Math.sin(time * 0.25) * 0.012;
    const cp = Math.cos(rig.pitch);
    camera.position.set(rig.target.x + Math.sin(sway) * cp * rig.dist, Math.max(0.06, rig.target.y + Math.sin(rig.pitch) * rig.dist), rig.target.z + Math.cos(sway) * cp * rig.dist);
    camera.lookAt(rig.target);
    curInset.x = damp(curInset.x, (inset.l - inset.r) / 2, 6, dt);
    curInset.y = damp(curInset.y, (inset.t - inset.b) / 2, 6, dt);
    camera.setViewOffset(W, H, -curInset.x, -curInset.y, W, H);

    cur.dim = damp(cur.dim, dimGoal, dimGoal > cur.dim ? 3.0 : 7, dt);
    for (const k of ['env', 'key', 'warm', 'cool', 'fill', 'foot', 'back', 'expo']) cur[k] = damp(cur[k], look[k], 5, dt);
    key.color.lerp(keyC, 1 - Math.exp(-5 * dt));
    const R2 = Math.pow(size * 3.4, 1.6), d = cur.dim, fl = 1 + 0.03 * Math.sin(time * 9.0) * Math.sin(time * 3.7);
    key.intensity = 2.5 * R2 * cur.key * d;
    warm.intensity = 3.6 * R2 * cur.warm * (0.35 + 0.65 * d);
    cool.intensity = 3.4 * R2 * cur.cool * (0.35 + 0.65 * d);
    foot.intensity = 0.12 * Math.pow(size * 2.4, 1.8) * cur.foot * d * fl;
    fill.intensity = 0.40 * cur.fill * d;
    scene.environmentIntensity = cur.env * (0.12 + 0.88 * d);
    renderer.toneMappingExposure = 1.12 * cur.expo;
    grade.uniforms.uTime.value = time % 10;
    for (const u of updaters) u(time, dt, cur);
    if (tick++ % 2 === 0) renderer.shadowMap.needsUpdate = true;
    composer.render(dt);
  }

  const clock = new THREE.Clock();
  let running = true;
  renderer.setAnimationLoop(() => {
    const dt = clock.getDelta();
    if (!running) return;
    step(dt);
    // 掉帧自动降清晰度
    slow = dt > 0.034 ? slow + 1 : Math.max(0, slow - 0.5);
    if (slow > 50 && dpr > 1) { dpr = Math.max(1, dpr - 0.35); renderer.setPixelRatio(dpr); resize(W, H); slow = 0; }
  });

  return {
    THREE, renderer, scene, camera, turntable, rig, bloom, key,
    frame, flyTo, reset, resize, step,
    onUpdate: (f) => updaters.push(f),
    setTap: (f) => { onTap = f; },
    setInset: (i) => { inset = i; },
    setLook: (n) => { look = LIGHTS[n]; keyC.setHex(look.keyC); },
    setDim: (v) => { dimGoal = v; },
    setRunning: (v) => { running = v; if (v) clock.getDelta(); },
    snapshot() { step(0); return canvas.toDataURL('image/png'); },
  };
}
