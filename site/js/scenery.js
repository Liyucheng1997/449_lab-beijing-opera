// 布景：守旧大幕、台柱、宫灯、台毯、转台、浮尘。全部程序化搭建，绣幕与台毯为自绘刺绣贴图。
import * as THREE from 'three';

const TL = new THREE.TextureLoader();
const tex = (n, srgb = false) => {
  const t = TL.load(`textures/${n}.webp`);
  if (srgb) t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 8;
  return t;
};

export function materials() {
  return {
    lacquer: new THREE.MeshPhysicalMaterial({ color: 0x4a0709, roughness: 0.32, clearcoat: 1, clearcoatRoughness: 0.14 }),
    ebony: new THREE.MeshPhysicalMaterial({ color: 0x120a08, roughness: 0.4, clearcoat: 0.8, clearcoatRoughness: 0.2 }),
    gold: new THREE.MeshStandardMaterial({ color: 0xffbf5a, metalness: 1, roughness: 0.3 }),
    goldDim: new THREE.MeshStandardMaterial({ color: 0xb8802f, metalness: 1, roughness: 0.46 }),
    velvet: new THREE.MeshPhysicalMaterial({ color: 0x4e0508, roughness: 0.9, sheen: 1, sheenRoughness: 0.4, sheenColor: 0xc8202c, side: THREE.DoubleSide }),
  };
}

function lathe(pts, mat, seg = 96) {
  const m = new THREE.Mesh(new THREE.LatheGeometry(pts.map((p) => new THREE.Vector2(p[0], p[1])), seg), mat);
  m.castShadow = m.receiveShadow = true;
  return m;
}
function hoop(r, t, y, mat) {
  const m = new THREE.Mesh(new THREE.TorusGeometry(r, t, 12, 128), mat);
  m.rotation.x = Math.PI / 2;
  m.position.y = y;
  m.castShadow = true;
  return m;
}

function drapeGeometry(w, h, nx, ny, fold) {
  const g = new THREE.PlaneGeometry(w, h, nx, ny);
  const p = g.attributes.position;
  for (let i = 0; i < p.count; i++) {
    const [x, y, z] = fold(p.getX(i), p.getY(i), 0);
    p.setXYZ(i, x, y, z);
  }
  g.computeVertexNormals();
  return g;
}

export function buildScenery(stage) {
  const { scene, turntable, onUpdate } = stage;
  const M = materials();
  const set = new THREE.Group();
  scene.add(set);

  // ---- 大幕（守旧）
  const W = 9.6, H = 4.8, Z = -2.9;
  const blur = { value: 0 };
  const cur = new THREE.MeshPhysicalMaterial({ map: tex('curtain_base', true), normalMap: tex('curtain_nrm'), roughnessMap: tex('curtain_orm'), metalnessMap: tex('curtain_orm'), metalness: 0.75, roughness: 1, sheen: 0.35, sheenRoughness: 0.5, sheenColor: 0xff8a70, envMapIntensity: 0.30 });
  cur.normalScale.set(0.8, 0.8);
  cur.onBeforeCompile = (s) => {
    s.uniforms.uBlur = blur;
    s.fragmentShader = s.fragmentShader.replace('#include <common>', '#include <common>\nuniform float uBlur;')
      .replace('#include <map_fragment>', 'diffuseColor *= texture2D( map, vMapUv, uBlur );');
  };
  const back = new THREE.Mesh(drapeGeometry(W, H, 420, 20, (x, y) => {
    const k = 0.62 + 0.38 * (0.5 - y / H);
    return [x, y, k * (0.085 * Math.sin(x * 9.2) + 0.03 * Math.sin(x * 21 + 1.3) + 0.02 * Math.sin(x * 4 + y))];
  }), cur);
  back.position.set(0, H / 2 + 0.02, Z);
  back.receiveShadow = true;
  back.userData.k = 5;
  set.add(back);

  // ---- 两侧绒幕、垂幔
  for (const s of [1, -1]) {
    const g = drapeGeometry(2.0, 5.4, 160, 30, (x, y) => {
      const t = Math.max(0, (y + 0.6) / 3.3);
      const pull = 1 - 0.55 * Math.exp(-Math.pow((y + 0.9) / 0.6, 2));
      return [x * pull * (0.8 + 0.2 * t) + s * 0.55 * (1 - pull), y, 0.13 * Math.sin(x * 17) * pull + 0.05 * Math.sin(x * 31 + 2)];
    });
    const m = new THREE.Mesh(g, M.velvet);
    m.position.set(s * 4.35, 2.7, Z + 1.15);
    m.receiveShadow = m.castShadow = true;
    set.add(m);
    const tie = hoop(0.36, 0.035, 1.8, M.gold);
    tie.scale.set(1.25, 0.5, 1);
    tie.position.set(s * 4.62, 1.8, Z + 1.15);
    set.add(tie);
  }
  for (let i = 0; i < 5; i++) {
    const w = 2.15;
    const g = drapeGeometry(w, 1, 60, 20, (x, y) => {
      const u = x / w * 2, v = 0.5 - y;
      const sag = (1 - u * u);
      return [x, 0.5 - v * (0.32 + 0.62 * sag), 0.10 * Math.sin(v * 15 + sag * 2.0) * (0.4 + sag) + 0.12 * sag];
    });
    const m = new THREE.Mesh(g, M.velvet);
    m.position.set((i - 2) * 1.98, 4.28, Z + 0.55);
    set.add(m);
    const fr = [];
    for (let k = 0; k <= 40; k++) { const u = (k / 40) * 2 - 1; fr.push(new THREE.Vector3((i - 2) * 1.98 + (u * w) / 2, 4.28 + 0.5 - (0.32 + 0.62 * (1 - u * u)), Z + 0.55 + 0.12 * (1 - u * u) + 0.05)); }
    set.add(new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(fr), 80, 0.022, 8), M.gold));
  }

  // ---- 台柱
  for (const s of [1, -1]) {
    const c = lathe([[0.001, 0], [0.24, 0], [0.24, 0.05], [0.2, 0.08], [0.21, 0.16], [0.15, 0.24], [0.13, 0.3], [0.13, 5], [0.001, 5]], M.lacquer, 48);
    c.position.set(s * 3.15, 0, Z + 0.85);
    set.add(c);
    for (const y of [0.32, 0.42, 4.05]) { const h = hoop(0.135, 0.012, y, M.gold); h.position.x = s * 3.15; h.position.z = Z + 0.85; set.add(h); }
  }

  // ---- 宫灯
  const lamps = [];
  const silk = new THREE.MeshStandardMaterial({ color: 0xd9a066, emissive: 0xff8a38, emissiveIntensity: 0.85, roughness: 0.8 });
  for (const s of [1, -1]) {
    const g = new THREE.Group();
    const body = lathe([[0.001, -0.17], [0.12, -0.17], [0.2, -0.1], [0.235, 0], [0.2, 0.1], [0.12, 0.17], [0.001, 0.17]], silk, 48);
    body.castShadow = false;
    g.add(body);
    for (let k = 0; k < 8; k++) {
      const pts = [[0.12, -0.17], [0.203, -0.1], [0.239, 0], [0.203, 0.1], [0.12, 0.17]].map(([r, y]) => new THREE.Vector3(Math.cos(k * Math.PI / 4) * r, y, Math.sin(k * Math.PI / 4) * r));
      g.add(new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), 20, 0.006, 6), M.gold));
    }
    g.add(hoop(0.122, 0.014, -0.175, M.gold), hoop(0.122, 0.014, 0.175, M.gold));
    const cap = lathe([[0.001, 0.26], [0.03, 0.25], [0.05, 0.2], [0.2, 0.19], [0.2, 0.175], [0.001, 0.175]], M.lacquer, 6);
    g.add(cap);
    const tas = lathe([[0.001, -0.62], [0.045, -0.6], [0.034, -0.34], [0.018, -0.29], [0.024, -0.25], [0.001, -0.18]], M.velvet, 24);
    g.add(tas);
    const wire = new THREE.Mesh(new THREE.CylinderGeometry(0.006, 0.006, 2.2), M.goldDim);
    wire.position.y = 1.35;
    g.add(wire);
    g.position.set(s * 2.25, 3.05, Z + 1.25);
    const L = new THREE.PointLight(0xff9a4a, 0, 4.2, 1.7);
    g.add(L);
    lamps.push({ g, L, s });
    set.add(g);
  }

  // ---- 台面
  const floorTex = plankTexture();
  const floor = new THREE.Mesh(new THREE.CircleGeometry(9, 96), new THREE.MeshPhysicalMaterial({ map: floorTex.c, roughnessMap: floorTex.r, roughness: 0.62, clearcoat: 0.35, clearcoatRoughness: 0.32, envMapIntensity: 0.7 }));
  floor.rotation.x = -Math.PI / 2;
  floor.receiveShadow = true;
  set.add(floor);

  // ---- 转台：金沿红漆圆台 + 绣毯
  const disc = new THREE.Group();
  disc.add(lathe([[0.001, 0.055], [1.16, 0.055], [1.19, 0.045], [1.2, 0.02], [1.2, 0], [0.001, 0]], M.lacquer, 128), hoop(1.19, 0.013, 0.05, M.gold));
  const rug = new THREE.Mesh(new THREE.CircleGeometry(1.13, 128), new THREE.MeshPhysicalMaterial({ map: tex('carpet_base', true), normalMap: tex('carpet_nrm'), roughnessMap: tex('carpet_orm'), metalnessMap: tex('carpet_orm'), metalness: 0.7, roughness: 1, sheen: 0.12, sheenColor: 0xff5a40, sheenRoughness: 0.5, envMapIntensity: 0.45, color: 0xc9c9c9 }));
  rug.rotation.x = -Math.PI / 2;
  rug.position.y = 0.0575;
  rug.receiveShadow = true;
  disc.add(rug);
  turntable.add(disc);

  // ---- 头像高几
  const stand = new THREE.Group();
  const T = 1.328 + 0.055;
  stand.add(lathe([[0.001, T - 0.012], [0.235, T - 0.012], [0.245, T - 0.022], [0.245, T - 0.045], [0.215, T - 0.06], [0.16, T - 0.075], [0.09, T - 0.11], [0.06, T - 0.18], [0.075, T - 0.24], [0.058, T - 0.3], [0.05, T - 0.6], [0.066, T - 0.72], [0.05, T - 0.8], [0.07, 0.42], [0.12, 0.26], [0.2, 0.16], [0.26, 0.12], [0.27, 0.08], [0.27, 0.055]], M.ebony));
  for (const [r, y] of [[0.246, T - 0.034], [0.078, T - 0.24], [0.068, T - 0.72], [0.262, 0.115], [0.092, T - 0.11]]) stand.add(hoop(r, 0.006, y, M.gold));
  stand.children[0].scale.z = 0.86;
  turntable.add(stand);

  // ---- 浮尘
  const N = 420, pos = new Float32Array(N * 3), seed = new Float32Array(N);
  for (let i = 0; i < N; i++) { pos.set([(Math.random() - 0.5) * 6, Math.random() * 3.6, Math.random() * 5 - 2.4], i * 3); seed[i] = Math.random() * 100; }
  const pg = new THREE.BufferGeometry();
  pg.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  pg.setAttribute('seed', new THREE.BufferAttribute(seed, 1));
  const dust = new THREE.Points(pg, new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    uniforms: { t: { value: 0 }, k: { value: 1 } },
    vertexShader: 'attribute float seed; uniform float t; varying float a; void main(){ vec3 p=position; p.x+=sin(t*.11+seed)*.35; p.y=mod(p.y+t*.018+sin(t*.2+seed)*.08,3.6); p.z+=cos(t*.09+seed)*.3; vec4 m=modelViewMatrix*vec4(p,1.); gl_Position=projectionMatrix*m; gl_PointSize=clamp(9./-m.z,1.,5.); a=.30+.30*sin(t*.7+seed*3.); }',
    fragmentShader: 'varying float a; uniform float k; void main(){ float d=length(gl_PointCoord-.5); gl_FragColor=vec4(1.,.82,.55,smoothstep(.5,.0,d)*a*.55*k); }',
  }));
  scene.add(dust);

  const washL = new THREE.SpotLight(0xffb070, 0, 9, 0.75, 1, 1.2);
  const washR = washL.clone();
  washL.position.set(-3.0, 4.6, 1.2); washR.position.set(3.0, 4.6, 1.2);
  washL.target.position.set(-1.2, 1.6, Z); washR.target.position.set(1.2, 1.6, Z);
  scene.add(washL, washL.target, washR, washR.target);

  onUpdate((t, dt, c) => {
    dust.material.uniforms.t.value = t;
    dust.material.uniforms.k.value = 0.3 + 0.7 * c.dim;
    const f = 1 + 0.05 * Math.sin(t * 7.3) * Math.sin(t * 2.9);
    for (const l of lamps) {
      l.g.rotation.z = Math.sin(t * 0.7 + l.s) * 0.018;
      l.L.intensity = 3.0 * f * (0.5 + 0.5 * c.back);
    }
    silk.emissiveIntensity = 0.72 * f;
    washL.intensity = washR.intensity = back.userData.k * c.back * (0.25 + 0.75 * c.dim);
  });

  return {
    stand,
    setMode(mask) { stand.visible = mask; blur.value = mask ? 4.4 : 1.5; back.userData.k = mask ? 1.7 : 4.2; cur.envMapIntensity = mask ? 0.10 : 0.3; cur.color.setScalar(mask ? 0.30 : 0.36); cur.sheen = mask ? 0.1 : 0.3; dust.visible = true; },
  };
}

function plankTexture() {
  const S = 1024;
  const mk = () => { const c = document.createElement('canvas'); c.width = c.height = S; return c; };
  const c = mk(), r = mk(), a = c.getContext('2d'), b = r.getContext('2d');
  const n = 12, w = S / n;
  for (let i = 0; i < n; i++) {
    const l = 19 + Math.random() * 7;
    a.fillStyle = `hsl(${12 + Math.random() * 7} 46% ${l}%)`;
    a.fillRect(i * w, 0, w, S);
    b.fillStyle = `rgb(0,${150 + Math.random() * 40 | 0},0)`;
    b.fillRect(i * w, 0, w, S);
    for (let k = 0; k < 70; k++) {
      a.strokeStyle = `rgba(${Math.random() < 0.5 ? '10,3,2' : '120,60,34'},${0.04 + Math.random() * 0.13})`;
      a.lineWidth = 0.6 + Math.random() * 1.8;
      const x = i * w + Math.random() * w, d = (Math.random() - 0.5) * 14;
      a.beginPath(); a.moveTo(x, 0); a.bezierCurveTo(x + d, S * 0.3, x - d, S * 0.6, x, S); a.stroke();
    }
    a.fillStyle = 'rgba(0,0,0,.75)'; a.fillRect(i * w, 0, 2.2, S);
    const y = Math.random() * S; a.fillRect(i * w, y, w, 2.2);
    b.fillStyle = 'rgb(0,255,0)'; b.fillRect(i * w, 0, 2.2, S);
  }
  const wrap = (cv, srgb) => { const t = new THREE.CanvasTexture(cv); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(8, 8); t.anisotropy = 8; if (srgb) t.colorSpace = THREE.SRGBColorSpace; return t; };
  return { c: wrap(c, true), r: wrap(r) };
}
