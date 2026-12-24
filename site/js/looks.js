// 模型载入后的材质升级：按名称前缀给油彩、绸缎、发丝、金饰各自的质感。
import * as THREE from 'three';

const phys = (m) => {
  if (m.isMeshPhysicalMaterial) return m;
  const p = new THREE.MeshPhysicalMaterial();
  THREE.MeshStandardMaterial.prototype.copy.call(p, m);
  p.defines = { STANDARD: '', PHYSICAL: '' };
  return p;
};

function upgrade(src) {
  const n = src.name;
  let m = src;
  if (/^Face_/.test(n)) {
    m = phys(src);
    m.clearcoat = 0.32; m.clearcoatRoughness = 0.38; m.normalScale.set(0.9, 0.9); m.envMapIntensity = 0.85;
    m.sheen = 0; m.metalness = 1;
  } else if (/^(Hair_|Feather)/.test(n)) {
    m = phys(src);
    m.transparent = false; m.alphaTest = 0.32; m.alphaToCoverage = true; m.side = THREE.DoubleSide; m.depthWrite = true;
    if (/^Hair_/.test(n)) {
      m.anisotropy = 0.75; m.anisotropyRotation = Math.PI / 2; m.roughness = /black/.test(n) ? 0.40 : 0.5; m.sheen = 0;
      m.envMapIntensity = /black/.test(n) ? 0.45 : 0.6; m.specularIntensity = /black/.test(n) ? 0.32 : 0.6;
      // 发片正反两面都用朝外的体积法线，避免背面发黑
      m.onBeforeCompile = (s) => { s.fragmentShader = s.fragmentShader.replace('#include <normal_fragment_begin>', THREE.ShaderChunk.normal_fragment_begin.replace('gl_FrontFacing ? 1.0 : - 1.0', '1.0')); };
      m.customProgramCacheKey = () => 'hair';
    }
  } else if (/^(Cloth_|Satin|Silk|Gauze)/.test(n)) {
    m = phys(src);
    m.side = THREE.DoubleSide; m.sheen = 0.22; m.sheenRoughness = 0.45;
    m.sheenColor = /white|Silk/i.test(n) ? new THREE.Color(0xfff4e6) : new THREE.Color(0xffe6d2).multiplyScalar(0.5);
    if (/Silk/.test(n)) { m.roughness = 0.42; m.envMapIntensity = 0.7; }
    if (/fan/.test(n)) { m.metalness = 0.25; m.color.setScalar(0.62); m.sheen = 0; }
    if (/Silk/.test(n)) m.color.multiplyScalar(0.82);
    m.envMapIntensity = /Gauze/.test(n) ? 1.0 : 0.9;
  } else if (/^Pom_/.test(n)) {
    m = phys(src);
    m.sheen = 0.7; m.sheenRoughness = 0.6; m.sheenColor = src.color.clone().lerp(new THREE.Color(1, 1, 1), 0.06); m.side = THREE.DoubleSide;
  } else if (/^Gold/.test(n)) { m.envMapIntensity = 1.35; m.roughness = 0.23; } else if (/^(Ruby|Jade|Pearl|Cui)/.test(n)) {
    m = phys(src); m.clearcoat = 1; m.clearcoatRoughness = 0.08; m.envMapIntensity = 1.2;
    if (/^Cui/.test(n)) { m.iridescence = 0.6; m.iridescenceIOR = 1.5; m.iridescenceThicknessRange = [180, 420]; }
  } else if (/^Eye_/.test(n)) { m = phys(src); m.clearcoat = 1; m.clearcoatRoughness = 0.02; m.roughness = 0.25; m.envMapIntensity = 1.1; } else if (/^Skin/.test(n)) { m = phys(src); m.sheen = 0.5; m.sheenColor = new THREE.Color(0xff9a80); m.sheenRoughness = 0.5; }
  for (const k of ['map', 'normalMap', 'roughnessMap']) if (m[k]) m[k].anisotropy = 8;
  m.userData.ready = true;
  m.needsUpdate = true;
  return m;
}

export function prepare(root) {
  const done = new Map();
  root.traverse((o) => {
    if (!o.isMesh) return;
    o.castShadow = o.receiveShadow = true;
    const f = (m) => { if (m.userData.ready) return m; const k = m.uuid; if (!done.has(k)) done.set(k, upgrade(m)); return done.get(k); };
    o.material = Array.isArray(o.material) ? o.material.map(f) : f(o.material);
    if (/^(Hair_|Feather|Eye_|Pearl)/.test(o.material.name)) o.castShadow = /^Hair_(black|red)$/.test(o.material.name);
  });
  return root;
}
