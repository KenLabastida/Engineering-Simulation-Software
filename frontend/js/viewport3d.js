import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

function colorRamp(tNorm, field) {
  const t = Math.max(0, Math.min(1, tNorm));
  const stops = field === "pressure"
    ? [
        [0.0, 29, 78, 216],
        [0.3, 56, 189, 248],
        [0.5, 160, 174, 192],
        [0.72, 249, 115, 22],
        [1.0, 220, 38, 38],
      ]
    : [
        [0.0, 30, 64, 175],
        [0.25, 6, 182, 212],
        [0.5, 34, 197, 94],
        [0.78, 234, 179, 8],
        [1.0, 239, 68, 68],
      ];
  for (let i = 0; i < stops.length - 1; i++) {
    if (t <= stops[i + 1][0]) {
      const f = (t - stops[i][0]) / (stops[i + 1][0] - stops[i][0]);
      return [
        Math.round(stops[i][1] + (stops[i + 1][1] - stops[i][1]) * f),
        Math.round(stops[i][2] + (stops[i + 1][2] - stops[i][2]) * f),
        Math.round(stops[i][3] + (stops[i + 1][3] - stops[i][3]) * f),
      ];
    }
  }
  return [239, 68, 68];
}

export class Viewport3D {
  constructor(container, callbacks = {}) {
    this.container = container;
    this.cb = callbacks;
    this.partMeshes = new Map(); // part_id -> THREE.Mesh
    this.selectedId = null;
    this.hoveredId = null;
    this.outlineObj = null;
    this.modelGroup = new THREE.Group();
    this.sliceMesh = null;
    this.streamGroup = new THREE.Group();
    this.pulseMarkers = [];
    this.probeMode = false;
    this.xrayMode = false;
    this.downPos = { x: 0, y: 0 };
    this.raycaster = new THREE.Raycaster();
    this.pointer = new THREE.Vector2();
    this.loader = new GLTFLoader();
    this.domainBounds = null;
    this.currentTime = 0;
    this.active = true;

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(45, 16 / 9, 0.02, 400);
    this.camera.position.set(14, 10, 14);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.target.set(0, 2.5, 0);

    // Lighting
    this.hemi = new THREE.HemisphereLight(0xdbeafe, 0x334155, 0.95);
    this.scene.add(this.hemi);
    this.sun = new THREE.DirectionalLight(0xfff7ed, 1.35);
    this.sun.position.set(12, 22, 10);
    this.scene.add(this.sun);
    this.fill = new THREE.DirectionalLight(0x93c5fd, 0.45);
    this.fill.position.set(-14, 8, -10);
    this.scene.add(this.fill);

    // Grid & axes
    this.grid = new THREE.GridHelper(32, 32, 0x3b82f6, 0x334155);
    this.grid.position.y = 0.002;
    this.scene.add(this.grid);
    this.axes = new THREE.AxesHelper(2.5);
    this.axes.position.set(-6, 0.02, -6);
    this.scene.add(this.axes);

    this.scene.add(this.modelGroup);
    this.scene.add(this.streamGroup);

    this.applyTheme(document.documentElement.dataset.theme || "dark");
    this._bindEvents();
    this._resize();
    this._animate();
  }

  setActive(flag) {
    this.active = Boolean(flag);
    if (this.active) {
      this._resize();
      if (this.sliceMesh && this.sliceMesh.material && this.sliceMesh.material.map) {
        this.sliceMesh.material.map.needsUpdate = true;
        this.sliceMesh.material.needsUpdate = true;
      }
      this.renderer.render(this.scene, this.camera);
    }
  }

  applyTheme(theme) {
    const isLight = theme === "light";
    this.scene.background = new THREE.Color(isLight ? 0xe7edf5 : 0x0c1320);
    if (this.grid) this.scene.remove(this.grid);
    this.grid = new THREE.GridHelper(32, 32, isLight ? 0x64748b : 0x3b82f6, isLight ? 0xcbd5e1 : 0x263449);
    this.grid.position.y = 0.002;
    this.scene.add(this.grid);
  }

  _bindEvents() {
    this._onResize = () => this._resize();
    window.addEventListener("resize", this._onResize);
    if (typeof ResizeObserver !== "undefined") {
      this._ro = new ResizeObserver(() => this._resize());
      this._ro.observe(this.container);
    }

    const dom = this.renderer.domElement;
    dom.addEventListener("pointerdown", (e) => {
      this.downPos = { x: e.clientX, y: e.clientY };
    });
    dom.addEventListener("pointermove", (e) => this._handleHover(e));
    dom.addEventListener("pointerleave", () => {
      this.hoveredId = null;
      if (this.cb.onHover) this.cb.onHover(null);
    });
    dom.addEventListener("pointerup", (e) => {
      const moved = Math.hypot(e.clientX - this.downPos.x, e.clientY - this.downPos.y);
      if (moved > 5) return;
      this._handleClick(e);
    });
  }

  _resize() {
    const w = this.container.clientWidth;
    const h = this.container.clientHeight;
    if (w < 10 || h < 10) return;
    this.camera.aspect = w / Math.max(1, h);
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h, false);
  }

  _updatePointer(e) {
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    this.pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
  }

  _findPartId(obj) {
    let cur = obj;
    while (cur) {
      if (cur.name && cur.name.startsWith("part_")) return cur.name;
      if (cur.userData && cur.userData.partId) return cur.userData.partId;
      cur = cur.parent;
    }
    return null;
  }

  _handleHover(e) {
    this._updatePointer(e);
    this.raycaster.setFromCamera(this.pointer, this.camera);
    if (this.probeMode && this.sliceMesh && this.sliceMesh.visible) {
      const hits = this.raycaster.intersectObject(this.sliceMesh, false);
      this.renderer.domElement.style.cursor = hits.length ? "crosshair" : "grab";
      return;
    }
    const meshes = Array.from(this.partMeshes.values());
    const hits = this.raycaster.intersectObjects(meshes, true);
    if (hits.length > 0) {
      const pid = this._findPartId(hits[0].object);
      if (pid) {
        this.hoveredId = pid;
        this.renderer.domElement.style.cursor = "pointer";
        if (this.cb.onHover) this.cb.onHover(pid);
        return;
      }
    }
    this.hoveredId = null;
    this.renderer.domElement.style.cursor = "grab";
    if (this.cb.onHover) this.cb.onHover(null);
  }

  _handleClick(e) {
    this._updatePointer(e);
    this.raycaster.setFromCamera(this.pointer, this.camera);
    if (this.probeMode && this.sliceMesh && this.sliceMesh.visible) {
      const hits = this.raycaster.intersectObject(this.sliceMesh, false);
      if (hits.length > 0 && this.cb.onProbe) {
        const pt = hits[0].point;
        this.cb.onProbe(pt.x, pt.y, pt.z);
        return;
      }
    }
    const meshes = Array.from(this.partMeshes.values());
    const hits = this.raycaster.intersectObjects(meshes, true);
    if (hits.length > 0) {
      const pid = this._findPartId(hits[0].object);
      if (pid) {
        this.selectPart(pid);
        if (this.cb.onSelect) this.cb.onSelect(pid);
      }
    }
  }

  loadModel(url, fitCamera = true) {
    return new Promise((resolve, reject) => {
      this.loader.load(
        url,
        (gltf) => {
          this.modelGroup.clear();
          this.partMeshes.clear();
          if (this.outlineObj) {
            this.scene.remove(this.outlineObj);
            this.outlineObj = null;
          }
          const root = gltf.scene;
          root.traverse((obj) => {
            if (obj.isMesh) {
              const pid = this._findPartId(obj);
              if (pid) {
                obj.userData.partId = pid;
                this.partMeshes.set(pid, obj);
              }
              if (obj.material) {
                obj.material = obj.material.clone();
                obj.material.side = THREE.DoubleSide;
                obj.userData.origOpacity = obj.material.opacity;
                obj.userData.origTransparent = obj.material.transparent;
              }
            }
          });
          this.modelGroup.add(root);
          this.setXRay(this.xrayMode);
          if (fitCamera) this.fitCamera();
          if (this.selectedId && this.partMeshes.has(this.selectedId)) {
            this.selectPart(this.selectedId);
          }
          resolve();
        },
        undefined,
        (err) => reject(err)
      );
    });
  }

  fitCamera() {
    const box = new THREE.Box3().setFromObject(this.modelGroup);
    if (box.isEmpty()) return;
    const size = box.getSize(new THREE.Vector3());
    const center = box.getCenter(new THREE.Vector3());
    const maxDim = Math.max(size.x, size.y, size.z, 0.25);
    const dist = maxDim * 1.95;
    this.controls.target.copy(center);
    this.camera.position.set(center.x + dist * 0.85, center.y + dist * 0.55, center.z + dist * 0.95);
    this.camera.near = Math.max(0.005, maxDim * 0.005);
    this.camera.far = Math.max(200, maxDim * 60);
    this.camera.updateProjectionMatrix();
    this.controls.update();

    const gSize = Math.max(10, Math.ceil(maxDim * 3.5));
    this.axes.scale.setScalar(Math.max(0.15, maxDim * 0.22));
    this.axes.position.set(center.x - maxDim * 0.75, 0.01, center.z - maxDim * 0.75);
    if (this.grid) {
      this.grid.scale.setScalar(gSize / 32);
      this.grid.position.set(center.x, 0.002, center.z);
    }
  }

  selectPart(partId) {
    this.selectedId = partId;
    if (this.outlineObj) {
      this.scene.remove(this.outlineObj);
      this.outlineObj.geometry.dispose();
      this.outlineObj.material.dispose();
      this.outlineObj = null;
    }
    const mesh = this.partMeshes.get(partId);
    if (!mesh) return;
    const edges = new THREE.EdgesGeometry(mesh.geometry, 20);
    const mat = new THREE.LineBasicMaterial({ color: 0x38bdf8, depthTest: true });
    this.outlineObj = new THREE.LineSegments(edges, mat);
    mesh.updateWorldMatrix(true, false);
    this.outlineObj.applyMatrix4(mesh.matrixWorld);
    this.scene.add(this.outlineObj);
  }

  setXRay(enabled) {
    this.xrayMode = enabled;
    this.partMeshes.forEach((mesh) => {
      if (!mesh.material) return;
      if (enabled) {
        mesh.material.transparent = true;
        mesh.material.opacity = Math.min(mesh.userData.origOpacity ?? 1, 0.28);
        mesh.material.depthWrite = false;
      } else {
        const origT = mesh.userData.origTransparent ?? false;
        mesh.material.transparent = origT;
        mesh.material.opacity = mesh.userData.origOpacity ?? 1;
        mesh.material.depthWrite = !origT;
      }
      mesh.material.needsUpdate = true;
    });
  }

  clearOverlays() {
    if (this.sliceMesh) {
      this.scene.remove(this.sliceMesh);
      this.sliceMesh.geometry.dispose();
      if (this.sliceMesh.material.map) this.sliceMesh.material.map.dispose();
      this.sliceMesh.material.dispose();
      this.sliceMesh = null;
    }
    this.streamGroup.clear();
    this.pulseMarkers = [];
  }

  setSlicePlane(sliceData, dmin, dmax, gridShape, visible = true) {
    if (this.sliceMesh) {
      this.scene.remove(this.sliceMesh);
      this.sliceMesh.geometry.dispose();
      if (this.sliceMesh.material.map) this.sliceMesh.material.map.dispose();
      this.sliceMesh.material.dispose();
      this.sliceMesh = null;
    }
    if (!sliceData || !visible) return;
    this.domainBounds = { dmin, dmax, gridShape };

    const rows = sliceData.shape[0];
    const cols = sliceData.shape[1];
    const canvas = document.createElement("canvas");
    canvas.width = cols;
    canvas.height = rows;
    const ctx = canvas.getContext("2d");
    const img = ctx.createImageData(cols, rows);
    const vmin = sliceData.vmin;
    const vmax = sliceData.vmax;
    const span = Math.max(1e-5, vmax - vmin);

    for (let r = 0; r < rows; r++) {
      // Flip row so array index 0 sits at min coordinate (Canvas Y=0 is top)
      const destR = rows - 1 - r;
      for (let c = 0; c < cols; c++) {
        const o = (destR * cols + c) * 4;
        const act = sliceData.mask[r][c];
        const sol = sliceData.solid[r][c];
        if (act === -1 && sol === 0) {
          img.data[o + 3] = 0;
          continue;
        }
        if (sol > 0 && sliceData.field !== "temp") {
          img.data[o] = 20; img.data[o + 1] = 28; img.data[o + 2] = 42; img.data[o + 3] = 45;
          continue;
        }
        const val = sliceData.values[r][c];
        const rgb = colorRamp((val - vmin) / span, sliceData.field);
        img.data[o] = rgb[0];
        img.data[o + 1] = rgb[1];
        img.data[o + 2] = rgb[2];
        img.data[o + 3] = sol > 0 ? 225 : 200;
      }
    }
    ctx.putImageData(img, 0, 0);
    const tex = new THREE.CanvasTexture(canvas);
    tex.magFilter = THREE.LinearFilter;
    tex.minFilter = THREE.LinearFilter;
    tex.generateMipmaps = false;
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.needsUpdate = true;

    const sx = dmax[0] - dmin[0];
    const sy = dmax[1] - dmin[1];
    const sz = dmax[2] - dmin[2];
    const cx = 0.5 * (dmin[0] + dmax[0]);
    const cy = 0.5 * (dmin[1] + dmax[1]);
    const cz = 0.5 * (dmin[2] + dmax[2]);
    const ax = sliceData.axis;

    let geo;
    const mat = new THREE.MeshBasicMaterial({ map: tex, transparent: true, opacity: 0.90, side: THREE.DoubleSide, depthWrite: false });
    if (ax === "z") {
      geo = new THREE.PlaneGeometry(sx, sy);
      this.sliceMesh = new THREE.Mesh(geo, mat);
      const frac = (sliceData.index + 0.5) / gridShape[2];
      this.sliceMesh.position.set(cx, cy, dmin[2] + frac * sz);
    } else if (ax === "y") {
      geo = new THREE.PlaneGeometry(sx, sz);
      this.sliceMesh = new THREE.Mesh(geo, mat);
      this.sliceMesh.rotation.x = Math.PI / 2;
      const frac = (sliceData.index + 0.5) / gridShape[1];
      this.sliceMesh.position.set(cx, dmin[1] + frac * sy, cz);
    } else {
      geo = new THREE.PlaneGeometry(sz, sy);
      this.sliceMesh = new THREE.Mesh(geo, mat);
      this.sliceMesh.rotation.y = Math.PI / 2;
      const frac = (sliceData.index + 0.5) / gridShape[0];
      this.sliceMesh.position.set(dmin[0] + frac * sx, cy, cz);
    }
    this.sliceMesh.renderOrder = 2;
    this.sliceMesh.frustumCulled = false;
    this.sliceMesh.visible = true;
    this.scene.add(this.sliceMesh);
  }

  setStreamlines(lines, ranges, field = "speed", visible = true) {
    this.streamGroup.clear();
    this.pulseMarkers = [];
    this.streamGroup.visible = visible;
    if (!lines || !lines.length) return;

    const rKey = field === "temp" ? "temperature" : "speed";
    const [rmin, rmax] = (ranges && ranges[rKey]) || [0, 5];
    const span = Math.max(0.1, rmax - rmin);

    const sphereGeo = new THREE.SphereGeometry(0.06, 6, 6);
    const pulseMat = new THREE.MeshBasicMaterial({ color: 0xffffff });

    for (let li = 0; li < lines.length; li++) {
      const pts = lines[li];
      if (pts.length < 3) continue;
      const positions = [];
      const colors = [];
      const vecs = [];
      for (let i = 0; i < pts.length; i++) {
        const [x, y, z, spd, temp] = pts[i];
        positions.push(x, y, z);
        vecs.push(new THREE.Vector3(x, y, z));
        const val = field === "temp" ? temp : spd;
        const rgb = colorRamp((val - rmin) / span, field === "pressure" ? "speed" : field);
        colors.push(rgb[0] / 255, rgb[1] / 255, rgb[2] / 255);
      }
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
      geo.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
      const mat = new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.85 });
      this.streamGroup.add(new THREE.Line(geo, mat));

      if (li % 2 === 0 && vecs.length >= 6) {
        const m = new THREE.Mesh(sphereGeo, pulseMat);
        // Scale pulse dot relative to scene size
        const scale = Math.max(0.4, Math.min(2.2, vecs[0].distanceTo(vecs[vecs.length - 1]) * 0.015));
        m.scale.setScalar(scale);
        this.streamGroup.add(m);
        this.pulseMarkers.push({ mesh: m, vecs, phase: Math.random(), speed: 0.16 + Math.random() * 0.18 });
      }
    }
  }

  _animate() {
    this._raf = requestAnimationFrame(() => this._animate());
    if (!this.active) return;
    this.controls.update();
    if (this.streamGroup.visible && this.pulseMarkers.length > 0) {
      for (const pm of this.pulseMarkers) {
        pm.phase = (pm.phase + pm.speed * 0.016) % 1.0;
        const fidx = pm.phase * (pm.vecs.length - 1);
        const i0 = Math.floor(fidx);
        const i1 = Math.min(pm.vecs.length - 1, i0 + 1);
        pm.mesh.position.lerpVectors(pm.vecs[i0], pm.vecs[i1], fidx - i0);
      }
    }
    this.renderer.render(this.scene, this.camera);
  }
}
