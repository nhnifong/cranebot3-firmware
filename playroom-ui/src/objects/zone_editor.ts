import * as THREE from 'three';
import type { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { nf } from '../generated/proto_bundle.js';
import { ZoneOverlay, outline, roomToThree, zoneBottom, zoneColor, zoneTop } from './zones';

// (m) no dimension of a zone can be dragged smaller than this
const MIN_SIZE_M = 0.05;
// (m) no edge of a polygon can be dragged shorter than this
const MIN_EDGE_M = 0.01;
// (m) a bottom dragged this close to the floor lands on it
const FLOOR_SNAP_M = 0.02;
// a floor-aligned bottom sits just above z=0 so it doesn't z-fight with the floor
const FLOOR_ALIGNED_Z = 0.0001;
// (m) highlights sit this far out from their face so they draw over it
const HIGHLIGHT_OFFSET_M = 0.002;
const HOVER_OPACITY = 0.3;
const DRAG_OPACITY = 0.5;
// (1/px) when a face's normal points almost straight at the camera, dragging follows the
// pointer's screen height instead, at this many meters per pixel per meter of view distance
const SCREEN_DRAG_SCALE = 0.002;
// (m) a new keep out zone is a box or circle this wide and tall, standing on the floor
const NEW_KEEP_OUT_SIZE_M = 0.5;
// (m) a new keep in zone is this wide and has no height limits
const NEW_KEEP_IN_SIZE_M = 1.0;

export type ZoneShape = 'box' | 'circle';

type Face =
  | { kind: 'top' }
  | { kind: 'bottom' }
  | { kind: 'edge'; edge: number }
  | { kind: 'radius' };

interface Hover {
  zoneIndex: number;
  face: Face;
  // where the face was picked and its outward normal, both in scene coordinates
  point: THREE.Vector3;
  axis: THREE.Vector3;
}

interface Drag extends Hover {
  original: nf.common.IZone;
  pointerId: number;
  // null when the drag follows the pointer's screen height instead of the normal
  startT: number | null;
  startY: number;
  latest: nf.common.IZone | null;
}

type V2 = { x: number; y: number };

export interface ZoneEditorOptions {
  scene: THREE.Scene;
  camera: THREE.Camera;
  dom: HTMLElement;
  controls: OrbitControls;
  overlay: ZoneOverlay;
  /** Called with the whole zone list when a drag changes a zone. */
  onCommit: (zones: nf.common.IZone[]) => void;
  /** Called when editing is turned on or off, including by the Escape key. */
  onActiveChange?: (active: boolean) => void;
  /** Called when zones are added, removed or replaced, but not on every frame of a drag. */
  onZonesChange?: (zones: nf.common.IZone[]) => void;
}

/**
 * Zone editing in the 3D view. While active, hovering a face of a zone highlights it, and
 * dragging it moves it along its normal: the top and bottom change the zone's height
 * limits, a side of a polygon moves that edge, and the side of a circle changes its radius.
 * Each finished drag sends the robot the whole zone list.
 */
export class ZoneEditor {
  public active = false;
  private hover: Hover | null = null;
  private drag: Drag | null = null;
  private highlight: THREE.Mesh | null = null;
  private highlightKey = '';
  // zones that arrived from the robot mid-drag, drawn once the drag ends
  private pending: nf.common.IZone[] | null = null;
  private raycaster = new THREE.Raycaster();
  private opts: ZoneEditorOptions;

  constructor(opts: ZoneEditorOptions) {
    this.opts = opts;
    const dom = opts.dom;
    // capture, so a press on a face is claimed before OrbitControls starts rotating
    dom.addEventListener('pointerdown', (e) => this.onDown(e), { capture: true });
    dom.addEventListener('pointermove', (e) => this.onMove(e));
    dom.addEventListener('pointerup', (e) => this.onUp(e));
    dom.addEventListener('pointercancel', () => this.cancelDrag());
    dom.addEventListener('pointerleave', () => {
      if (!this.drag) this.setHover(null);
    });
    window.addEventListener('keydown', (e) => {
      if (e.key !== 'Escape' || !this.active) return;
      if (this.drag) this.cancelDrag();
      else this.setActive(false);
    });
  }

  public setActive(active: boolean) {
    if (active === this.active) return;
    this.active = active;
    if (!active) {
      this.cancelDrag();
      this.setHover(null);
    }
    this.opts.onActiveChange?.(active);
  }

  /** Draw the zones the robot reports. Held back while a face is being dragged. */
  public setZones(zones: nf.common.IZone[]) {
    if (this.drag) {
      this.pending = zones;
      return;
    }
    this.opts.overlay.setZones(zones);
    this.setHover(null);
    this.opts.onZonesChange?.(zones);
  }

  /** Add a zone centered under the point the camera orbits, and save. */
  public addZone(kind: nf.common.ZoneKind, shape: ZoneShape) {
    const target = this.opts.controls.target;
    const zones = this.opts.overlay.zones();
    const zone = newZone(kind, shape, target.x, -target.z, zones);
    // shown, unlike the zones that were there when the page opened, so it can be placed
    this.opts.overlay.setHidden(zone.name ?? '', false);
    this.save([...zones, zone]);
  }

  public deleteZone(index: number) {
    const zone = this.opts.overlay.zones()[index];
    // so a zone that later arrives with the same name starts hidden like the rest
    if (zone) this.opts.overlay.setHidden(zone.name ?? '', true);
    this.save(this.opts.overlay.zones().filter((_, i) => i !== index));
  }

  public renameZone(index: number, name: string) {
    const zones = this.opts.overlay.zones().map(cloneZone);
    if (!zones[index] || zones[index].name === name) return;
    const old = zones[index].name ?? '';
    if (!this.opts.overlay.isHidden(zones[index])) {
      this.opts.overlay.setHidden(old, true);
      this.opts.overlay.setHidden(name, false);
    }
    zones[index].name = name;
    this.save(zones);
  }

  /** Hide or show a zone in the 3D view. Its faces can't be dragged while it is hidden. */
  public setZoneHidden(index: number, hidden: boolean) {
    const zone = this.opts.overlay.zones()[index];
    if (!zone || this.drag) return;
    this.setHover(null);
    this.opts.overlay.setHidden(zone.name ?? '', hidden);
    this.opts.onZonesChange?.(this.opts.overlay.zones());
  }

  public isZoneHidden(index: number): boolean {
    const zone = this.opts.overlay.zones()[index];
    return !!zone && this.opts.overlay.isHidden(zone);
  }

  /** Highlight the top of a zone, as when it is hovered in a list. null to clear. */
  public pointOut(index: number | null) {
    if (this.drag || this.hover) return;
    const zone = index === null ? null : this.opts.overlay.zones()[index];
    if (zone && !this.opts.overlay.isHidden(zone)) this.showHighlight(zone, { kind: 'top' }, false);
    else this.clearHighlight();
  }

  /** Draw a new zone list at once and send it to the robot. */
  private save(zones: nf.common.IZone[]) {
    if (this.drag) return;
    // the robot answers with the zones it saved, so anything already on its way is stale
    this.pending = null;
    this.setZones(zones);
    this.opts.onCommit(zones.map(cloneZone));
  }

  private castRay(e: PointerEvent) {
    const rect = this.opts.dom.getBoundingClientRect();
    const ndc = new THREE.Vector2(
      ((e.clientX - rect.left) / rect.width) * 2 - 1,
      -((e.clientY - rect.top) / rect.height) * 2 + 1,
    );
    this.raycaster.setFromCamera(ndc, this.opts.camera);
  }

  private onMove(e: PointerEvent) {
    if (!this.active) return;
    this.castRay(e);
    if (this.drag) {
      this.updateDrag(e);
      return;
    }
    const hit = this.raycaster.intersectObjects(this.opts.overlay.pickables(), false)[0];
    if (!hit) {
      this.setHover(null);
      return;
    }
    const zoneIndex = hit.object.userData.zoneIndex as number;
    const zone = this.opts.overlay.zones()[zoneIndex];
    const picked = zone ? faceAt(zone, hit) : null;
    this.setHover(picked ? { zoneIndex, ...picked, point: hit.point.clone() } : null);
  }

  private onDown(e: PointerEvent) {
    if (!this.active || !this.hover || e.button !== 0) return;
    e.stopImmediatePropagation();
    e.preventDefault();
    this.opts.controls.enabled = false;
    this.opts.dom.setPointerCapture(e.pointerId);
    this.castRay(e);
    const zone = this.opts.overlay.zones()[this.hover.zoneIndex];
    this.drag = {
      ...this.hover,
      original: cloneZone(zone),
      pointerId: e.pointerId,
      startT: axisParam(this.hover.point, this.hover.axis, this.raycaster.ray),
      startY: e.clientY,
      latest: null,
    };
    this.opts.dom.style.cursor = 'grabbing';
    this.showHighlight(zone, this.hover.face, true);
  }

  private updateDrag(e: PointerEvent) {
    const drag = this.drag!;
    let t: number;
    const along = drag.startT === null ? null : axisParam(drag.point, drag.axis, this.raycaster.ray);
    if (drag.startT !== null && along !== null) {
      t = along - drag.startT;
    } else {
      const distance = this.opts.camera.position.distanceTo(drag.point);
      t = (drag.startY - e.clientY) * SCREEN_DRAG_SCALE * distance;
    }
    const edited = applyDrag(drag.original, drag.face, t);
    if (!edited) return; // keep the last shape that was valid
    drag.latest = edited;
    const zones = this.opts.overlay.zones().slice();
    zones[drag.zoneIndex] = edited;
    this.opts.overlay.setZones(zones);
    this.showHighlight(edited, drag.face, true);
  }

  private onUp(e: PointerEvent) {
    const drag = this.drag;
    if (!drag || e.pointerId !== drag.pointerId) return;
    this.endDrag();
    const changed = drag.latest !== null
      && JSON.stringify(drag.latest) !== JSON.stringify(drag.original);
    if (changed) {
      // the robot answers with the zones it saved, so anything that came in mid-drag is stale
      this.pending = null;
      this.opts.onCommit(this.opts.overlay.zones().map(cloneZone));
    }
    this.applyPending();
    this.setHover(this.hover);
  }

  private cancelDrag() {
    const drag = this.drag;
    if (!drag) return;
    this.endDrag();
    const zones = this.opts.overlay.zones().slice();
    zones[drag.zoneIndex] = drag.original;
    this.opts.overlay.setZones(zones);
    this.applyPending();
    this.setHover(null);
  }

  private endDrag() {
    const drag = this.drag!;
    this.drag = null;
    this.opts.controls.enabled = true;
    if (this.opts.dom.hasPointerCapture(drag.pointerId)) {
      this.opts.dom.releasePointerCapture(drag.pointerId);
    }
  }

  private applyPending() {
    if (this.pending) {
      this.opts.overlay.setZones(this.pending);
      this.opts.onZonesChange?.(this.pending);
      this.pending = null;
    }
  }

  private setHover(hover: Hover | null) {
    this.hover = hover;
    const zone = hover ? this.opts.overlay.zones()[hover.zoneIndex] : null;
    if (hover && zone) {
      this.showHighlight(zone, hover.face, false);
      this.opts.dom.style.cursor = 'grab';
    } else {
      this.hover = null;
      this.clearHighlight();
      this.opts.dom.style.cursor = '';
    }
  }

  private showHighlight(zone: nf.common.IZone, face: Face, dragging: boolean) {
    const key = `${JSON.stringify(zone)}|${JSON.stringify(face)}|${dragging}`;
    if (key === this.highlightKey) return;
    this.clearHighlight();
    const geometry = faceGeometry(zone, face);
    if (!geometry) return;
    this.highlight = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({
      color: zoneColor(zone), transparent: true, opacity: dragging ? DRAG_OPACITY : HOVER_OPACITY,
      depthWrite: false, side: THREE.DoubleSide,
    }));
    this.highlight.renderOrder = 1;
    this.opts.scene.add(this.highlight);
    this.highlightKey = key;
  }

  private clearHighlight() {
    if (!this.highlight) return;
    this.opts.scene.remove(this.highlight);
    this.highlight.geometry.dispose();
    (this.highlight.material as THREE.Material).dispose();
    this.highlight = null;
    this.highlightKey = '';
  }
}

// --- geometry, in room coordinates (x, y horizontal, z up) unless it says otherwise ---

function round(v: number): number {
  return Math.round(v * 1000) / 1000;
}

function cloneZone(zone: nf.common.IZone): nf.common.IZone {
  return {
    name: zone.name ?? '',
    kind: zone.kind ?? nf.common.ZoneKind.ZONEKIND_KEEP_OUT,
    polygon: (zone.polygon ?? []).map((p) => ({ x: p.x ?? 0, y: p.y ?? 0 })),
    circle: zone.circle
      ? { center: { x: zone.circle.center?.x ?? 0, y: zone.circle.center?.y ?? 0 }, radius: zone.circle.radius ?? 0 }
      : null,
    zMin: zone.zMin ?? null,
    zMax: zone.zMax ?? null,
  };
}

function newZone(kind: nf.common.ZoneKind, shape: ZoneShape, x: number, y: number,
  existing: nf.common.IZone[]): nf.common.IZone {
  const keepIn = kind === nf.common.ZoneKind.ZONEKIND_KEEP_IN;
  const half = (keepIn ? NEW_KEEP_IN_SIZE_M : NEW_KEEP_OUT_SIZE_M) / 2;
  x = round(x);
  y = round(y);
  const names = new Set(existing.map((z) => z.name));
  const base = keepIn ? 'keep in' : 'keep out';
  let n = 1;
  while (names.has(`${base} ${n}`)) n++;
  return {
    name: `${base} ${n}`,
    kind,
    polygon: shape === 'box'
      ? [{ x: x - half, y: y - half }, { x: x + half, y: y - half }, { x: x + half, y: y + half }, { x: x - half, y: y + half }]
        .map((p) => ({ x: round(p.x), y: round(p.y) }))
      : [],
    circle: shape === 'circle' ? { center: { x, y }, radius: half } : null,
    // the span checked against a keep in zone is taller than most heights it could be given
    zMin: keepIn ? null : FLOOR_ALIGNED_Z,
    zMax: keepIn ? null : NEW_KEEP_OUT_SIZE_M,
  };
}

function isCircle(zone: nf.common.IZone): boolean {
  return !(zone.polygon && zone.polygon.length >= 3) && !!zone.circle;
}

function polygonPoints(zone: nf.common.IZone): V2[] {
  return (zone.polygon ?? []).map((p) => ({ x: p.x ?? 0, y: p.y ?? 0 }));
}

function signedArea(pts: V2[]): number {
  let a = 0;
  for (let i = 0; i < pts.length; i++) {
    const p = pts[i], q = pts[(i + 1) % pts.length];
    a += p.x * q.y - q.x * p.y;
  }
  return a / 2;
}

/** Outward unit normal of edge i, from point i to the next, whichever way the polygon winds. */
function edgeNormal(pts: V2[], i: number): V2 {
  const p = pts[i], q = pts[(i + 1) % pts.length];
  const dx = q.x - p.x, dy = q.y - p.y;
  const len = Math.hypot(dx, dy) || 1;
  const s = signedArea(pts) >= 0 ? 1 : -1;
  return { x: (s * dy) / len, y: (-s * dx) / len };
}

function segmentDistance(p: V2, a: V2, b: V2): number {
  const dx = b.x - a.x, dy = b.y - a.y;
  const len2 = dx * dx + dy * dy;
  const u = len2 > 0 ? Math.max(0, Math.min(1, ((p.x - a.x) * dx + (p.y - a.y) * dy) / len2)) : 0;
  return Math.hypot(p.x - (a.x + u * dx), p.y - (a.y + u * dy));
}

function cross(a: V2, b: V2): number {
  return a.x * b.y - a.y * b.x;
}

/** Where the line through p along r meets the line through q along s, or null if parallel. */
function intersectLines(p: V2, r: V2, q: V2, s: V2): V2 | null {
  const d = cross(r, s);
  if (Math.abs(d) < 1e-9) return null;
  const u = cross({ x: q.x - p.x, y: q.y - p.y }, s) / d;
  return { x: p.x + u * r.x, y: p.y + u * r.y };
}

function segmentsCross(a: V2, b: V2, c: V2, d: V2): boolean {
  const o = (p: V2, q: V2, r: V2) => Math.sign(cross({ x: q.x - p.x, y: q.y - p.y }, { x: r.x - p.x, y: r.y - p.y }));
  return o(a, b, c) * o(a, b, d) < 0 && o(c, d, a) * o(c, d, b) < 0;
}

function isSimple(pts: V2[]): boolean {
  const n = pts.length;
  for (let i = 0; i < n; i++) {
    for (let j = i + 2; j < n; j++) {
      if (i === 0 && j === n - 1) continue; // these two share point 0
      if (segmentsCross(pts[i], pts[(i + 1) % n], pts[j], pts[(j + 1) % n])) return false;
    }
  }
  return true;
}

/**
 * Edge i pushed t meters along its outward normal. Its neighbors keep their directions and
 * stretch or shrink to meet it, so a rectangle stays a rectangle.
 */
function pushEdge(pts: V2[], i: number, t: number): V2[] {
  const n = pts.length;
  const j = (i + 1) % n, h = (i - 1 + n) % n, k = (j + 1) % n;
  const nrm = edgeNormal(pts, i);
  const a = { x: pts[i].x + nrm.x * t, y: pts[i].y + nrm.y * t };
  const b = { x: pts[j].x + nrm.x * t, y: pts[j].y + nrm.y * t };
  const along = { x: pts[j].x - pts[i].x, y: pts[j].y - pts[i].y };
  const before = { x: pts[i].x - pts[h].x, y: pts[i].y - pts[h].y };
  const after = { x: pts[k].x - pts[j].x, y: pts[k].y - pts[j].y };
  const out = pts.map((p) => ({ ...p }));
  out[i] = intersectLines(a, along, pts[h], before) ?? a;
  out[j] = intersectLines(b, along, pts[j], after) ?? b;
  return out;
}

/** The zone with the given face moved t meters along its outward normal, or null if that
 * leaves it invalid. */
export function applyDrag(original: nf.common.IZone, face: Face, t: number): nf.common.IZone | null {
  const zone = cloneZone(original);
  const bottom = zoneBottom(original), top = zoneTop(original);
  switch (face.kind) {
    case 'top':
      zone.zMax = round(Math.max(top + t, bottom + MIN_SIZE_M));
      break;
    case 'bottom': {
      const z = Math.min(bottom - t, top - MIN_SIZE_M);
      zone.zMin = z < FLOOR_SNAP_M ? FLOOR_ALIGNED_Z : round(z);
      break;
    }
    case 'radius':
      zone.circle!.radius = round(Math.max(MIN_SIZE_M, (original.circle?.radius ?? 0) + t));
      break;
    case 'edge': {
      const before = polygonPoints(original);
      const pts = pushEdge(before, face.edge, t).map((p) => ({ x: round(p.x), y: round(p.y) }));
      const area = signedArea(pts);
      if (Math.sign(area) !== Math.sign(signedArea(before)) || Math.abs(area) < MIN_SIZE_M * MIN_SIZE_M) return null;
      if (!isSimple(pts)) return null;
      // neighbors that met in a point leave an edge with no length
      if (pts.some((p, i) => {
        const q = pts[(i + 1) % pts.length];
        return Math.hypot(q.x - p.x, q.y - p.y) < MIN_EDGE_M;
      })) return null;
      zone.polygon = pts;
      break;
    }
  }
  return zone;
}

/** Which face of a zone a ray hit, and that face's outward normal in scene coordinates. */
function faceAt(zone: nf.common.IZone, hit: THREE.Intersection): { face: Face; axis: THREE.Vector3 } | null {
  const n = hit.face?.normal;
  if (!n) return null;
  if (n.y > 0.9) return { face: { kind: 'top' }, axis: new THREE.Vector3(0, 1, 0) };
  if (n.y < -0.9) return { face: { kind: 'bottom' }, axis: new THREE.Vector3(0, -1, 0) };
  const p = { x: hit.point.x, y: -hit.point.z };
  if (isCircle(zone)) {
    const c = zone.circle!.center;
    const dx = p.x - (c?.x ?? 0), dy = p.y - (c?.y ?? 0);
    const len = Math.hypot(dx, dy);
    if (len < 1e-6) return null;
    return { face: { kind: 'radius' }, axis: roomToThree(dx / len, dy / len, 0) };
  }
  const pts = polygonPoints(zone);
  let best = -1, bestDistance = Infinity;
  for (let i = 0; i < pts.length; i++) {
    const d = segmentDistance(p, pts[i], pts[(i + 1) % pts.length]);
    if (d < bestDistance) {
      bestDistance = d;
      best = i;
    }
  }
  if (best < 0) return null;
  const nrm = edgeNormal(pts, best);
  return { face: { kind: 'edge', edge: best }, axis: roomToThree(nrm.x, nrm.y, 0) };
}

/** Parameter along the line origin + t * axis of its closest point to the ray, or null when
 * the two are too near parallel for that to be steady. Scene coordinates. */
function axisParam(origin: THREE.Vector3, axis: THREE.Vector3, ray: THREE.Ray): number | null {
  const w0 = origin.clone().sub(ray.origin);
  const b = axis.dot(ray.direction);
  const denom = 1 - b * b;
  if (denom < 1e-3) return null;
  return (b * ray.direction.dot(w0) - axis.dot(w0)) / denom;
}

/** A face of a zone as its own geometry, standing just proud of it, in scene coordinates. */
function faceGeometry(zone: nf.common.IZone, face: Face): THREE.BufferGeometry | null {
  const bottom = zoneBottom(zone), top = zoneTop(zone);
  const o = HIGHLIGHT_OFFSET_M;
  switch (face.kind) {
    case 'top':
    case 'bottom': {
      const shape = outline(zone);
      if (!shape) return null;
      const g = new THREE.ShapeGeometry(shape, 32);
      g.rotateX(-Math.PI / 2);
      g.translate(0, face.kind === 'top' ? top + o : bottom - o, 0);
      return g;
    }
    case 'radius': {
      const c = zone.circle?.center;
      const r = (zone.circle?.radius ?? 0) + o;
      const g = new THREE.CylinderGeometry(r, r, top - bottom, 48, 1, true);
      g.translate(c?.x ?? 0, (top + bottom) / 2, -(c?.y ?? 0));
      return g;
    }
    case 'edge': {
      const pts = polygonPoints(zone);
      if (face.edge >= pts.length) return null;
      const a = pts[face.edge], b = pts[(face.edge + 1) % pts.length];
      const nrm = edgeNormal(pts, face.edge);
      const corners = [
        roomToThree(a.x + nrm.x * o, a.y + nrm.y * o, bottom),
        roomToThree(b.x + nrm.x * o, b.y + nrm.y * o, bottom),
        roomToThree(b.x + nrm.x * o, b.y + nrm.y * o, top),
        roomToThree(a.x + nrm.x * o, a.y + nrm.y * o, top),
      ];
      const g = new THREE.BufferGeometry().setFromPoints(corners);
      g.setIndex([0, 1, 2, 0, 2, 3]);
      return g;
    }
  }
}
