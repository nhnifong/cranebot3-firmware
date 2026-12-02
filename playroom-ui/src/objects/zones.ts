import * as THREE from 'three';
import { nf } from '../generated/proto_bundle.js';

// Heights drawn for a zone with no z limit. Below the floor and above the ceiling mean
// nothing to the robot, so the drawing stops there.
export const FLOOR_Z = 0;
export const UNBOUNDED_TOP_Z = 2.4;

const KEEP_OUT_COLOR = 0xe5484d;
const KEEP_IN_COLOR = 0x30a46c;
const FILL_OPACITY = 0.06;
const EDGE_OPACITY = 0.4;

/** Room (x, y, z), z up, as a three.js point: the scene's y is up and its z is room -y. */
export function roomToThree(x: number, y: number, z: number): THREE.Vector3 {
  return new THREE.Vector3(x, z, -y);
}

/** The height a zone is drawn down to. */
export function zoneBottom(zone: nf.common.IZone): number {
  return zone.zMin ?? FLOOR_Z;
}

/** The height a zone is drawn up to. */
export function zoneTop(zone: nf.common.IZone): number {
  return zone.zMax ?? UNBOUNDED_TOP_Z;
}

export function zoneColor(zone: nf.common.IZone): number {
  return zone.kind === nf.common.ZoneKind.ZONEKIND_KEEP_IN ? KEEP_IN_COLOR : KEEP_OUT_COLOR;
}

/**
 * Keep out and keep in zones from the robot's config, drawn as translucent extrusions.
 * They are edited through ZoneEditor, which sends the robot the whole list.
 */
export class ZoneOverlay {
  private root = new THREE.Group();
  private labelPoints: [string, THREE.Vector3][] = [];
  private zoneList: nf.common.IZone[] = [];
  private fillMeshes: THREE.Mesh[] = [];
  // names of zones drawn. Every zone starts hidden each time the page opens.
  private shownNames = new Set<string>();

  constructor(scene: THREE.Scene) {
    this.root.name = 'zones';
    scene.add(this.root);
  }

  /** Replace every drawn zone with the given list. */
  public setZones(zones: nf.common.IZone[]) {
    for (const child of [...this.root.children]) {
      this.root.remove(child);
      child.traverse((o) => {
        const m = o as THREE.Mesh;
        m.geometry?.dispose();
        (m.material as THREE.Material | undefined)?.dispose?.();
      });
    }
    this.labelPoints = [];
    this.zoneList = zones;
    this.fillMeshes = [];

    zones.forEach((zone, index) => {
      if (this.isHidden(zone)) return;
      const shape = outline(zone);
      if (!shape) return;
      const zMin = zoneBottom(zone);
      const zMax = zoneTop(zone);
      const height = zMax - zMin;
      if (!(height > 0)) return;

      const geometry = new THREE.ExtrudeGeometry(shape, { depth: height, bevelEnabled: false, curveSegments: 32 });
      // the shape is drawn in room x,y and extruded along +z. Rotating -90 degrees about x
      // sends room (x, y, z) to three (x, z, -y), which is how the rest of the scene maps them.
      geometry.rotateX(-Math.PI / 2);
      geometry.translate(0, zMin, 0);

      const color = zoneColor(zone);
      const group = new THREE.Group();
      group.name = zone.name ?? '';
      const fill = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({
        color, transparent: true, opacity: FILL_OPACITY, depthWrite: false, side: THREE.DoubleSide,
      }));
      fill.userData.zoneIndex = index;
      this.fillMeshes.push(fill);
      group.add(fill);
      group.add(new THREE.LineSegments(
        new THREE.EdgesGeometry(geometry, 30),
        new THREE.LineBasicMaterial({ color, transparent: true, opacity: EDGE_OPACITY }),
      ));
      this.root.add(group);

      if (zone.name) {
        geometry.computeBoundingBox();
        const box = geometry.boundingBox!;
        this.labelPoints.push([zone.name, new THREE.Vector3(
          (box.min.x + box.max.x) / 2, box.max.y, (box.min.z + box.max.z) / 2)]);
      }
    });
  }

  public isHidden(zone: nf.common.IZone): boolean {
    return !this.shownNames.has(zone.name ?? '');
  }

  /** Hide or show every zone with this name, now and in later zone lists. */
  public setHidden(name: string, hidden: boolean) {
    if (hidden !== this.shownNames.has(name)) return;
    if (hidden) this.shownNames.delete(name);
    else this.shownNames.add(name);
    this.setZones(this.zoneList);
  }

  /** The zones as last drawn, in order, hidden ones included. */
  public zones(): nf.common.IZone[] {
    return this.zoneList;
  }

  /** The filled solid of each drawn zone, tagged with userData.zoneIndex, for picking. */
  public pickables(): THREE.Mesh[] {
    return this.fillMeshes;
  }

  /** Name and world position of the top center of every named zone, for floating labels. */
  public labels(): Iterable<[string, THREE.Vector3]> {
    return this.labelPoints;
  }
}

export function outline(zone: nf.common.IZone): THREE.Shape | null {
  if (zone.polygon && zone.polygon.length >= 3) {
    return new THREE.Shape(zone.polygon.map((p) => new THREE.Vector2(p.x ?? 0, p.y ?? 0)));
  }
  if (zone.circle && zone.circle.radius && zone.circle.radius > 0) {
    const shape = new THREE.Shape();
    shape.absarc(zone.circle.center?.x ?? 0, zone.circle.center?.y ?? 0, zone.circle.radius, 0, Math.PI * 2, false);
    return shape;
  }
  return null;
}
