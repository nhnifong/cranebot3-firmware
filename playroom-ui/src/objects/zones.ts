import * as THREE from 'three';
import { nf } from '../generated/proto_bundle.js';

// Heights drawn for a zone with no z limit. Below the floor and above the ceiling mean
// nothing to the robot, so the drawing stops there.
const FLOOR_Z = 0;
const UNBOUNDED_TOP_Z = 2.4;

const KEEP_OUT_COLOR = 0xe5484d;
const KEEP_IN_COLOR = 0x30a46c;

/**
 * Keep out and keep in zones from the robot's config, drawn as translucent extrusions.
 * Read only: zones are written into the config file, never from the UI.
 */
export class ZoneOverlay {
  private root = new THREE.Group();
  private labelPoints: [string, THREE.Vector3][] = [];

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

    for (const zone of zones) {
      const shape = outline(zone);
      if (!shape) continue;
      const zMin = zone.zMin ?? FLOOR_Z;
      const zMax = zone.zMax ?? UNBOUNDED_TOP_Z;
      const height = zMax - zMin;
      if (!(height > 0)) continue;

      const geometry = new THREE.ExtrudeGeometry(shape, { depth: height, bevelEnabled: false, curveSegments: 32 });
      // the shape is drawn in room x,y and extruded along +z. Rotating -90 degrees about x
      // sends room (x, y, z) to three (x, z, -y), which is how the rest of the scene maps them.
      geometry.rotateX(-Math.PI / 2);
      geometry.translate(0, zMin, 0);

      const color = zone.kind === nf.common.ZoneKind.ZONEKIND_KEEP_IN ? KEEP_IN_COLOR : KEEP_OUT_COLOR;
      const group = new THREE.Group();
      group.name = zone.name ?? '';
      group.add(new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({
        color, transparent: true, opacity: 0.12, depthWrite: false, side: THREE.DoubleSide,
      })));
      group.add(new THREE.LineSegments(
        new THREE.EdgesGeometry(geometry, 30),
        new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.7 }),
      ));
      this.root.add(group);

      if (zone.name) {
        geometry.computeBoundingBox();
        const box = geometry.boundingBox!;
        this.labelPoints.push([zone.name, new THREE.Vector3(
          (box.min.x + box.max.x) / 2, box.max.y, (box.min.z + box.max.z) / 2)]);
      }
    }
  }

  /** Name and world position of the top center of every named zone, for floating labels. */
  public labels(): Iterable<[string, THREE.Vector3]> {
    return this.labelPoints;
  }
}

function outline(zone: nf.common.IZone): THREE.Shape | null {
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
