import { nf } from '../generated/proto_bundle.js';
import type { ZoneEditor, ZoneShape } from '../objects/zone_editor';
import { zoneBottom, zoneTop } from '../objects/zones';

const EYE_OPEN = '<svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M1 8s2.5-5 7-5 7 5 7 5-2.5 5-7 5-7-5-7-5z"/><circle cx="8" cy="8" r="2"/></svg>';
const EYE_CLOSED = '<svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M1 8s2.5-5 7-5 7 5 7 5-2.5 5-7 5-7-5-7-5z"/><path d="M2 14L14 2"/></svg>';

/**
 * The left panel's zone list, shown in place of the targets while zones are being edited.
 * Adds, deletes and renames zones through the ZoneEditor, which saves them to the robot.
 */
export class ZoneList {
  private list: HTMLElement;
  private editor: ZoneEditor;
  // the row whose name is being typed, so a list update doesn't throw the edit away
  private renaming: number | null = null;
  private zones: nf.common.IZone[] = [];

  constructor(editor: ZoneEditor) {
    this.editor = editor;
    this.list = document.getElementById('zone-list')!;
    this.list.addEventListener('mouseleave', () => this.editor.pointOut(null));
    document.querySelectorAll<HTMLElement>('[data-add-zone]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const [kind, shape] = btn.dataset.addZone!.split(' ');
        this.editor.addZone(
          kind === 'in' ? nf.common.ZoneKind.ZONEKIND_KEEP_IN : nf.common.ZoneKind.ZONEKIND_KEEP_OUT,
          shape as ZoneShape,
        );
      });
    });
  }

  /** Show or hide the zone list in place of the targets. */
  public setVisible(visible: boolean) {
    document.getElementById('panel-left')?.classList.toggle('zone-editing', visible);
    if (!visible) this.renaming = null;
  }

  public update(zones: nf.common.IZone[]) {
    this.zones = zones;
    if (this.renaming === null) this.render();
  }

  private render() {
    this.list.innerHTML = '';
    if (this.zones.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'zone-list-empty';
      empty.textContent = 'No zones. New ones are placed under the center of the 3D view.';
      this.list.appendChild(empty);
      return;
    }
    this.zones.forEach((zone, index) => {
      const keepIn = zone.kind === nf.common.ZoneKind.ZONEKIND_KEEP_IN;
      const hidden = this.editor.isZoneHidden(index);
      const row = document.createElement('div');
      row.className = `task-item zone-item ${keepIn ? 'zone-keep-in' : 'zone-keep-out'}`;
      row.classList.toggle('zone-hidden', hidden);
      row.title = 'Double click the name to rename it.';

      const text = document.createElement('span');
      text.className = 'task-text-span';
      const name = document.createElement('span');
      name.className = 'zone-name';
      name.textContent = zone.name || '(unnamed)';
      const detail = document.createElement('span');
      detail.className = 'zone-detail';
      detail.textContent = `${keepIn ? 'keep in' : 'keep out'} ${describe(zone)}`;
      text.append(name, detail);
      row.appendChild(text);

      const eye = document.createElement('button');
      eye.className = 'task-delete zone-visibility';
      eye.innerHTML = hidden ? EYE_CLOSED : EYE_OPEN;
      eye.title = hidden ? 'Show this zone' : 'Hide this zone';
      eye.addEventListener('click', (e) => {
        e.stopPropagation();
        this.editor.setZoneHidden(index, !hidden);
        if (hidden) this.editor.pointOut(index);
      });
      row.appendChild(eye);

      const del = document.createElement('button');
      del.className = 'task-delete zone-delete';
      del.textContent = '✗';
      del.title = 'Delete this zone';
      del.addEventListener('click', (e) => {
        e.stopPropagation();
        this.editor.pointOut(null);
        this.editor.deleteZone(index);
      });
      row.appendChild(del);

      row.addEventListener('mouseenter', () => this.editor.pointOut(index));
      name.addEventListener('dblclick', () => this.startRename(index, name));
      this.list.appendChild(row);
    });
  }

  private startRename(index: number, name: HTMLElement) {
    this.renaming = index;
    const input = document.createElement('input');
    input.className = 'zone-name-input';
    input.value = this.zones[index]?.name ?? '';
    let done = false;
    const finish = (save: boolean) => {
      if (done) return;
      done = true;
      this.renaming = null;
      const value = input.value.trim();
      if (save && value) this.editor.renameZone(index, value);
      this.render();
    };
    input.addEventListener('keydown', (e) => {
      // the zone editor turns editing off on Escape, which here should only cancel the rename
      e.stopPropagation();
      if (e.key === 'Enter') finish(true);
      else if (e.key === 'Escape') finish(false);
    });
    input.addEventListener('blur', () => finish(true));
    name.replaceWith(input);
    input.focus();
    input.select();
  }
}

function describe(zone: nf.common.IZone): string {
  let size: string;
  if (zone.polygon && zone.polygon.length >= 3) {
    const xs = zone.polygon.map((p) => p.x ?? 0), ys = zone.polygon.map((p) => p.y ?? 0);
    const w = Math.max(...xs) - Math.min(...xs), d = Math.max(...ys) - Math.min(...ys);
    size = `${w.toFixed(2)}×${d.toFixed(2)}`;
  } else {
    size = `r ${(zone.circle?.radius ?? 0).toFixed(2)}`;
  }
  const z = zone.zMin == null && zone.zMax == null
    ? ''
    : ` z ${zoneBottom(zone).toFixed(2)}–${zone.zMax == null ? '∞' : zoneTop(zone).toFixed(2)}`;
  return size + z;
}
