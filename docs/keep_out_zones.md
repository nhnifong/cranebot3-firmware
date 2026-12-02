# Writing keep out and keep in zones

This is for agents (and people) adding zones to a Stringman robot's config. Zones can be
written into the config JSON by hand or made in the UI, which draws any that are present
(keep out in red, keep in in green, each labeled with its name).

Turn on **Edit zones** in the menu and the left panel lists the zones in place of the
targets. Its buttons add a keep out or keep in box or circle under the point the 3D view
orbits (keep out: 0.5 m wide and tall, standing on the floor; keep in: 1 m wide, no height
limits). Each row's ✗ deletes that zone, and double clicking a name renames it. Its eye
shows or hides the zone in the 3D view, also outside zone editing. Every zone starts
hidden each time the page opens, apart from new ones, which start shown. The robot
enforces zones whether they are shown or not. Hover a face
of a zone to highlight it, and drag it along its normal: the top and bottom change `zMax`
and `zMin`, a side of a polygon moves that edge (its neighbors keep their directions),
and the side of a circle changes its radius. A bottom dragged within 2 cm of the floor
lands at `zMin: 0.0001`. Each finished drag sends the whole zone list to the robot, which
saves it to the config and applies it at once. If any zone is invalid the robot keeps
what it had and the drawing snaps back. Escape cancels a drag, or turns editing off.

## What a zone is

A zone is a vertical extrusion: a horizontal outline, either a polygon or a circle, that
extends between two heights.

- **Keep out** (`ZONEKIND_KEEP_OUT`, the default): the robot may not enter it.
- **Keep in** (`ZONEKIND_KEEP_IN`): the robot may not leave it. If there are several keep
  in zones, the robot only has to be inside one of them at a time. Their union is the
  allowed region, so overlap them where the robot should be able to pass from one to
  the next.

### What is checked against the zone

A zone constrains the whole vertical span the robot occupies, not a single point. That
span runs from the gantry (where the four lines meet) straight down to the gripper's
fingertips, roughly 0.6 to 0.75 m depending on the pole (`Zones.gantry_drop()` in
`src/nf_robot/host/zones.py`).

- A keep out zone is broken if **any** part of that span is inside it. So a keep out zone
  over a bed with `zMax: 0.6` stops the gripper from dipping below 0.6 m over the bed, but
  lets it fly over above that.
- A keep in zone is broken if **any** part of that span is outside it. A keep in zone
  shorter than the span (about 0.75 m) can never be satisfied, so the robot could only
  move to get closer to satisfying it. Leave `zMin` and `zMax` unset on a keep in zone
  unless you really mean to limit height.

The fingertip length is an estimate. Leave 5 to 10 cm of margin around real obstacles.

## Coordinates

Room coordinates in meters, the same frame as everything else in the config
(`lastGantryPos`, `namedPositions`, anchor poses):

- origin is the calibration origin card on the floor,
- `x` and `y` are horizontal,
- `z` is up, with the floor at `z = 0`.

To find coordinates for real objects, use positions the robot already knows: the
`namedPositions` entries in the config (apriltagged things like the hamper), the
`lastGantryPos`, or ask the operator to drive the gripper over a corner of the object and
read the gantry position from the robot. Remember the gantry position is the top of the
span; the fingertips are below it.

## JSON format

Zones go in the top level `zones` list of the robot's config file (the file given to
`stringman-headless --config`, `configuration.json` by default). Field names are camelCase
as written below. Enum values are written out in full.

```json
"zones": [
  {
    "name": "bed",
    "kind": "ZONEKIND_KEEP_OUT",
    "polygon": [
      {"x": -1.2, "y": 0.8},
      {"x": 0.2,  "y": 0.8},
      {"x": 0.2,  "y": 2.0},
      {"x": -1.2, "y": 2.0}
    ],
    "zMax": 0.65
  },
  {
    "name": "floor lamp",
    "kind": "ZONEKIND_KEEP_OUT",
    "circle": {"center": {"x": 1.4, "y": -0.6}, "radius": 0.35}
  },
  {
    "name": "play area",
    "kind": "ZONEKIND_KEEP_IN",
    "polygon": [
      {"x": -1.5, "y": -1.5},
      {"x": 1.5,  "y": -1.5},
      {"x": 1.5,  "y": 1.5},
      {"x": -1.5, "y": 1.5}
    ]
  }
]
```

| field | meaning |
|---|---|
| `name` | Shown in the UI and in log messages. Give every zone one. |
| `kind` | `ZONEKIND_KEEP_OUT` or `ZONEKIND_KEEP_IN`. Omitted means keep out. |
| `polygon` | Corners of the outline, in order around it, either direction. At least 3. Must not cross itself. Concave is fine. |
| `circle` | `center` (`x`, `y`) and `radius`. |
| `zMin`, `zMax` | Height limits in meters. Omitted means unbounded below or above. `zMin` must be less than `zMax`. |

Each zone has exactly one of `polygon` or `circle`. For a box, use a four-corner polygon.

For a zone meant to sit on the floor, set `zMin` to `0.0001` rather than `0`. A bottom face
exactly at the floor z-fights with the floor in the UI. On a keep in zone, any `zMin` is a
real limit: with enforcement on, the robot stops when the fingertips would reach that
height, which blocks grasps on the floor.

## Rules for editing the file

1. **Stop the host first.** `stringman-headless` writes its config back out (for example
   the last gantry position on shutdown), which overwrites edits made while it runs.
   Zones are read once at startup. Edits made in the UI don't have this problem: the
   host makes them itself.
2. **Field names must be exact.** A misspelled field inside a zone (for example `radius`
   at the zone level instead of inside `circle`) makes the whole config fail to load and
   the host will not start. Unknown fields are only tolerated at the top level.
3. **Check your work** before restarting:

   ```
   python -m nf_robot.host.zones path/to/configuration.json
   ```

   It prints each zone as `ok` or `INVALID` with the reason, exits nonzero if any is
   invalid, and warns if the last saved gantry position already breaks a zone. A zone
   that is invalid (wrong number of points, no area, both or neither shape, bad heights)
   is skipped at runtime with an error in the log, and the other zones still apply.
4. **Make sure the parking hook and anything the robot must reach** (hamper, toybox,
   drop positions) are allowed. A target inside a keep out zone is simply unreachable:
   the robot stops at the zone's edge.

## How enforcement behaves

Enforcement starts off each time the host starts. Zones are still loaded and drawn, but
nothing is blocked until the `zones on` debug command turns it on. `zones off` turns it
off again. The setting is not saved.

With enforcement on, zones are enforced in `AsyncObserver.move_direction_speed`, which every
gantry movement goes through (gamepad, AI policies, maneuvers, swing cancellation). Before
each velocity command it looks 0.1 s ahead. If the move would end in a zone violation, that
end point is pulled back onto the zone boundary, and the gantry moves there instead. What
is left of the move is its part along the boundary, so a move pushed into an edge slides
along it, and a move pushed straight at an edge stops at the edge. At a corner it stops
in the corner. If no permitted end point can be found, the gantry is stopped.

If the robot is already in violation, for example a zone was drawn on top of where it
was parked, it is not frozen: any move that reduces the violation is allowed, and a move
that doesn't is turned toward the nearest way out, no faster than it was asked to go.

The work area is handled the same way, as a keep in zone that is always on, even with
`zones off`: the gantry must stay inside the polygon of the four pull points, below the
lowest pull point and above the floor. It is intersected with your zones, so a keep in
zone that reaches past the work area does not let the robot leave it. It follows the
anchor positions as they are recalibrated.

Slides are logged at info and stops as warnings, each naming the zones, at most every 5 s.

Zones do not apply to manual single-line jogs or calibration line moves, which bypass
`move_direction_speed`.
