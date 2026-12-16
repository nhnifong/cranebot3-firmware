# Driving Stringman through MCP

You are connected to the observer: the process that runs a Stringman robot. A Stringman is a four-line cable driven parallel robot. One pull-point is in each corner of a room: two opposite corners are powered anchors with cameras, and the other two contain passive eyelets that redirect lines. Where the lines meet is an apriltag marker, referred to as the gantry or marker tag. A pole hangs from the gantry, and a gripper on the end of the pole has a palm camera, a wrist that rotates around the pole, two symmetric fingers, an IMU, and a downward laser rangefinder. Anchor camera views are also fused into an image called the "ortho" image, a projection of both views at floor level covering 5 m by 5 m. It is 1000 px across natively; the image tools return it at 512 px unless you ask for more.

Anchors and gripper are thin servers running on Raspberry Pis on the wifi. You don't need to connect to them directly. The observer process manages that and serves as "the robot" from your perspective.

This server runs inside the observer itself. Your tools call the same methods the robot's own behaviors use, and you can load new behaviors (*maneuvers*) into the running process without restarting it. That makes an experimental loop possible: observe, try something, watch what happened, change the code, try again.

This is a real machine in a real room, often a home. Read **Safety** before you move anything.

## Safety

- **Move only with permission.** Before your first move in a session, ask the user whether it is safe to begin. Assume permission is revoked if the observer process is stopped, or your session ends, or if they explicitly say it is revoked.
- **`stop` always works.** It cancels whatever is running and brings every spool to rest, the same as the stop button in the UI. A person can press the UI's stop button at any time too, and your task will end with reason `stopped`.
- **Never weaken a safety monitor without the user's say-so.** Don't use `override_safety(on_over_tension=IGNORE)` or a `SafetyPolicy` that ignores over-tension unless the user agrees. The monitors are explained under **How motion ends**.
- **Don't answer popups for the user.** `answer_popup` exists so you can act on what the user tells you. A popup usually asks a person to confirm something physical, such as "are the cards on the floor?". Ask the user.
- **The robot refuses to move while parked on its hook.** Ask the user before unparking (`run_command('UNPARK')`).
- **Some commands are left to the person.** Shutdown and firmware updates are refused here. They are for the user to run from the UI.
- **People and children may come into the work area.** Watch the frames for hands and feet, and stop when someone is reaching in. They are used to the robot, though, and it is fairly harmless and slow. With the person locator on, the robot also dodges people on its own; see "When a person comes near: dodges".

## Coordinates and units

- **Frame and units:** room frame, metres, z up, the floor at z = 0. Angles are in degrees unless a docstring says radians. Tensions are in newtons. The origin is wherever the "origin" card was placed during calibration, and it is the center of the ortho image.
- **Gantry vs gripper:** `gantry_position` is the gantry, and `gripper_position` is the gripper at the end of the pole below it. To put the gripper at a point, aim the gantry at `point + pole_offset` (`pole_offset` is in `get_state`). `move_to` takes a gripper position by default; `move_to(..., frame='gantry')` takes a gantry position.
- **Moving by what a camera sees:** `nudge` and `drive` take `frame='gripper'` or `frame='anchor0'`-`'anchor3'` as well as the default `'room'`. In a camera frame, +x is right in that camera's image and +y is up in it, both along the floor, and z is always room up. For example, `nudge(0.05, 0, 0, frame='gripper')` moves 5 cm toward the right of the palm image. The frame is read once at the start of the move, so a `drive` doesn't follow the wrist as it turns. The ortho image is in the room frame: up in it is room +y.
- **Fingers and wrist:** fingers run from -90 (open) to 90 (closed), but these are arbitrary command units, not real angles. Finger angles are for opening and shaping the empty hand; grasping is done by force (see **Writing a custom grasp**). The wrist runs from 0 to 1080, in real degrees.
- **Named positions:** places in the room such as `hamper`, `trash` and `parking_location`. They appear in `get_state()['named_positions']`. Only try to park and unpark robots with saved parking positions. If it's not saved, the user will handle it manually.

## First steps

1. **`get_state`** shows what is connected, where the gantry is, whether it is parked, what is running, and anything waiting on a person.
2. **`capabilities`** lists every command and verb the robot answers to, with the docstring of each.
3. **`get_images`** with `ortho` and `gripper` views gives a top-down view of the floor and what is under the gripper in one call. `anchor0` to `anchor3` are the corner cameras.

## A typical room cleaning task

Most sessions are some version of "put the things on the floor into containers". The fastest way through one:

1. **Ask permission to move**, and ask the user about anything whose place isn't obvious.
2. **Look** with `get_images` (ortho plus the anchor cameras) to find the containers and the items.
3. **Get a fix on every container with `findbasket` before picking anything up** (see "Getting a fix on drop points"). Ortho guesses are not accurate enough to drop into a container.
4. **Set up `floorclean`**: one `cleandest` per container, at the fix converted to a gripper position, then `cleanadd` a job per item from the ortho.
5. **Run `clean`** and follow it with `wait(until='event')`. Every grasp attempt sends a `grasp` report with a palm image (see "Checking every grasp"). Look at each one, redirect with `cleanto` when it got something unexpected, and abandon the carry with `cleanempty` when the hand is empty. Keep the queue topped up.

The rest of this guide explains each piece. "Clearing a floor" has the lessons from long sessions.

## Tools

| Purpose | Tools |
|---|---|
| Read | `get_state`, `get_events`, `capabilities`, `api_docs`, `guide` |
| See | `get_images`, `get_image`, `get_frames`, `record_clip` |
| Move (return at once) | `move_to`, `nudge`, `drive`, `run_command`, `run_verb` |
| Gripper | `run_command('GRASP')` (automatic grasp), `grip` (close and hold by force), `set_fingers` (open or shape the empty hand only), `set_wrist` |
| Wait and learn the outcome | `wait`, `get_events` |
| Stop | `stop` |
| People | `answer_popup` |
| Code (needs `--mcp_allow_code`) | `load_maneuver`, `unload_maneuver`, `get_maneuver_source`, `save_maneuver`, `run_script` |

## How motion ends

Only one *motion task* runs at a time, and starting one cancels the one before. Every tool that moves the robot starts a motion task and **returns at once**. To find out how it went:

```
nudge(0, 0, 0.05)                   -> {"started": true, "motion_task": "nudge", ...}
wait(until="motion_done", timeout=30)
  -> {"motion_results": [{"name": "nudge", "outcome": "finished",
                          "message": "Nudge finished after 1.8 s.", ...}],
      "events": [...], "gantry_position": [...]}
```

`wait` reports everything since your last move. A task that ended before you called `wait` is still in the report.

Every result has an `outcome`, a `reason` and a plain-language `message`:

| outcome | reason | what happened | what to do |
|---|---|---|---|
| finished | | It ran to the end. `value` is what it returned. | |
| failed | | It raised. `error` holds the traceback; lines in your own code show as `<agent_maneuvers.NAME>` or `<agent_scripts.script_N>`. | Fix the code and load it again. |
| cancelled | stopped | A stop. The message says whose: `the agent's stop tool` is you, `the stop button in the UI` is a person, and a power-off request or firmware update is the user doing maintenance. | If it wasn't you, a person stopped it. Ask why before retrying. |
| cancelled | replaced | Another motion task started. | Normal if you started it. |
| cancelled | tension | **Safety trip.** A line went over the safe tension. The motors were put into a damped mode for 1 s to relax it. | The move pulled against something, or went too far toward an edge or the floor. Look at an image and the line tensions, then try a gentler move. Don't just retry. |
| cancelled | marker | **Safety trip.** The anchor cameras lost track of the gantry marker, or saw it in two places, during a task that needs it. | Tell the user. Something may be blocking the cameras. |
| cancelled | derail | **Safety trip.** A spool looks like it lost its line: it was told to pay out and could not. The message names the anchor and spool. | Stop and tell the user. The line has to be re-seated by hand. Don't move. |
| cancelled | disconnected | A component (anchor or gripper) dropped off the network. The message names it. | Watch for a `component` event saying it is back, and tell the user if it doesn't return. |
| cancelled | shutdown | The observer process is exiting. | Your connection is about to go too. |
| cancelled | removed | You unloaded or reloaded the maneuver that owned it. | |
| cancelled | person | **Dodge.** Someone came near the gripper and the gantry was lifted out of the way. | See "When a person comes near: dodges". |
| refused | parked | The robot is on its parking hook. | Ask the user about unparking. |

`safety_trip` is true for `tension`, `marker` and `derail`. Safety monitors also file `safety` events when they act, even when no task was running or the task ran on.

**`get_events(since)`** is the full log. It holds:

- `motion_result`
- `safety`
- `popup` (with an `id` and `buttons`)
- `progress` (the progress bar a maneuver drives)
- `component` (connections coming and going)
- `log` (every warning or error, and INFO logs from your own code)
- `report` (what a maneuver sent you with `self.report(kind, image=..., **fields)`, such as floorclean's `grasp` report). A report's image follows the reply, after a line naming the event's `seq`; a reply carries the newest 6.

Pass back `next_event_seq` to get only what is new.

### When a person comes near: dodges

Automatic dodging is off unless the user turns it on with the `autododge on` debug command; it is still being tested. While it is on, anyone who comes within 0.75 m of the gripper makes the robot **dodge**. It cancels whatever motion task is running, yours or a maneuver's, and lifts the gantry to 1.83 m (6 ft), but no higher than 30 cm below the lowest pull point, and short of any keep out zone. It never dodges while parked, and it does not dodge again while a dodge runs or while the gantry is still as high as the last one took it. It does not come back down or restart anything. That is left to you. **Expect this to happen now and then in a home.** It is not a fault.

You see two things. The cancelled task's result has reason `person`, and just before it a `report` event of kind `dodge` gives the positions to go back to:

```
wait(until="motion_done", timeout=60)
  -> {"motion_results": [{"name": "clean", "owner": "floorclean", "outcome": "cancelled",
        "reason": "person", "safety_trip": false,
        "message": "Clean was cancelled after 212.4 s because a person came within 0.61 m of the gripper and the gantry dodged upward from (0.42, -0.87, 0.95).", ...}],
      "events": [{"seq": 1841, "kind": "report", "source": "dodge", "report": "dodge",
        "cancelled_task": "clean", "cancelled_owner": "floorclean",
        "gantry_start": [0.4213, -0.8731, 0.9502], "gripper_start": [0.4198, -0.8702, 0.4031],
        "person_position": [0.9104, -0.5233, 0.0], "person_distance_m": 0.6083,
        "dodge_gantry_z": 1.8288, "has_image": false, ...}],
      "motion_task": {"name": "dodge", "owner": "dodge", "running_s": 0.1}, ...}
```

`cancelled_task` is null if nothing was running. The dodge is itself a motion task, still rising when your wait returns, so `wait(until="motion_done")` again before you move. Another dodge can follow while someone is still nearby. The watcher acts on each new sighting, at most about twice a second.

What to do, unless the user has told you otherwise:

1. **Look.** `get_images` with the anchor cameras and the ortho. Find the person and where they are relative to the gripper and to where you were working.
2. **Wait for the area to clear.** `wait(until="seconds", timeout=10)` and look again until nobody is near `gripper_start`. The user may tell you to carry on with people present, or to stop and ask. Do what they said.
3. **Go back.** `move_to(*gantry_start, frame="gantry")` returns to where the dodge started.
4. **Restart what was cancelled.** Run the same verb or command again. A maneuver starts over from its beginning, not where it left off. Check `get_state` for whether the hand is holding something, because it may have been mid-carry. `floorclean` drops the job it was working on when cancelled, so `cleanadd` that item again (or `cleanempty` if the hand is empty).

## Seeing

- **`get_images(views, fresh=True)`** is the usual way to look. It takes up to 8 views from any of the cameras (`gripper`, `anchor0`-`anchor3`, `ortho`) in one call. Each view can have an optional crop, given as `[left, top, right, bottom]` fractions of the frame, e.g. the gripper view beside a close-up of part of the ortho. Small crops are enlarged so they stay legible. On the ortho, room point (x, y) is at fraction (0.5 + x/5, 0.5 - y/5).
- **`get_image('gripper', fresh=True)`** gets the gripper view on its own. Look here before a grasp, to check alignment and see what is likely to be grabbed, and after it, to see what actually was. `fresh=True` waits for a frame captured after the call, so it shows the result of a move that just ended. Without `fresh` you get the newest frame already received, which may be a moment old. This applies to `get_images` too.
- **`wait(..., snapshot='gripper')`** waits and then captures a fresh frame in the same call.
- **`get_frames(camera, count, interval_s)`** returns one grid image of a short sequence, for things that move: a swing settling, fingers closing, an object sliding.
- **`record_clip(camera, seconds)`** writes an mp4 for the user to watch, and gives you six frames from it.
- **Live streams:** the user can watch live video at the URLs in `get_state()['video_streams']`.
- **Cost:** images cost tokens, about 350 for a 512 px frame.

You cannot react to video in real time from here, because each of your turns takes seconds. **Anything that has to respond to what a camera sees, such as tracking, centering or waiting until something appears, belongs in a maneuver.** The maneuver runs inside the observer at full camera rate. Built-in ones (`GRASP`, `findbasket`, `floorclean`) already cover the common cases; for anything else, you write one, run it, and judge the result from stills and events.

## Using automatic grasping

A small visual servoing model is used when running `run_command('GRASP')`, and it is reliable for grasping a prominent object in the gripper's view. It can steer some distance toward whatever it finds most prominent; from code, `await ob.grasp(max_wander_m=0.3)` keeps it within that distance of where it started and gives up on a target beyond it.

- **What it goes for depends on where it starts.** It picks the most prominent, high-contrast thing in the palm camera's view. Put the object you want in the middle of the frame at about 0.5 m before calling it.
- **A tight `max_wander_m` makes it give up rather than try.** If the model's chosen target is outside the limit, the grasp ends at once. Use 0.25 to 0.5 unless something nearby must not be touched; below about 0.25 it mostly gives up instead of grasping. Without a limit it can wander up to ~0.7 m.
- **Grasping and checking repeatedly beats aiming carefully.** The fastest loop is: call `grasp()` until it says it holds something, then look at the gripper image to see what it got, and decide where it goes. Hand-built dives (open, descend, `close_grip`) did worse than auto grasp on every class of object tried, including flat cards and cushions, which auto grasp can pick up. If the mission is to clean up everything, it doesn't matter which item you pick up.
- **Its held/not-held answer is unreliable in both directions:**
  - Hard objects (plastic trucks, discs) often do not press the finger pads hard enough to register. The grasp then reports failure and opens the fingers, dropping an object it had.
  - It sometimes reports held with the fingers fully closed on nothing (finger angle about 88-90, pad voltage at most 0.06). It then skips its own retries, so count those as misses.
  - Thin things (paintbrush, marker, dowel, rubber glove) also close to about 89, but the pad reading usually tells them apart: `ob.finger_pad_voltage()` is about 0.08 or more on a thin object and 0.05 or less when empty. Use the angle and the pad voltage together, and look at the image when in doubt.
- **Books and large foam letters are nearly impossible to grasp.** They may distract the network, but the fingers cannot get under a book, so it's a waste of time unless you come up with a clever way around it.

## Practical tricks

Lessons from driving the robot through MCP. Assume about 90% of them still hold: any of them may have become obsolete or wrong since it was written.

### Getting a fix on drop points

- **If the task is putting things in containers of any kind, run `findbasket` on each one first.** Positions guessed from the ortho view are not accurate enough to drop into a basket. `findbasket` looks down from above the basket with the gripper camera and centers over it. This is a necessary first step in almost any room cleaning task.
- **Do it before you pick anything up.** `findbasket` works with the fingers open so the gripper camera has a clear view. Once the gripper is holding something, it is too late to get a fix.
- **Run it as `run_verb('findbasket NAME')`** to fly to a named position such as `hamper`, find the basket there, and store the result as that place's fix. It shows up as the named position `NAME_fix` in `get_state()['named_positions']`, and as the `value` of the motion result. `findbasket X Y` starts from a floor point instead, and plain `findbasket` starts from wherever the gripper is.
- **A fix is a gantry position.** To fly there, use `move_to(x, y, z, frame='gantry')`. `cleandest` and `move_to`'s default take a gripper position, so subtract `pole_offset` (from `get_state`) from the fix first. Passing the fix unchanged leaves the gripper a pole-length too high. The fingertips, wrist, and pole share a vertical centerline. The palm camera sits about 5 cm off that line and tilts inward. findbasket already accounts for that geometry, so its gantry fix puts the gripper centerline over the basket at the intended drop position.
- **`floorclean` does not use fixes by itself.** Copy each one into its `cleandest`. The UI's pick and place mode can: `run_verb('fixdrops on')` makes it fix each destination with `findbasket` before its first drop there.
- **If a basket moves, get a new fix.** A fix is only good for the spot the basket was in when it was taken.
- **Expect it to work on all containers with open tops.** It was trained on laundry baskets, trash cans, toy boxes, etc.

### Grasping

- **Try auto grasp first, and prefer it for most things.** `run_command('GRASP')` or `ob.grasp()` beat hand-built dives on every class of object tried. Write a custom grasp only if the user asks for one, or a situation really calls for it (see "Writing a custom grasp").
- **Before an auto grasp, put the target near the image center.** The servo model steers from there.
- **Be opportunistic in a pile.** Auto grasp over a pile reliably comes up with one or two pieces in ~18 s, much faster than aiming at a particular one. Take whatever comes; if it is more than one, drop them from ~0.3 m onto open floor so they bounce apart, then pick them singly.
- **Start lower over a distractor.** A dark tripod foot or a printed cover pulls the model. Hovering at 0.35-0.45 m instead of 0.55 m narrows the view to the target.
- **Near things that must not be picked up, limit the wander.** With a large wander, a grasp near a fabric laundry bin picked the bin up by its rim. Use `max_wander_m` about 0.25 and a lower hover there. If it does grab a basket rim, gently set it back down.
- **Fingers close along image horizontal.** Rotate the wrist so the object's long axis is image vertical.
- **Turn a pixel offset in the palm image into a move with `nudge(dx, dy, 0, frame='gripper')`.** Image right is +dx and image up is +dy. One pixel of the 684 px frame is about depth / 302 m, where depth is the distance from the camera to the thing in that pixel. The rangefinder reads whatever is under the center, often clutter or a bin's contents, so it is the wrong depth for a pixel off-center. Use the estimated gripper height minus the target's height; bin rims are about 0.25 m above the floor, which halves the depth. In a script, `ob.gripper_camera_to_room([1, 0, 0])` gives image right in the room frame.
- **A held object blinds the rangefinder** and fills the middle of the palm camera. Use the estimated height while carrying, and ignore blobs in the middle of the frame when looking for things on the floor.
- **A tilt over ~7 deg near the floor means the gripper is resting on something.** Lines go slack and lateral nudges barely move it. Lift a few cm before moving sideways.

### Moving

- **Prefer to move with swing cancellation turned on.** Swing cancellation uses the gripper IMU to cancel swing in the pole and makes motion more reliable. It only works well after good calibration; the robot's config records whether it was calibrated and found to work well. It can be unreliable near the ceiling regardless.
- **Motion, including auto grasp, may fail near walls.** To prevent tangles, a spool refuses to let out line when it reads almost no tension. Within about 20 cm of a wall the longest lines are the slack ones, so this shows up as phantom forces that keep the gripper from getting closer. It is worse in tall rooms.
- **Lines can hit tall furniture.** Away from the middle of the room, the lines pass low enough to touch things like a playhouse roof. Over-tension trips near tall furniture usually mean this; work elsewhere, or ask the user to move things into the open.

### Setting things down

- **Drop from low, aligned with the container.** About 0.3 m above the rim is enough. Higher drops bounce things out. Turn the wrist so a long object lies along the container's long axis before letting go; one that lies across it bounces out and can roll into a dead zone by a wall.
- **If laundry hangs low, lift it high enough above the basket first** so that it falls completely in and does not overhang the rim.
- **Long floppy things can be twirled in like spaghetti.** A long plush toy dropped from above drapes over the rim. Lowering it to just above the bottom while turning the wrist one or two full turns coils it inside. You might have to untwist to free the gripper.
- **Otherwise, set things down at the same height above a surface as you picked them up from.**

### Seeing

- **The position estimate drifts 5-20 cm** between visits, worst after a marker dropout, and height can drift by 0.3 m or more over many dives; a half calibration resets both. Absolute coordinates are not good enough for tight layouts; place relative to what the palm camera sees, and check the result in the ortho view.
- **The gantry marker drops out in predictable places,** such as very low, where it is viewed at a steep angle, or when it is hidden by the "cross" on top of the gantry. It can also be in a blind spot of either camera. Encoder based positioning (hang point prediction) keeps working and feeding the Kalman filter in the position estimator.
- **Ortho pixels to room:** on the 1000 px ortho, x = (u - 500) / 200, y = (500 - v) / 200 (`ml/ortho_target/model.py`).
- **The robot itself shows up in the ortho** as a smeared shape with a line: the gripper and pole projected from the air. It is not an obstacle on the floor. It can be white, copper, or pink.
- **Crop the ortho at full resolution** to count small objects; the default 512 px image is too coarse. Ask `get_images` for a crop, or save a crop of `ob.latest_ortho()` from a script.
- **The marker-fault popup can clear on its own** once the gantry rises.

## Clearing a floor

Lessons from tidying cluttered playrooms into bins. A two-hour session with hand-built loops cleared about 70 items; the same job through a queue-driven loop like `floorclean` took 45 minutes. Grasping was still more than half of the time, and retries were about 40% of grasping.

- **Plan the layout before picking anything up.** Every drop is a round trip, and the trip to the container usually costs more than the grasp. Light, empty bins can be carried: pick one up by its rim and set it down beside the pile before you start, and put each container close to the kind of thing it will collect. Then get a fix on each one with `findbasket`.
- **Run a half calibration before small-target drops.** The height estimate drifts during repeated dives, by up to 0.35 m in one session, and lateral position drifts too. `await ob.half_auto_calibration()` (or `run_command('HALF_CAL')`) takes about 2 s near the middle of the room. If `gripper_position()` reports the gripper below the floor, it is overdue.
- **Ask the user about placement.** Whose things they are and where they belong (papers by the computer, for example) is the user's call. Ask before treating anything as trash.
- **Leave alone what the user says to leave.** Large flat mats, brooms and other awkward things cost more than they're worth.
- **Keep a short list of what is left and why.** Out of reach, too flat, distracting the grasp, skipped at the user's request: when the user offers to help, that list tells them exactly what to move.
- **A high, idle robot is normal.** Users park it about 2 m up so people can walk under it, and a stop you did not send is usually the user. Ask why before restarting.

### The floorclean maneuver

`floorclean` is a built-in maneuver that runs the grasp, carry and drop loop, so you don't have to write one. It works without `--mcp_allow_code`. The robot works through a queue on its own while you look at images, so it is never waiting on you.

```
run_verb('cleandest pit -1.5 -1.75 1.0 0.4')       # big target: opens on the fly inside the 0.4 m circle
run_verb('cleandest bin 0.66 -0.04 0.6')           # small target: centers, descends, then opens
run_verb('cleanadd 0.2,0.3,pit -0.1,0.5,bin')      # queue jobs
run_verb('clean')                                  # start; returns at once
wait(until='event', timeout=60)
  -> a report event: grasp 1, outcome 'held', next 'carrying to pit ...', pad, finger, reason,
     followed by the palm image taken just after the grasp
run_verb('cleanto bin')                            # only if the grasp got something else
run_verb('cleanempty retry')                       # only if the image shows an empty hand
```

| Verb | What it does |
|---|---|
| `clean` | Motion task. Runs the queue, and finishes once the queue has stayed empty for 45 s. |
| `cleandest NAME X Y Z [RADIUS] [WRIST]` | Sets a place to let go, as a gripper position (a `findbasket` fix minus `pole_offset`). Use `-` to skip the radius. A wrist angle turns the wrist first, to line long items up with a container. |
| `cleanadd JOB ...` | Queues jobs, also during `clean`. A job is `x,y,dest[,tries,wander,hover,trust]`, with empty fields for the defaults (2 tries, 0.5 m wander, 0.55 m hover). |
| `cleanto NAME` | Changes where the carried item goes, without stopping. |
| `cleanempty [retry]` | The hand is empty: stops the carry, opens, and goes on to the next job. `retry` queues the job again. Refused once the item can no longer be redirected. |
| `cleanclear`, `cleanshow` | Empties the queue, or shows it with the current job and destinations. |
| `cleanstats` | Totals for jobs, grasp attempts and time per phase, and the path of the per-job log. |

- **Order is chosen for you.** The next job is the one with the least travel from the gripper, through the item, to its container.
- **Follow it with `wait(until='event')`.** Each grasp report comes as an event. Pass the `next_event_seq` from the last reply as `since`, or an event that arrived between calls can be missed.
- **It carries at once; look at the snapshot while it flies.** Redirect only if it grabbed something unexpected.
- **Redirect fast, or not at all, on short carries.** A carry can take only a few seconds, and an agent turn takes 4-15 s. `cleanto` is refused once the gripper has started down over a small target, and the redirect is lost if the item has been released. Set the likely destination in the job to begin with.
- **Check redirects with a script.** `run_verb` does not return a non-motion verb's value, so `cleanto` gives no sign of whether it was accepted. Read the maneuver's state from `run_script(motion=False)`.
- **Near an on-the-fly target, don't let the servo choose.** Items grabbed beside the ball pit landed in it before a redirect could arrive (a booklet, a fabric item, a toy phone). Near the pit, queue only what is clearly a ball, with a wander of about 0.25 and a lower hover. Don't queue items against the rim either: the gripper can grab the rim and tip the pit over.
- **Flag thin items `trust`.** A rubber glove or a sock can close the fingers past the "closed on nothing" check. `trust` keeps the hold, at the cost of sometimes carrying nothing, so look at the image.
- **Coordinates are starting points.** A grasp often gets a neighbor within `wander`, so refresh the queue from a new ortho view as it empties, and clear jobs whose items have gone. A miss costs 15-60 s.

### Checking every grasp

Look at what every grasp got, not only the ones that seem suspicious. A grasp can report a hold with nothing in it, pick up two items where you queued one, or get a neighbor of a different type. In one sorting run, the first grasp was a false hold and the second picked up two markers, and neither was noticed until the user asked. Keep a tally per grasp (job, what the image shows, where it went) so the counts per destination stay right, and re-survey when a grasp takes an item other than its job's, since that job's coordinates are now stale.

After every grasp attempt, held or not, floorclean sends a `report` event with `report: 'grasp'` and the palm image taken just after it:

| Field | Meaning |
|---|---|
| `grasp` | Counts the reports, to keep your tally against. |
| `outcome` | `held` (now carrying), `missed`, or `rejected as empty` (fingers shut on low pad pressure; not checked for `trust` jobs). |
| `next` | What the robot is doing now: carrying to a destination, trying the job again, or giving up on it. |
| `job`, `dest`, `attempt`, `tries` | The job, where a held item is going, and which attempt this was. |
| `pad_voltage`, `finger_angle`, `target_force` | Pad pressure held, finger angle (90 closed), and the grip force the fingers were told to hold. |
| `reason`, `evidence`, `servo_attempts` | Why the visual servo's last approach ended, what its grip tests found, and how many approaches it made. |

The robot doesn't wait for you: a held item is already on its way. Look at the image and decide:

- **Got what the job expected:** do nothing.
- **Got something else, or two items of another type:** `cleanto` the right destination at once.
- **Empty hand:** `cleanempty retry` to queue the job again, or `cleanempty` if the item has gone. The fingers open where the gripper is, so if the image is ambiguous, let the carry finish instead.

The reply's `next_event_seq` goes in the next `wait` as `since`. A report's image is taken after the servo lifts, so a small item can be hidden by the fingers; judge it with the pad voltage too.

Measured on one cluttered playroom: about 66 items in 45 minutes, a median cycle of 26 s into a ball pit and 32 s into a bin, with 56% of the time spent in the grasp.

### Speeding it up

In order of payoff:

- **Cut grasp retries.** Retries cost far more than travel. Start each grasp with something graspable in the middle of the frame. Reject an empty hand by finger angle and pad voltage together (see "Using automatic grasping"), or thin objects get thrown away as misses.
- **One `grasp()` call per job, then requeue misses for later.** Each call already makes up to 3 internal attempts. A second call at once usually repeats the first failure; coming back after nearby items have moved works better.
- **Cut travel.** Move light containers beside the pile at the start. Grasp near the last drop point instead of always returning to one spot. For a far, fixed container (a ball pit in a corner), clear what goes into the near containers first, so that late trips to the far one are not mixed in with everything else.
- **Merge soft things going to the same place.** Dropping one sock on another and grabbing both saves a trip. This does not work for hard toys.
- **Keep your own turns cheap.** One snapshot per cycle, taken by the `wait` that ends the motion, is enough to identify the item and choose its container. Batch maneuver edits, since each reload and test costs a minute or more.
- **Avoid long side trips mid-task.** `spin-recover` (about 2 minutes) and other calibrations belong at the start, or after a clear sign that something is wrong.
- **Try a grab profile on a few items before committing.** `grab-profile fast` scored 1 hold in 5 on 2026-11-10, against 5 in 10 for `default` the same day; its misses shut the fingers on nothing. Switch back after about 5 misses rather than running a whole job on it.
- **Capture the visual servo's own log** to learn why grasps end. From `run_script(motion=False)`, add a `logging.FileHandler` to the `nf_robot.host.visual_servo` logger. Its lines (`Close head says go`, `approach ended: ...`, `Close ended empty ...`) separate profile problems from model problems.
- **Report per subtask.** Give time spent flying, grasping, carrying and calibrating, plus holds per `grasp()` call, false holds rejected, and items that went to the wrong place. `cleanstats` has most of this.

## The experimental loop

Use this loop to develop a behavior:

1. **Observe.** Call `get_state` and look with `get_images`. Use `run_script(motion=False)` to read anything the getters expose:
   ```python
   async def run(ob, m):
       return dict(range=ob.laser_range(), tilt=ob.pole_tilt(), holding=ob.is_holding())
   ```
2. **Probe with primitives.** Try `nudge`, `move_to`, `run_command('GRASP')`, `grip` and `set_fingers`, then `wait`. Learn how the robot responds before you automate anything.
3. **Write a maneuver.** Save it to a file and load it with `load_maneuver(path=...)`, or pass `source` inline. It answers to the verbs you declare.
4. **Run it** with `run_verb('yourverb args')`, then call `wait(until='motion_done', snapshot='gripper')`.
5. **Judge the run.** Read the motion result, the `log` events your code wrote, and the images. Did it do what you meant? If not, form one specific hypothesis about why.
6. **Make changes and reload** with `load_maneuver` under the same `module_name` (with a path, edit the file and load it again). The old version is removed and the new one registered, with no restart. If the new source fails to import, the old version stays loaded and you get the error.
7. **Repeat**, keeping the moves small until the behavior is right.
8. **Save it** when you have accomplished the goal: `save_maneuver(module_name)` writes it to the maneuver folder, and it loads on every start from then on.

Tell the user what you are trying and why as you iterate.

## Writing a maneuver

```python
import asyncio, logging
import numpy as np
from nf_robot.host.maneuver import Maneuver, verb, TiltWatch

logger = logging.getLogger(__name__)    # INFO and above reach you as `log` events

class Hover(Maneuver):
    name = 'hover'                       # unique; also the owner name in results
    title = 'Hover'                      # shown on the UI's progress bar

    @verb('hover', motion=True)          # run_verb('hover 0.3') runs this as the motion task
    async def hover(self, height='0.3'):
        """Hold the gripper at a height above whatever is under it."""
        target = float(height)
        watch = TiltWatch(self.ob)       # trips if the pole leans as if it hit something
        try:
            for step in range(40):
                if (why := watch.check()) is not None:
                    raise RuntimeError(why)          # ends as outcome 'failed' with this message
                rng = self.ob.laser_range()
                if rng is None:
                    await asyncio.sleep(0.1)
                    continue
                error = rng - target
                logger.info('step %d range %.3f error %.3f', step, rng, error)
                if abs(error) < 0.01:
                    return dict(range=rng, steps=step)   # becomes the result's `value`
                await self.ob.nudge_gantry(np.array([0.0, 0.0, -np.clip(error, -0.05, 0.05)]))
            return dict(range=self.ob.laser_range(), steps=40, converged=False)
        finally:
            self.ob.slow_stop_all_spools()   # cancellation can land at any await
```

**Rules:**

- **Use only the public API.** Call observer methods without a leading underscore, through `self.ob`. Don't touch `ob.pe`, `ob.datastore`, `ob.gripper_client` or `ob.anchors`, `api_docs()` lists the public API, and `api_docs('seek_goal')` gives one method in full. `api_docs('maneuver_readme')` is the complete maneuver guide with a longer example.
- **Bring the robot to rest when a motion method ends.** Wrap the body in `try`/`finally` and call `self.ob.slow_stop_all_spools()` in the `finally`. A stop, a new command or a safety monitor can cancel it at any `await`. This leaves the robot hanging somewhere, which is fine. Parking should be done only at the end of the session or if asked.
- **Inside a motion task, `await` other motion coroutines directly** (`seek_goal`, `nudge_gantry`, `grasp`, ...). Never use `invoke_motion_task` there, because it would cancel the task you are in.
- **Keep heavy work off the event loop.** Model inference or big numpy work goes through `await self.run_in_thread(fn, ...)`. The loop also runs telemetry and the safety monitors, and it is very full already.
- **For velocity control**, call `await self.ob.move_direction_speed(velocity, key=self.velocity_key())` repeatedly; a key expires 2 s after its last command. Zero it when done. Respect `self.ob.speed_limit()`.
- **Return a value from a motion method** to have it land in the result's `value`. A small dict of what happened is easier to judge than logs alone.
- **Use the other decorators where they fit.** `@command(control.Command.X)` handles a UI command, `@startup_step('name')` adds a startup step, and `self.spawn(coro)` starts a background task. Failures in spawned tasks arrive as `log` events.
- **One module can define several maneuvers.** Reloading the module replaces all of them.

## Writing a custom grasp

Try auto grasp first (see "Using automatic grasping"). Write your own grasp only if the user asks for one, or a situation really calls for it, for example an object auto grasp keeps missing.

**Close the fingers at a rate rather than commanding a closed finger angle.** The gripper has a low-level controller for this. While the fingers close at the commanded finger speed, the pads sense pressure; on contact the gripper switches itself to force mode. From then on a finger speed is the rate the holding force changes (normalized 0 to 1, held by a PID loop): positive tightens, 0 holds the force where it is, and negative loosens until, below zero, it lets go. Finger speed commands expire after 0.2 s, so they have to be repeated.

An angle command defeats all of this. The object stops the fingers short of the angle, the servo keeps pushing toward it, and its overload cutout drops whatever it held, typically mid-carry when the load rises. An angle command also takes the gripper out of force mode.

- **`grip(hold_force)`** closes at a constant rate until the force is reached and then holds it. `await ob.close_grip(hold_force=0.25)` does the same from code. About 0.25 suits most things; soft or floppy things like cloth take less, heavy things more.
- **`set_fingers(angle)`** is for opening (letting go) and for shaping the empty hand before a dive.
- **`run_command('GRASP')`** (or `await ob.grasp()`) is the automatic grasp: it centres over an object with the visual servo model and closes by force itself. Use it instead of the above unless you have a reason not to.

A grasp in a maneuver:

```python
await self.ob.set_finger_angle(-60)                  # open, before reaching the object
...                                                  # descend until the jaws are around it
grip = await self.ob.close_grip(hold_force=0.25)     # close at a constant rate, hold by force
if not grip['held']:
    raise RuntimeError(f'nothing between the fingers: {grip}')
...                                                  # carry it; the gripper keeps the force
await self.ob.set_finger_angle(-60)                  # let go
```

Tricks for a custom grasp:

- **In clutter, dive in with the fingers nearly closed.** Close to ~80 before descending, and open them only near the object (laser range ~0.08 m). Opening pushes neighbours aside instead of a finger landing on them. Objects have to be between the fingers to grasp.
- **Open fingertips reach ~0.10 m below the rangefinder.** With the fingers open the laser never reads less than ~0.10 over bare floor; open them at ~0.15 m, then lower in small steps and stop when the pole starts to lean (fingertips on the floor) and close there.

## Scripts

`run_script(source)` runs `async def run(ob, m)` once. `ob` is the observer and `m` is a maneuver for helpers like `m.notify` and `m.velocity_key()`.

- **`motion=True` (the default)**: use this whenever the script can command motion of any kind (spools, gantry, wrist or fingers) at any point in its run, directly or through anything it calls. It runs as the motion task, replacing whatever was moving, and the stop button and safety monitors can cancel it. The tool returns at once; follow it with `wait`.
- **`motion=False`**: use this only for a script that never moves anything, such as one reading getters or computing something. It runs beside the motion task without disturbing it and returns its value directly. Nothing can stop it, so a script that moves the robot must never run this way.

Scripts are good for one-off measurements. For anything you will run more than once, write a maneuver so the user can run it from the UI's debug box too.

## When things go wrong

- **`no frame from ... within 3 s`:** that camera isn't streaming. Check `components` and `anchor_cameras` in `get_state`.
- **Code tools refused:** the user started the server without `--mcp_allow_code`. Ask them whether they want to enable it.
- **A command did nothing:** look at `get_events` for a `log` warning, and at `last_motion_result` in `get_state`.
- **Hang position desync:** if positions look wrong (an image shows the gripper somewhere other than where `gripper_position` says), or movement is unreliable or causing unwanted slack lines or swinging, get the gantry to where the cameras can see it and run `run_command('HALF_CAL')`, which re-references the lines from the cameras.
- **If swing cancellation is pumping instead of damping:** turn it off and notify the user. With their OK, `run_command('RESTORE_SWING_CANCELLATION')` re-measures the gripper spin, checks damping, and tunes the latency if the check fails. It needs the gripper 0.25 to 2 m above textured floor with room for a 40 cm circle.
- **`spin-recover` can switch swing cancellation off.** It ends with a damping check, and if that check trips the tension limit it marks swing cancellation unverified. `prefer_swing_cancellation()` then leaves it off for every maneuver. Tell the user; they decide whether to turn it back on with `ob.set_swing_cancellation(True)`.
- **A "line looks derailed" stop can be a false positive**, for example while the gripper is pressed against something. Stop and ask the user to check the spool before moving again.
- **If you knock over or dump out a basket or trash can**, you can try picking it back up by the rim with a custom grasp and maneuver, but if you end up making it worse, just notify the user.

## Setup

```sh
pip install "nf_robot[host]"
stringman-headless --mcp --mcp_allow_code --maneuver_dir ./agent_maneuvers
claude mcp add --transport http stringman http://127.0.0.1:4250/mcp
```

- **Port:** `--mcp` takes an optional port (4250 by default).
- **Code tools:** `--mcp_allow_code` lets the agent run Python inside the observer process. Leave it off to allow driving and watching only.
- **Saved maneuvers:** `--maneuver_dir` is where saved maneuvers live and are loaded from at startup.
- **Remote machines:** the server listens on 127.0.0.1 only. To reach it from another machine, use an SSH tunnel: `ssh -L 4250:127.0.0.1:4250 robot-host`.