import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
// Import the generated protobuf classes
import { nf } from './generated/proto_bundle.js';
import { Gripper } from './objects/gripper.ts';
import { ArpAnchor } from './objects/arp_anchor.ts';
import { Eyelet } from './objects/eyelet.ts';
import { Gantry } from './objects/gantry.ts';
import { Cable } from './objects/cable.ts';
import { FloorProjection } from './objects/floor_projection.ts';
import { DynamicRoom } from './objects/dynamic_room.ts'
import { ZoneOverlay } from './objects/zones.ts';
import { ZoneEditor } from './objects/zone_editor.ts';
import { ZoneList } from './ui/zone_list.ts';
import { SightingsManager } from './objects/sightings_manager.ts'
import { VideoFeed } from './ui/video_feed.ts'
import { GamepadController } from './ui/gamepad.ts'
import { MobileShell } from './ui/mobile.ts'
import { TargetListManager } from './ui/target_list_manager.ts'
import { initTheme, onThemeChange, themeColor, setTheme, pinnedTheme, SCHEMES } from './ui/theme.ts'
import { Say, Listen } from './utils.ts';
import { setHostVersion, hostSupports } from './version_gates.ts';
import { isTutorialMode, maybeStartTutorial } from './tutorial.ts';

import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js';
import { GTAOPass } from 'three/examples/jsm/postprocessing/GTAOPass.js';
import { OutlinePass } from 'three/examples/jsm/postprocessing/OutlinePass.js';
import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js';

// Auth Manager — supplied by the host page on window.__playroomAuthBridge,
// since account/robot-registry logic differs between hosts (see auth-bridge.ts).
import { getAuthBridge, type RobotInfo } from './auth-bridge.ts';
const AuthManager = getAuthBridge();

// --- GLOBAL VARIABLES ---
const DEFAULT_CAM_TILT = 30.0; // degrees — matches the standard tilt adapter
// Toothed tilt adapters are set by how many teeth are exposed; index = tooth count, value = degrees.
const TILT_TEETH_ANGLES = [22.0, 26.0, 30.0, 34.0, 38.0, 42.0];
// Value of the tilt option added for a configured angle that is not on the toothed scale.
const CONFIGURED_TILT_OPTION = 'configured';

// Debug toggle: show wireframe frustum helpers for the anchor cameras used in floor-projection raycasting
const SHOW_ANCHOR_CAMERA_FRUSTUMS = false;

// Debug toggle: report the robot as connected and calibrated regardless of telemetry
// And allow all tutorial messages to proceed by just closing them.
export const OVERRIDE_READINESS_GATES = false;

const urlParams: URLSearchParams = new URLSearchParams(window.location.search);
// If robotid is set in URL, we force cloud login. Otherwise we start the landing UI.
let currentRobotId: string | null = urlParams.get('robotid'); 
let detectedRobotId: string | null = null; // Stored from incoming telemetry
let swingCancellationEnabled = false;
let autoTargetEnabled = false;
let userRobots: RobotInfo[] = [];

// Calibration tracking variables
let isFullCalibrationActive = false;
let anchorsSeeingOriginCard: number[] = [];
let lastCalibratedStatus: nf.common.CalibratedStatus = nf.common.CalibratedStatus.CALIBRATEDSTATUS_UNSET;

// Gripper Sensor State
let currentGripperPressure = 0;
let currentGripperTargetForce: number | null = null;
// Declared up here because the render loop, started at module load, reads them.
let expandedFeedId: string | null = null;
// Height left free under the expanded gripper feed for the docked grip gauge.
const GRIP_GAUGE_STRIP_PX = 28;

// LeRobot Session State
let isLeRobotSessionActive = false;
let isLeRobotStarting = false; // Track pending startup
let leRobotState: nf.common.LerobotStatus = nf.common.LerobotStatus.LEROBOTSTATUS_NA;
let numEpisodesRecorded = 0;
let datasetEpCount = 0;
let hfRepoId = "username/my-lerobot-dataset";
let policyRepoId = "username/my-policy";
let lerobotError: string | null = null;
// Last error already shown in a popup, so a status repeated every few seconds
// (e.g. a camera that stays frozen) doesn't reopen the dialog under the operator.
let poppedLerobotError: string | null = null;
let episodeStartTime: number | null = null;
let sentFinalizeCommand = false;
let episodesUntilCheckpoint: number | null = null;

// Motion perspective modes
const perspViewport = 0; 
const perspPerson = 1;
const perspTop = 2;
const perspBottom = 3;
const perspGripper = 5;
let currentPerspective: number = perspGripper; // control the initial selection

// Picks the color scheme before anything reads a color out of it.
initTheme();

// Scene Setup
const scene = new THREE.Scene();
scene.background = themeColor('--scene-bg');
onThemeChange(() => { scene.background = themeColor('--scene-bg'); });

const camera = new THREE.PerspectiveCamera(65, window.innerWidth / window.innerHeight, 0.01, 100);
camera.position.set(2, 2, 5);

const renderer = new THREE.WebGLRenderer({ antialias: true });
// Cap device pixel ratio so high-DPI phones don't try to render at 3× cost.
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));

// Initialize Composer
const composer = new EffectComposer(renderer);

// Render Pass: Draws the scene normally first
const renderPass = new RenderPass(scene, camera);
composer.addPass(renderPass);

// GTAO Pass: Adds the shading
const gtaoPass = new GTAOPass(scene, camera, window.innerWidth, window.innerHeight);
gtaoPass.setSize(window.innerWidth, window.innerHeight);
composer.addPass(gtaoPass);

// Outline Pass for prominent hover selection
const outlinePass = new OutlinePass(new THREE.Vector2(window.innerWidth, window.innerHeight), scene, camera);
outlinePass.edgeStrength = 5.0; // Prominence of the outline
outlinePass.edgeThickness = 2.0; // Thickness of the outline
outlinePass.edgeGlow = 0.0;
outlinePass.visibleEdgeColor.set(0xffffff); // Bright white outline
outlinePass.hiddenEdgeColor.set(0x888888); // Dimmer if occluded
composer.addPass(outlinePass);

// Output Pass: Tone mapping and sRGB conversion
const outputPass = new OutputPass();
composer.addPass(outputPass);

composer.setSize(window.innerWidth, window.innerHeight);
renderer.setSize(window.innerWidth, window.innerHeight);
document.body.appendChild(renderer.domElement);

// Skip GTAO on mobile — too expensive on phone GPUs.
if (MobileShell.shouldEnable()) {
  gtaoPass.enabled = false;
}

const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 1.5, 0);
controls.update();

// Lights
const ambientLight = new THREE.AmbientLight(0x808080, 2);
scene.add(ambientLight);
const dirLight = new THREE.DirectionalLight(0xffffff, 3);
dirLight.position.set(2, 5, 2);
scene.add(dirLight);

// Geometry
const room = new DynamicRoom(scene);
// keep out and keep in zones from the robot's config
const zoneOverlay = new ZoneOverlay(scene);
// dragging zone faces in the 3D view, while turned on from the menu
const zoneEditor = new ZoneEditor({
  scene, camera, dom: renderer.domElement, controls, overlay: zoneOverlay,
  onCommit: (zones) => sendControl([nf.control.ControlItem.create({ setZones: { zones } })]),
  onActiveChange: (active) => {
    document.getElementById('toggle-edit-zones-indicator')?.classList.toggle('status-offline', !active);
    zoneList.setVisible(active);
    if (active) clearHover();
  },
  onZonesChange: (zones) => zoneList.update(zones),
});
const zoneList = new ZoneList(zoneEditor);

// Input handler
const gamepad = new GamepadController();

// Shared corners array: 2 anchors (indices 0-1) + 2 eyelets (indices 2-3), the fixed
// Arpeggio topology. Placeholders match the host's default layout in config_loader.py
// (anchors diagonally opposite, each eyelet across the wall from its anchor).
const acoords = [
  { x: 2,  y: 2,  rotZ: -Math.PI / 4 },
  { x: -2, y: -2, rotZ: 3 * Math.PI / 4 },
  { x: -2, y: 2,  rotZ: 3 * Math.PI / 4 },
  { x: 2,  y: -2, rotZ: Math.PI / 4 },
];

const corners: (ArpAnchor | Eyelet)[] = acoords.map((ac, i) => {
  const corner: ArpAnchor | Eyelet = i < 2 ? new ArpAnchor(scene, room, i) : new Eyelet(scene, room, i);
  corner.setPose(nf.common.Pose.create({
    position: { x: ac.x, y: ac.y, z: 3 },
    rotation: { x: 0, y: 0, z: ac.rotZ }
  }));
  return corner;
});

// Gantry
const gantry = new Gantry(scene);

// Gripper
const gripper = new Gripper(scene);

// Main support Cables
const cables: Cable[] = [0, 1, 2, 3].map((i) => {
  const cable = new Cable(scene);
  cable.update(corners[i].grommet_pos, gantry.position, 0.0)
  return cable;
});

// Wall-Routing Cables for Arpeggio
const wallCables: Cable[] = [];

// Lines are drawn in this color while the anchors have torque off.
const TORQUE_OFF_CABLE_COLOR = 0xc93a52;
let torqueEnabled = true;

function applyCableColors() {
  const color = torqueEnabled ? Cable.DEFAULT_COLOR : TORQUE_OFF_CABLE_COLOR;
  for (const cable of [...cables, ...wallCables]) cable.setColor(color);
}

// Visual gantry factor
const gantryVisualCube = new THREE.Mesh(
  new THREE.BoxGeometry(0.1, 0.1, 0.1),
  new THREE.MeshStandardMaterial({ color: 0xff0000, transparent: true, opacity: 0.5 }));
gantryVisualCube.quaternion.setFromAxisAngle( new THREE.Vector3( 0, 1, 0 ), Math.PI / 4 );
gantryVisualCube.position.set(-0.2, 1.5, 0);
scene.add(gantryVisualCube);

// Visual hang factor
const gantryHangCube = new THREE.Mesh(
  new THREE.BoxGeometry(0.1, 0.1, 0.1),
  new THREE.MeshStandardMaterial({ color: 0x0099ff, transparent: true, opacity: 0.5 }));
gantryHangCube.quaternion.setFromAxisAngle( new THREE.Vector3( 0, 1, 0 ), Math.PI / 4 );
gantryHangCube.position.set(0.2, 1.5, 0);
scene.add(gantryHangCube);

// gantry sightings manager
const sightingsManager = new SightingsManager(scene);
// laser rangefinder feedback re-uses sightings manager class
const laserReadings = new SightingsManager(scene, {color: 0xFF0000, radius: 0.005});

const targetListManager = new TargetListManager();

// gamepad needs a reference
gamepad.targetListManager = targetListManager;

// Video feed managers
const firstOverheadVideo = new VideoFeed(document.getElementById('firstOverhead')!, targetListManager);
const secondOverheadVideo = new VideoFeed(document.getElementById('secondOverhead')!, targetListManager);
const gripperVideo = new VideoFeed(document.getElementById('gripper')!);
const overheadVideofeeds = [firstOverheadVideo, secondOverheadVideo];
const floorProjection = new FloorProjection(scene, 5, 0.001, targetListManager);

// Debug visualization: wireframe frustums for the anchor cameras used in floor-projection
// raycasting, so misalignment between the virtual camera and the video feed is visible.
const cameraHelpers: (THREE.CameraHelper | null)[] = [];

// Listen for hover changes in the manager to trigger repaints in video feeds
targetListManager.onTargetHover = () => {
  firstOverheadVideo.refresh();
  secondOverheadVideo.refresh();
  floorProjection.refresh();
};

targetListManager.onTargetSelect = () => {
  firstOverheadVideo.refresh();
  secondOverheadVideo.refresh();
  floorProjection.refresh();
};

// ------ Authorization and Connection Logic ------

let socket: WebSocket;
let isLanMode = false;
let isSimMode = false; // Track simulator mode

// Entitled level vs. effective level. They differ only in cloud mode, where driving is
// rationed: a driver holds a per-viewer WebRTC feed of every camera, so more people can
// be entitled to drive than the media gateway can serve. Entitled but queued degrades to
// spectator. Everything below gates on currentAccessLevel, the effective one. Both are
// 'owner' until resolved and in LAN/sim modes, which have no cloud auth or rationing.
let grantedAccessLevel: string = 'owner';
let currentAccessLevel: string = 'owner';
// Latest DriverSlotStatus from the control plane, or null in LAN/sim mode and
// before the first one arrives.
let driverSlot: nf.telemetry.IDriverSlotStatus | null = null;

// Mirrors ACCESS_RANK in the control plane's database.py.
const ACCESS_RANK: Record<string, number> = {
  spectator: 0, limited_driver: 1, full: 2, owner: 3,
};

// TEMP (testing): ?force_access=<level> runs the UI at a lesser level without a second
// account. The control plane enforces it downgrade-only on /control (main.py); this
// starts the UI in the matching state and forwards the parameter. Remove alongside the
// server knob.
function forcedAccessLevel(): string | null {
  const forced = new URLSearchParams(window.location.search).get('force_access');
  return forced && forced in ACCESS_RANK ? forced : null;
}
// Spectators send nothing; everyone else may send (the backend filters
// limited_driver, so the UI need only fully block spectators here).
function canSendControl(): boolean {
  return currentAccessLevel !== 'spectator';
}

// LeRobot recording/eval is a full-access feature; hidden for limited_driver and
// spectator. (updateLeRobotUI also consults this so it can't re-show the button.)
function canUseLeRobot(): boolean {
  return currentAccessLevel === 'owner' || currentAccessLevel === 'full';
}

// Command-issuing menu items and the levels allowed to use each. Items not listed
// (e.g. Toggle Log Panel, Get Stream Ticket) are view/utility and stay available.
// The backend is the real gate (access_policy.py); this just avoids dead buttons.
const CONTROL_MENU_ITEMS: Record<string, string[]> = {
  'action-pick-drop':         ['owner', 'full'],
  'action-half-cal':          ['owner', 'full', 'limited_driver'],
  'action-park':              ['owner', 'full'],
  'action-unpark':            ['owner', 'full'],
  'action-record-park':       ['owner', 'full'],
  'action-record-drop':       ['owner', 'full'],
  'action-grasp':             ['owner', 'full', 'limited_driver'],
  'action-toggle-orbit-person':['owner', 'full', 'limited_driver'],
  'action-full-cal':          ['owner', 'full'],
  'action-restore-swing':     ['owner', 'full'],
  'action-dataset':           ['owner', 'full'],
  'action-collect-images':    ['owner', 'full'],
  'action-update-firmware':   ['owner', 'full'],
  'action-toggle-torque':     ['owner', 'full'],
  'action-toggle-tension-reg':['owner', 'full'],
  'action-debug-send':        ['owner', 'full'],
};

// Gray out the controls the current access level can't use (the `disabled` class the
// menu handlers respect) and show a level badge for non-owners.
function applyAccessLevelUI() {
  for (const [id, allowed] of Object.entries(CONTROL_MENU_ITEMS)) {
    const el = document.getElementById(id);
    if (!el) continue;
    const ok = allowed.includes(currentAccessLevel);
    el.classList.toggle('disabled', !ok);
    if (!ok) el.title = 'Not available at your access level';
  }

  // LeRobot recording/eval is a full-access feature.
  document.getElementById('btn-header-lerobot')?.classList.toggle('hidden', !canUseLeRobot());

  updateAccessBadge();
}

// Parking only works with the flat gantry marker: the fork on the wall is shaped around
// it, and the robots on the 500mm ABS pole carry the older box marker, which will not sit
// in it. Hiding the whole Parking section rather than just Park, because Unpark and Set
// Parking Location have nothing to be about on a robot that cannot park. An unknown pole
// leaves the menu alone - setup telemetry always carries a real one, and guessing would
// mean hiding it on every robot for the first second.
function applyParkingPoleGate() {
  const parking = document.getElementById('action-parking');
  if (!parking || lastPoleType == null) return;
  const boxMarker = lastPoleType === nf.common.PoleType.POLETYPE_ABS500
    || lastPoleType === nf.common.PoleType.POLETYPE_UNSPECIFIED;
  parking.classList.toggle('hidden', boxMarker);
}

// Small indicator of the current access level, shown just to the right of the
// online/offline status in the footer. Hidden for owners.
function updateAccessBadge() {
  const statusText = document.getElementById('status-text');
  let badge = document.getElementById('access-level-badge');
  if (!badge) {
    if (!statusText?.parentElement) return; // status line not in DOM yet
    badge = document.createElement('span');
    badge.id = 'access-level-badge';
    badge.style.cssText = 'margin-left:8px;background:rgba(0,0,0,0.55);color:#fff;' +
      'padding:2px 8px;border-radius:10px;font-size:11px;text-transform:capitalize;';
    statusText.insertAdjacentElement('afterend', badge);
  }
  // Queued shows the entitlement plus why it isn't live: a bare "spectator" for someone
  // the owner made a driver reads as a permissions bug.
  const waiting = driverSlot != null && !driverSlot.held && grantedAccessLevel !== 'spectator';
  badge.textContent = waiting
    ? `${grantedAccessLevel.replace('_', ' ')} (waiting)`
    : currentAccessLevel.replace('_', ' ');
  badge.style.display = currentAccessLevel === 'owner' && !waiting ? 'none' : 'inline-block';
}

// ============================================================
//  Driver slots
//
//  Driving costs a WebRTC feed per camera; spectating is a shared HLS remux. The
//  control plane rations driving and reports it with DriverSlotStatus, the one
//  telemetry item addressed to a single UI rather than broadcast.
// ============================================================

// Most recent VideoReady per feed. Driving and spectating fetch video by different
// routes, so a promotion or drop re-runs feed setup from these rather than waiting for
// the robot to re-announce.
const lastVideoReady = new Map<number, nf.telemetry.IVideoReady>();

function handleDriverSlotStatus(data: nf.telemetry.IDriverSlotStatus) {
  const wasSpectating = currentAccessLevel === 'spectator';
  grantedAccessLevel = data.grantedLevel || grantedAccessLevel;
  currentAccessLevel = data.effectiveLevel || grantedAccessLevel;
  driverSlot = data;

  applyAccessLevelUI();
  updateQueueBanner();

  // Only a move across the spectator boundary changes how video is fetched.
  if (wasSpectating !== (currentAccessLevel === 'spectator')) {
    console.log(`Driver slot ${data.held ? 'acquired' : 'lost'}; reconnecting video feeds`);
    for (const ready of lastVideoReady.values()) handleVideoReady(ready);
  }
}

// Top strip: queue position for a waiting driver, remaining idle time for an active one.
// Created on demand so the shell markup stays shared with LAN mode, which has neither.
function updateQueueBanner() {
  let banner = document.getElementById('driver-queue-banner');
  const waiting = driverSlot != null && !driverSlot.held && grantedAccessLevel !== 'spectator';

  if (!waiting) {
    banner?.remove();
    return;
  }
  if (!banner) {
    banner = document.createElement('div');
    banner.id = 'driver-queue-banner';
    // On body rather than #ui-layer: that layer is a named-area grid, and an
    // extra child would land in an unplaced cell and shove the panels around.
    document.body.appendChild(banner);
  }

  const position = driverSlot!.queuePosition ?? 0;
  const capacity = driverSlot!.capacity ?? 0;
  const place = position > 0 ? `You are #${position} in line` : 'Waiting for a free spot';
  banner.innerHTML =
    `<strong>${place}.</strong> ` +
    `This robot seats ${capacity} driver${capacity === 1 ? '' : 's'} at a time — ` +
    `you're watching until one frees up, and you'll take the controls automatically.`;
}

// Helpers to sync URL
function setUrlParam(id: string | null) {
  const url = new URL(window.location.href);
  if (id) {
    url.searchParams.set('robotid', id);
  } else {
    url.searchParams.delete('robotid');
  }
  window.history.pushState({}, '', url);
}

// ============================================================
//  Log Panel — bottom-of-screen strip toggled from the
//  Calibration & Maintenance menu.
// ============================================================
const MAX_LOG_LINES = 1000;
const logLines: string[] = [];

// Append forwarded log lines, capped at MAX_LOG_LINES, keeping the panel scrolled to the
// bottom if it already was.
function handleLogs(data: nf.telemetry.ILogs) {
  if (!data.line || data.line.length === 0) return;
  logLines.push(...data.line);
  if (logLines.length > MAX_LOG_LINES) {
    logLines.splice(0, logLines.length - MAX_LOG_LINES);
  }

  const content = document.getElementById('log-panel-content');
  if (!content) return;
  const atBottom = content.scrollHeight - content.scrollTop - content.clientHeight < 4;
  content.textContent = logLines.join('\n');
  if (atBottom) {
    content.scrollTop = content.scrollHeight;
  }
}

function showLogPanel() {
  document.getElementById('ui-layer')?.classList.add('logs-open');
  // Ask the robot to start forwarding debug logs over telemetry.
  simpleCommand(nf.control.Command.COMMAND_DEBUG_LOG_OVER_T);
}

function hideLogPanel() {
  document.getElementById('ui-layer')?.classList.remove('logs-open');
}

function isLogPanelOpen(): boolean {
  return document.getElementById('ui-layer')?.classList.contains('logs-open') ?? false;
}

// Log forwarding is per-observer-process state (a handler on the robot's logger), so a
// robot restart drops it while the panel stays open and empty. Re-asked on every
// offline->online edge; the robot side of this command is idempotent.
function resumeLogForwardingIfOpen() {
  if (isLogPanelOpen()) {
    simpleCommand(nf.control.Command.COMMAND_DEBUG_LOG_OVER_T);
  }
}

function toggleLogPanel() {
  const uiLayer = document.getElementById('ui-layer');
  if (!uiLayer) return;
  if (uiLayer.classList.contains('logs-open')) {
    hideLogPanel();
  } else {
    showLogPanel();
  }
}

// Entry Point
function initApp() {
  // No cloud account system (standalone, outside nf-main-site): hide cloud-only UI
  // rather than showing controls that would fail when used.
  if (!AuthManager.isCloudAvailable()) {
    document.getElementById('btn-cloud-mode')?.classList.add('hidden');
    document.getElementById('header-link-my-robots')?.classList.add('hidden');
  }

  // If a user is already logged in via Firebase session,
  // trigger a silent fetch of their robots list so that bound check works in LAN mode.
  AuthManager.initAuth(async (user) => {
    const btn = document.getElementById('btn-cloud-mode');
    if (btn && user) {
      btn.innerHTML = `My Robots<div class="landing-hint">Manage your cloud-connected robots</div>`;
      
      try {
        const token = await AuthManager.getAuthToken();
        userRobots = await AuthManager.apiListRobots(token);
      } catch (e) {
        console.warn("Silent robot list fetch failed:", e);
      }
    } else {
      // Signed out: nothing is bound to "us" any more.
      userRobots = [];
    }
    // Re-run on every auth change, signed in or out: it decides what the run
    // menu's account item says and does.
    refreshRunMenuAuth();
  });

  // Wired up front: the auth callback above need not fire, and the telemetry path that
  // also refreshes it waits on a robot id, which an unbound robot never reports.
  refreshRunMenuAuth();

  // Bind all landing and panel buttons unconditionally
  document.getElementById('btn-lan-mode')?.addEventListener('click', startLanFlow);
  document.getElementById('btn-sim-mode')?.addEventListener('click', startSimFlow);
  document.getElementById('btn-cloud-mode')?.addEventListener('click', handleCloudLogin);
  
  // Bind binding panel buttons
  document.getElementById('btn-cancel-bind')?.addEventListener('click', () => {
    document.getElementById('landing-layer')?.classList.add('hidden');
    document.getElementById('bind-robot-panel')?.classList.add('hidden');
    document.getElementById('landing-options')?.classList.remove('hidden');
  });
  
  document.getElementById('btn-confirm-bind')?.addEventListener('click', executeBind);

  // The /tutorial alias always starts in LAN mode and overlays the guided tour.
  if (isTutorialMode()) {
    startLanFlow();
    maybeStartTutorial();
  } else if (currentRobotId === 'lan') {
    startLanFlow();
  } else if (currentRobotId === 'sim') {
    startSimFlow();
  } else if (currentRobotId) {
    // URL param set -> Force cloud flow
    updateRobotIdUI(currentRobotId);
    startCloudFlow(currentRobotId);
  } else if (!AuthManager.isCloudAvailable()) {
    // No cloud account system: LAN is the only working option (Sim mode is
    // nf-main-site's own FastAPI endpoint), so skip the landing panel.
    startLanFlow();
  } else {
    // No URL param -> Show landing page
    const landing = document.getElementById('landing-layer');
    if (landing) landing.classList.remove('hidden');
  }
}

// LAN Mode Flow
function startLanFlow() {
  isLanMode = true;
  setUrlParam('lan');
  document.getElementById('landing-layer')?.classList.add('hidden');
  updateRobotIdUI("Localhost");
  
  // Show the Bind button since we are in LAN mode
  document.getElementById('action-bind')?.classList.remove('hidden');
  
  // The control websocket's host depends on how this page was loaded. Hosted by
  // neufangled.com, LAN mode means browser and robot on one machine, so localhost.
  // Self-hosted by stringman-headless (--serve_ui), the page came from the robot's own
  // LAN address, so the robot is wherever the page came from. Deriving the host from
  // window.location also keeps this same-origin, avoiding mixed-content blocking: an
  // https:// page cannot open ws:// to a non-loopback LAN host.
  const target = AuthManager.isCloudAvailable()
    ? "ws://localhost:4245"
    : `${window.location.protocol === 'https:' ? 'wss:' : 'ws:'}//${window.location.hostname}:4245`;
  connect(target);
}

// Sim Mode Flow
function startSimFlow() {
  isSimMode = true;
  setUrlParam('sim');
  document.getElementById('landing-layer')?.classList.add('hidden');
  document.getElementById('btn-header-lerobot')?.classList.add('hidden');
  document.getElementById('lerobot-overlay')?.classList.add('hidden');
  updateRobotIdUI("Simulated Robot");

  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  const wsUrl = `${protocol}//${window.location.host}/simulated/arp`;
  
  connect(wsUrl);
}

// Cloud Mode Flow
async function handleCloudLogin() {
  AuthManager.initAuth();
  try {
    const token = await AuthManager.getAuthToken();
    document.getElementById('landing-options')?.classList.add('hidden');
    document.getElementById('robot-list-panel')?.classList.remove('hidden');
    userRobots = await AuthManager.apiListRobots(token);
    renderRobotList(userRobots);
  } catch (error) { console.error("Login failed:", error); }
}

async function startCloudFlow(robotId: string) {
  AuthManager.initAuth();
  try {
    const token = await AuthManager.getAuthToken();

    // Resolved before connecting so the UI starts in the right state: the entitled level,
    // and whether a driver slot is free to use it. force_access downgrades both.
    try {
      const access = await AuthManager.apiGetMyAccess(robotId, token);
      grantedAccessLevel = access.access_level;
      currentAccessLevel = access.effective_access_level;

      // Downgrade-only, matching what the server will do with the same value.
      const forced = forcedAccessLevel();
      if (forced && ACCESS_RANK[forced] < ACCESS_RANK[grantedAccessLevel]) {
        grantedAccessLevel = forced;
        currentAccessLevel = forced;
      }
      if (access.slot && !access.slot.held && currentAccessLevel !== grantedAccessLevel) {
        // Said before the 3D scene loads over it: connecting happens either way, but the
        // reason the controls are dead should not be a mystery.
        console.log(
          `All ${access.slot.capacity} driver slots on ${robotId} are taken ` +
          `(${access.slot.queue_length} waiting); connecting as a spectator.`
        );
      }
    } catch (e) {
      console.warn('Could not resolve access level, assuming owner:', e);
      grantedAccessLevel = 'owner';
      currentAccessLevel = 'owner';
    }
    applyAccessLevelUI();

    const ticket = await AuthManager.apiGetStreamTicket(robotId, token);
    document.getElementById('landing-layer')?.classList.add('hidden');
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    let url = `${protocol}//${window.location.host}/control/${robotId}?ticket=${encodeURIComponent(ticket)}`;
    // Forwarded explicitly: the parameter is on the page URL, and nothing else
    // carries it through to the control socket.
    const forcedForSocket = forcedAccessLevel();
    if (forcedForSocket) url += `&force_access=${encodeURIComponent(forcedForSocket)}`;
    connect(url);
  } catch (error) { console.error("Cloud connection failed:", error); }
}

// --- Binding Logic ---

async function handleBindAction() {
  // A previously-anonymous robot has no id to detect: apiBindRobotV2 mints one on bind,
  // so no robot id from telemetry is needed here.

  // Force Login (if not already)
  AuthManager.initAuth();
  try {
    await AuthManager.getAuthToken();
    
    // Show Bind Panel
    const landing = document.getElementById('landing-layer');
    const options = document.getElementById('landing-options');
    const bindPanel = document.getElementById('bind-robot-panel');
    
    if (landing && options && bindPanel) {
      landing.classList.remove('hidden');
      options.classList.add('hidden');
      bindPanel.classList.remove('hidden');
    }
  } catch (error) {
    console.error("Login required for binding:", error);
    alert("You must log in to bind a robot.");
  }
}

async function executeBind() {
  const nickname = (document.getElementById('bind-nickname') as HTMLInputElement)?.value || "Stringman";
  try {
    const token = await AuthManager.getAuthToken();
    await new Promise(r => setTimeout(r, 100));
    // Binding an anonymous robot needs no client-supplied id: the server mints an id and
    // key, which go to the robot over its live LAN control link as RelayCreds, so it can
    // store them and reconnect authenticated as its new id.
    const { robotId, key, controlPlaneHost } = await AuthManager.apiBindRobotV2(nickname, token);
    sendControl([nf.control.ControlItem.create({
      addRelayCreds: nf.common.RelayCreds.create({ robotId, key, controlPlaneHost }),
    })]);
    document.getElementById('landing-layer')?.classList.add('hidden');
    document.getElementById('bind-robot-panel')?.classList.add('hidden');
    showPopup({message: "Success! Robot bound to your account."});
    // Refresh robots list
    userRobots = await AuthManager.apiListRobots(token);
    refreshRunMenuAuth();
  } catch (error) { console.error(error); }
}

function refreshRunMenuAuth() {
  const authMenuItem = document.getElementById('action-robot-auth');
  if (!authMenuItem) return;

  if (!AuthManager.isCloudAvailable()) {
    authMenuItem.classList.add('hidden');
    return;
  }

  const robotInfo = userRobots.find(b => b.robotid === detectedRobotId);

  if (!robotInfo) {
    // Robot is not bound to this user
    authMenuItem.classList.remove('hidden');
    authMenuItem.textContent = "Bind to account";
    authMenuItem.onclick = handleBindAction;
  } else if (robotInfo.role === 'owner') {
    // User is the owner
    authMenuItem.classList.remove('hidden');
    authMenuItem.textContent = "Share access";
    authMenuItem.onclick = handleShareAction;
  } else {
    // User is a guest
    authMenuItem.classList.add('hidden');
  }
}

// --- Unbind Logic ---

// Callback storage for the confirmation dialog
let pendingConfirmAction: (() => void) | null = null;

function initConfirmDialog() {
  const overlay = document.getElementById('confirm-overlay');
  const yesBtn = document.getElementById('confirm-yes');
  const noBtn = document.getElementById('confirm-no');

  if (yesBtn) {
    yesBtn.addEventListener('click', () => {
      if (pendingConfirmAction) pendingConfirmAction();
      overlay?.classList.add('hidden');
      pendingConfirmAction = null;
    });
  }

  if (noBtn) {
    noBtn.addEventListener('click', () => {
      overlay?.classList.add('hidden');
      pendingConfirmAction = null;
    });
  }
}
initConfirmDialog();

// Put a yes/no question in front of the user, running `action` only on yes.
function askConfirm(message: string, action: () => void) {
  const overlay = document.getElementById('confirm-overlay');
  const msg = document.getElementById('confirm-message');
  if (!overlay || !msg) return;
  msg.textContent = message;
  overlay.classList.remove('hidden');
  pendingConfirmAction = action;
}

function handleUnbindClick(e: Event, robotId: string) {
  e.stopPropagation(); // prevent selecting the robot
  
  const overlay = document.getElementById('confirm-overlay');
  const msg = document.getElementById('confirm-message');
  
  if (overlay && msg) {
    msg.textContent = `Unlink robot ${robotId} from your account?`;
    overlay.classList.remove('hidden');
    
    pendingConfirmAction = () => executeUnbind(robotId);
  }
}

async function executeUnbind(robotId: string) {
  try {
    const token = await AuthManager.getAuthToken();
    
    await AuthManager.apiUnbindRobot(robotId, token);

    // Refresh list
    const robots = await AuthManager.apiListRobots(token);
    renderRobotList(robots);

  } catch (error) {
    console.error("Unbind error:", error);
    alert("Failed to unlink robot.");
  }
}

// --- List Logic ---

function renderRobotList(robots: RobotInfo[]) {
  const container = document.getElementById('robot-list-container');
  if (!container) return;
  container.innerHTML = '';

  if (robots.length === 0) {
    container.innerHTML = '<div style="padding:20px; color:#aaa">No robots found. You must first connect in LAN mode and select Bind from the run menu.</div>';
    return;
  }

  robots.forEach(bot => {
    const el = document.createElement('div');
    el.className = 'robot-list-item';
    
    // Create inner structure manually to bind events cleanly
    const infoDiv = document.createElement('div');
    infoDiv.style.flexGrow = '1';
    infoDiv.innerHTML = `
        <div class="robot-name">${bot.nickname || 'Unnamed Robot'}</div>
        <div class="robot-id">${bot.robotid}</div>
    `;
    
    const statusDiv = document.createElement('div');
    statusDiv.className = `status-badge ${bot.online ? 'status-online' : ''}`;
    statusDiv.textContent = bot.online ? 'ONLINE' : 'OFFLINE';

    // Unbind button with SVG icon (Broken Link)
    const unbindBtn = document.createElement('button');
    unbindBtn.className = 'btn-unbind';
    unbindBtn.title = 'Unlink Robot';
    unbindBtn.innerHTML = `
      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
        <path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"></path>
        <path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"></path>
        <line x1="14" y1="11" x2="10" y2="13" stroke="currentColor" stroke-width="2" stroke-dasharray="2"></line> <!-- Simulating broken link with dash -->
      </svg>
    `;
    
    unbindBtn.onclick = (e) => handleUnbindClick(e, bot.robotid);

    el.appendChild(infoDiv);
    el.appendChild(statusDiv);
    el.appendChild(unbindBtn);

    el.onclick = () => {
      currentRobotId = bot.robotid;
      updateRobotIdUI(currentRobotId);
      // Update URL without reload
      const newUrl = new URL(window.location.href);
      newUrl.searchParams.set('robotid', currentRobotId);
      window.history.pushState({}, '', newUrl);
      
      startCloudFlow(currentRobotId);
    };
    container.appendChild(el);
  });
}

function updateRobotIdUI(id: string) {
  const el = document.getElementById('ui-robot-id');
  if (el) el.textContent = id;
}

// --- WebSocket Logic ---

function disconnect() {
  if (socket) {
    // Disable the onclose handler so it doesn't try to reconnect
    socket.onclose = null;
    socket.close();
  }
  updateOnlineStatus(false);
  
  // Reset modes
  isLanMode = false;
  isSimMode = false;
  updateRobotIdUI("Unknown");
  setUrlParam(null);
}

function connect(wsUrl: string) {
  if (socket) {
    socket.onclose = null;
    socket.close();
  }
  socket = new WebSocket(wsUrl);
  socket.binaryType = 'arraybuffer';
  socket.onopen = () => {
    if (isLanMode || isSimMode) updateOnlineStatus(true);
  };

  socket.onmessage = (event: MessageEvent) => {
    try {
      const data = new Uint8Array(event.data as ArrayBuffer);
      const batch = nf.telemetry.TelemetryBatchUpdate.decode(data);

      // Capture ID from telemetry stream if available
      if (batch.robotId && batch.robotId !== detectedRobotId) {
        detectedRobotId = batch.robotId;
        console.log("Telemetry from Robot ID:", detectedRobotId);
        if (isLanMode) {
          updateRobotIdUI(detectedRobotId);
        }
        refreshRunMenuAuth();
      }

      for (const update of batch.updates) {
        if (update.newAnchorPoses) handleNewAnchorPoses(update.newAnchorPoses);
        else if (update.posEstimate) handlePosEstimate(update.posEstimate);
        else if (update.posFactorsDebug) handlePosFactorsDebug(update.posFactorsDebug);
        else if (update.lastCommandedVel) handleLastCommandedVel(update.lastCommandedVel);
        else if (update.componentConnStatus) handleComponentConnStatus(update.componentConnStatus);
        else if (update.targetList) handleTargetList(update.targetList);
        else if (update.gantrySightings) sightingsManager.handleSightings(update.gantrySightings);
        else if (update.popMessage) showPopup(update.popMessage);
        else if (update.namedPosition) handleNamedPosition(update.namedPosition);
        else if (update.zones) zoneEditor.setZones(update.zones.zones ?? []);
        else if (update.videoReady) handleVideoReady(update.videoReady);
        else if (update.uplinkStatus) handleUplinkStatus(update.uplinkStatus);
        else if (update.driverSlotStatus) handleDriverSlotStatus(update.driverSlotStatus);
        else if (update.gripSensors) handleGripSensors(update.gripSensors);
        else if (update.gripCamPreditions) gripperVideo.setGripperPredictions(update.gripCamPreditions);
        else if (update.operationProgress) handleOperationProgress(update.operationProgress);
        else if (update.swingCancellationState) handleSwingCancellationState(update.swingCancellationState);
        else if (update.tensionRegulationState) handleTensionRegulationState(update.tensionRegulationState);
        else if (update.torqueState) handleTorqueState(update.torqueState);
        else if (update.parkingState) handleParkingState(update.parkingState);
        else if (update.motionTaskStatus) handleMotionTaskStatus(update.motionTaskStatus);
        else if (update.autoTargetingState) handleAutoTargetingState(update.autoTargetingState);
        else if (update.taskStatus) handleTaskStatus(update.taskStatus);
        else if (update.visibilityStates) handleVisibilityStates(update.visibilityStates);
        else if (update.logs) handleLogs(update.logs);
        else if (update.episodeControl) handleEpisodeControl(update.episodeControl);
      }
    } catch (err) {
      console.error("Decode error:", err);
    }
  };

  socket.onclose = (event) => {
    // Closing the socket gives up the slot or place in line, so the last status is stale
    // from here. Clearing it also takes the queue banner down over the reconnect.
    driverSlot = null;
    updateQueueBanner();

    if (event.code === 1008) {
      console.error("Access revoked. Closing video connections.");
      firstOverheadVideo.setOffline();
      secondOverheadVideo.setOffline();
      gripperVideo.setOffline();
      floorProjection.setOffline();
    } else {
      console.warn("Disconnected. Retrying in 2s...");
      updateOnlineStatus(false);
      setTimeout(() => connect(wsUrl), 2000);
    }
  };
  
  socket.onerror = (err) => {
    console.error("WebSocket Error:", err);
  };
}

function handleEpisodeControl(data: nf.common.IEpisodeControl) {
  if (data.status) {
    const status = data.status;
    isLeRobotStarting = false; // Once we get a status update, we are no longer in the "Starting..." phase
    const oldState = leRobotState;
    isLeRobotSessionActive = (
      status.status !== nf.common.LerobotStatus.LEROBOTSTATUS_REC_ALL_COMPLETE
      && status.status !== nf.common.LerobotStatus.LEROBOTSTATUS_EVAL_ALL_COMPLETE
      && status.status !== nf.common.LerobotStatus.LEROBOTSTATUS_ERROR
      && status.status !== nf.common.LerobotStatus.LEROBOTSTATUS_NA
      && status.status !== null
      );
    leRobotState = status.status ?? nf.common.LerobotStatus.LEROBOTSTATUS_NA;
    numEpisodesRecorded = status.sessionEpNumber ?? 0;
    if (status.datasetEpCount) datasetEpCount = status.datasetEpCount;
    if (status.datasetRepoId) {
      hfRepoId = status.datasetRepoId;
      const datasetInput = document.getElementById('lerobot-input-dataset-name') as HTMLInputElement | null;
      if (datasetInput) datasetInput.value = hfRepoId;
    }
    if (status.policyRepoId) {
      policyRepoId = status.policyRepoId;
      const policyInput = document.getElementById('lerobot-input-policy') as HTMLInputElement | null;
      if (policyInput) policyInput.value = policyRepoId;
    }
    episodesUntilCheckpoint = status.episodesUntilCheckpoint ?? null;
    lerobotError = status.error ?? null;

    // Errors also render in the LeRobot panel, which is usually closed while the operator
    // watches the feeds, so anything that ruins the recording has to interrupt. Only on a
    // change, so a repeating status doesn't reopen it.
    if (lerobotError !== poppedLerobotError) {
      poppedLerobotError = lerobotError;
      if (lerobotError) {
        showPopup({ message: lerobotError });
        // Tracebacks arrive here too; speak only the headline.
        // Say(lerobotError.split('\n')[0].slice(0, 150));
      }
    }

    if (leRobotState === nf.common.LerobotStatus.LEROBOTSTATUS_RECORDING) {
      Say(`Starting episode ${numEpisodesRecorded}`);
    } else if (leRobotState === nf.common.LerobotStatus.LEROBOTSTATUS_REC_READY) {
      Say(`Ready`);
    } else if (leRobotState === nf.common.LerobotStatus.LEROBOTSTATUS_REC_CHECKPOINT) {
      Say(`Checkpoint uploading, please wait`);
    } else if (leRobotState === nf.common.LerobotStatus.LEROBOTSTATUS_REC_PROCESSING && sentFinalizeCommand) {
      Say(`Recording Ended, Processing video`);
    } else if (leRobotState === nf.common.LerobotStatus.LEROBOTSTATUS_REC_ALL_COMPLETE) {
      Say(`Complete`);
    } else if (leRobotState === nf.common.LerobotStatus.LEROBOTSTATUS_REC_EP_ABANDONED) {
      Say(`Abandoned Episode`);
    }

    // Handle timer reset/start logic
    const becameActive = (leRobotState === nf.common.LerobotStatus.LEROBOTSTATUS_RECORDING || leRobotState === nf.common.LerobotStatus.LEROBOTSTATUS_EVAL_ACTIVE);
    const wasActive = (oldState === nf.common.LerobotStatus.LEROBOTSTATUS_RECORDING || oldState === nf.common.LerobotStatus.LEROBOTSTATUS_EVAL_ACTIVE);
    
    if (becameActive && !wasActive) {
      episodeStartTime = Date.now();
    } else if (!becameActive) {
      episodeStartTime = null;
    }

    updateLeRobotUI();
  }
}

// Operation names that have reached 100% completion at least once this session.
const completedOperations: Record<string, boolean> = {};

/** True if the named operation has ever reached 100% completion this session. */
export function hasOperationCompleted(name: string): boolean {
  return completedOperations[name] === true;
}

function handleOperationProgress(data: nf.telemetry.IOperationProgress) {
  let percentComplete = (data.percentComplete ?? 0);

  const container = document.getElementById('op-progress-container');
  const nameEl = document.getElementById('op-name');
  const actionEl = document.getElementById('op-action');
  const fillEl = document.getElementById('op-bar-fill');

  // Track if we are inside the 'Full Calibration' operation to manage monkey emoji visibility
  if (data.name?.toLowerCase().includes('alibration')) {
    isFullCalibrationActive = percentComplete < 100;
    if (percentComplete < 0.1) {
      anchorsSeeingOriginCard = [];
    }
  } else if (percentComplete >= 100) {
    isFullCalibrationActive = false;
  }
  updateFloatingLabelsText();

  if (!container || !nameEl || !actionEl || !fillEl) return;

  // 100% Logic
  if (percentComplete >= 100) {
    if (data.name) completedOperations[data.name] = true;
    container.classList.add('hidden');
    // Background work the user never asked for finishes quietly.
    if (!data.suppressCompletionPopup) {
      // Use data.name and data.currentAction for the popup
      showPopup({ message: `${data.name ?? 'Operation'} \n${data.currentAction ?? ''}` });
    }
    return;
  }

  // Show and Update
  container.classList.remove('hidden');
  nameEl.textContent = data.name ?? 'Operation';
  actionEl.textContent = data.currentAction ?? '';
  fillEl.style.width = `${Math.max(0, Math.min(100, percentComplete))}%`;
}

// Start the app
initApp();

function sendGamepad() {
  const items = gamepad.checkInputsAndCreateControlItems(leRobotState);
  if (items.length > 0) {
    sendControl(items);
  }
}

// --- Floating Labels Updater ---
function handleVisibilityStates(data: nf.telemetry.IVisibilityStates) {
  anchorsSeeingOriginCard = data.anchorsSeeingOriginCard || [];
  updateFloatingLabelsText();
}

function updateFloatingLabelsText() {
  for (let i = 0; i < corners.length; i++) {
    const labelEl = document.getElementById(`label-anchor-${i}`);
    if (labelEl) {
      if (corners[i] instanceof Eyelet) {
        labelEl.textContent = `Eyelet ${i}`;
      } else {
        if (isFullCalibrationActive && !anchorsSeeingOriginCard.includes(i)) {
          labelEl.textContent = `Anchor ${i} 🙈`;
        } else {
          labelEl.textContent = `Anchor ${i}`;
        }
      }
    }
  }
}

const down15cm = new THREE.Vector3(0, -0.15, 0);

// Floating labels of the generic named position markers, created as they first appear
const namedPositionLabels = new Map<string, HTMLElement>();

function updateFloatingLabels() {
  const halfWidth = window.innerWidth / 2;
  const halfHeight = window.innerHeight / 2;
  const pos = new THREE.Vector3();

    // Anchors and Eyelets
  for (let i = 0; i < corners.length; i++) {
    const corner = corners[i];
    const labelEl = document.getElementById(`label-anchor-${i}`);

    if (corner.grommet_pos && labelEl) {
      pos.copy(corner.grommet_pos);

            // Project 3D position to 2D screen coordinates
      pos.project(camera);

            // Hide label if corner is behind the camera
      if (pos.z > 1) {
        labelEl.classList.add('hidden');
        continue;
      }

      labelEl.classList.remove('hidden');

            // Convert to CSS coordinates
      const x = (pos.x * halfWidth) + halfWidth;
      const y = -(pos.y * halfHeight) + halfHeight;

            // Subtracting 100% and 10px from Y puts the div's bottom-left corner on the
            // anchor position, hovering just above it.
      labelEl.style.transform = `translate(${x}px, calc(${y}px - 100% - 10px))`;
    }
  }

    // Named positions shown as generic markers, labeled just above their rings
  const container = document.getElementById('floating-labels-container');
  const shown = new Set<string>();
  const markerLabels: [string, string, THREE.Vector3][] = [];
  for (const [name, markerPos] of room.genericMarkerLabels()) markerLabels.push([name, name, markerPos]);
  // zone names share the map under their own keys so a zone and a marker may have the same name
  for (const [name, zonePos] of zoneOverlay.labels()) markerLabels.push([`zone:${name}`, name, zonePos]);
  for (const [key, name, markerPos] of markerLabels) {
    let labelEl = namedPositionLabels.get(key);
    if (!labelEl && container) {
      labelEl = document.createElement('div');
      labelEl.className = 'floating-label hidden';
      labelEl.textContent = name;
      container.appendChild(labelEl);
      namedPositionLabels.set(key, labelEl);
    }
    if (!labelEl) continue;
    pos.copy(markerPos);
    pos.y += 0.1;
    pos.project(camera);
    if (pos.z > 1) continue;
    shown.add(key);
    labelEl.classList.remove('hidden');
    const x = (pos.x * halfWidth) + halfWidth;
    const y = -(pos.y * halfHeight) + halfHeight;
    // bottom center of the label on the point
    labelEl.style.transform = `translate(calc(${x}px - 50%), calc(${y}px - 100%))`;
  }
  for (const [name, labelEl] of namedPositionLabels) {
    if (!shown.has(name)) labelEl.classList.add('hidden');
  }

    // Gripper
  const gripperLabelEl = document.getElementById('label-gripper-force');
  const dockFeed = gripGaugeDocked() ? document.getElementById('gripper') : null;
  if (gripperLabelEl && (dockFeed || gripper.grommet_pos)) {
    gripperLabelEl.classList.remove('hidden');
    gripperLabelEl.classList.toggle('floating-gauge-docked', !!dockFeed);
    if (dockFeed) {
      // Centered in the strip left free under the expanded gripper feed.
      const r = dockFeed.getBoundingClientRect();
      gripperLabelEl.style.transform = `translate(calc(${r.left + r.width / 2}px - 50%), calc(${r.bottom + GRIP_GAUGE_STRIP_PX / 2}px - 50%))`;
    } else {
      pos.copy(gripper.grommet_pos!);
      pos.add(down15cm);
      pos.project(camera);
      const x = (pos.x * halfWidth) + halfWidth;
      const y = -(pos.y * halfHeight) + halfHeight;
      // Positioned centered below the gripper so it's near the fingers.
      gripperLabelEl.style.transform = `translate(${x - 25}px, ${y}px)`;
    }
    const fillEl = document.getElementById('gripper-force-fill');
    const targetEl = document.getElementById('gripper-force-target');

    if (fillEl) {
      fillEl.style.width = `${Math.max(0, Math.min(100, currentGripperPressure * 100))}%`;
    }

    if (targetEl) {
      if (currentGripperTargetForce !== null) {
        targetEl.classList.remove('hidden');
        targetEl.style.left = `${Math.max(0, Math.min(100, currentGripperTargetForce * 100))}%`;
      } else {
        targetEl.classList.add('hidden');
      }
    }
  }
}

function updateLerobotEpisodeTimer() {
  const timerEl = document.getElementById('lerobot-timer');
  if (episodeStartTime !== null && timerEl) {
    const elapsed = (Date.now() - episodeStartTime) / 1000;
    timerEl.textContent = elapsed.toFixed(1) + 's';
    timerEl.classList.remove('hidden');
  } else if (timerEl) {
    timerEl.classList.add('hidden');
  }
}

// --- Render Loop ---
function animate() {
  requestAnimationFrame(animate);
  controls.update();
  sightingsManager.update();
  laserReadings.update();
  floorProjection.update();
  for (const helper of cameraHelpers) helper?.update();
  updateLerobotEpisodeTimer();
  composer.render();
  sendGamepad();
  updateFloatingLabels();
}

animate();

// Resize Handler
window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
  composer.setSize(window.innerWidth, window.innerHeight);
  gtaoPass.setSize(window.innerWidth, window.innerHeight);
  outlinePass.setSize(window.innerWidth, window.innerHeight);
  layoutExpandedFeed();
});

//  ===== telemetry update handlers =====

// Reposition the anchors and eyelets. Corners are always
// [ArpAnchor, ArpAnchor, Eyelet, Eyelet]s
function handleNewAnchorPoses(data: nf.telemetry.IAnchorPoses) {
  if (wallCables.length === 0) {
    wallCables.push(new Cable(scene));
    wallCables.push(new Cable(scene));
    applyCableColors();
  }
  // Only a message that actually carries tilts may replace them: an omitted repeated field
  // decodes as an empty array, and letting that through erases what setup telemetry sent.
  if ((data as any).tilt?.length) {
    lastTiltAngles = (data as any).tilt;
    for (let i = 0; i < 2 && i < lastTiltAngles.length; i++) {
      const camera = (corners[i] as ArpAnchor).camera;
      if (camera) {
        applyAnchorCamTilt(i, camera, lastTiltAngles[i]);
      }
    }
  }
  // Optional on the wire precisely so this test works: an absent pole reads as
  // UNSPECIFIED, which is a pole type, and would otherwise overwrite the real one.
  if (data.poleType != null) {
    lastPoleType = data.poleType;
    applyParkingPoleGate();
  }
  // Only setup telemetry carries the host version; the other messages of this type leave it out.
  if (data.hostVersion != null) {
    setHostVersion(data.hostVersion);
    applyFullCalVersionGates();
  }
  if (data.swingLatency) {
    const slider = document.getElementById('swing-latency-slider') as HTMLInputElement | null;
    const valueDisplay = document.getElementById('swing-latency-value');
    let val = data.swingLatency.toFixed(2);
    slider!.value = val;
    valueDisplay!.textContent = val + 's';
  }

  // An omitted `calibrated` still decodes as the enum's zero value, so only a message
  // carrying a real status may move the readiness gates: a partial update would otherwise
  // read as a robot that lost its calibration, leaving the controls it gates dead.
  if (data.calibrated != null && data.calibrated !== nf.common.CalibratedStatus.CALIBRATEDSTATUS_UNSET) {
    lastCalibratedStatus = data.calibrated;
  }

  updateComponentStatusUI();

  if (data.poses && data.poses.length >= 2) {
    (corners[0] as ArpAnchor).setPose(data.poses[0]);
    (corners[1] as ArpAnchor).setPose(data.poses[1]);
  }
  if (data.eyelets && data.eyelets.length >= 2) {
    (corners[2] as Eyelet).setPosition(data.eyelets[0]);
    (corners[3] as Eyelet).setPosition(data.eyelets[1]);
  }

    // Update wall cables (0 routes to 3, 1 routes to 2)
  Promise.all([corners[0].ready, corners[2].ready]).then(() => {
    wallCables[0].update((corners[0] as ArpAnchor).extra_grommet_pos, corners[2].grommet_pos, 0.0);
    const cam0 = (corners[0] as ArpAnchor).camera!;
    firstOverheadVideo.setVirtualCamera(cam0);
    attachCameraHelper(0, cam0);
  });
  Promise.all([corners[1].ready, corners[3].ready]).then(() => {
    wallCables[1].update((corners[1] as ArpAnchor).extra_grommet_pos, corners[3].grommet_pos, 0.0);
    const cam1 = (corners[1] as ArpAnchor).camera!;
    secondOverheadVideo.setVirtualCamera(cam1);
    attachCameraHelper(1, cam1);
  });

  updateFloatingLabelsText();

  // redraw cables
  cables.forEach((cable, i) => {
    cable.update(corners[i].grommet_pos, gantry.position, 0.0);
  });
}

function handlePosEstimate(data: nf.telemetry.IPositionEstimate) {
  if (data.gantryPosition) {
    gantry.setPosition(data.gantryPosition);
    // redraw cables
    cables.forEach((cable, i) => {
      cable.update(corners[i].grommet_pos, gantry.position, data.slack![i] ? 0.2 : 0.0);
    });
    // Inform input controller so it can calculate input orbits
    gamepad.setRobotPosition(data.gantryPosition.x!, data.gantryPosition.y!);
    [firstOverheadVideo, secondOverheadVideo, gripperVideo].forEach(f => f.setGantryPosition(data.gantryPosition!));
  }

  if (data.gripperPose) {
    // Draw velocity indicator
    gripper.setPose(data.gripperPose);
  }

  // Weight the line tensions hold beyond the nominal hanging weight.
  const anomaly = data.verticalForceAnomalyKg ?? null;
  const anomalyValueEl = document.getElementById('force-anomaly-value');
  if (anomalyValueEl) {
    anomalyValueEl.textContent = anomaly === null ? '--'
      : `${anomaly > 0 ? '+' : ''}${anomaly.toFixed(2)} kg`;
  }
}

function handlePosFactorsDebug(data: nf.telemetry.IPositionFactors) {
  if (data.visualPos) {
    gantryVisualCube.position.set(data.visualPos.x!, data.visualPos.z!, -data.visualPos.y!);
  }
  if (data.hangingPos) {
    gantryHangCube.position.set(data.hangingPos.x!, data.hangingPos.z!, -data.hangingPos.y!);
  }
}

function handleLastCommandedVel(data: nf.telemetry.ICommandedVelocity) {
  if (data.velocity) {
    // Draw commanded velocity indicator
    gantry.setVelocity(data.velocity);
  }
}

// The running motion task, or Idle. A completion keeps the name of what ended and how,
// on the line below, so a task that finished or failed while nobody was watching still says so.
function handleMotionTaskStatus(data: nf.telemetry.IMotionTaskStatus) {
  const nameEl = document.getElementById('maneuver-name');
  const lastEl = document.getElementById('maneuver-last');
  if (!nameEl || !lastEl) return;
  if (data.running) {
    nameEl.textContent = data.name || 'Running';
    nameEl.classList.add('maneuver-running');
  } else {
    nameEl.textContent = 'Idle';
    nameEl.classList.remove('maneuver-running');
    if (data.name) lastEl.textContent = `Last: ${data.name} (${data.outcome || 'finished'})`;
  }
}

// Track state of all components since updates arrive one by one
interface ComponentState {
  name: string;
  type: 'Anchor' | 'Gripper';
  status: number;
  ip: string;
  errorMessage?: string;
  temp?: number;
  motorTorque?: nf.telemetry.MotorTorque;
}
const componentStates = new Map<string, ComponentState>();

export function isFullyConnected(): boolean {
  if (OVERRIDE_READINESS_GATES) return true;
  const expectedAnchors = 2;
  let anchorConnected = 0;
  let gripperConnected = 0;

  componentStates.forEach(comp => {
    const connected = comp.status === nf.telemetry.ConnStatus.CONNSTATUS_CONNECTED;
    if (comp.type === 'Anchor' && connected) anchorConnected++;
    if (comp.type === 'Gripper' && connected) gripperConnected++;
  });

  return anchorConnected >= expectedAnchors && gripperConnected >= 1;
}

export function isFullyCalibrated(): boolean {
  if (OVERRIDE_READINESS_GATES) return true;
  return lastCalibratedStatus === nf.common.CalibratedStatus.CALIBRATEDSTATUS_FULLY_CALIBRATED;
}

function updateComponentStatusUI() {
  updateSwingToggleAvailability();

  let anchorCount = 2;
  let anchorConnected = 0;
  let gripperCount = 1;
  let gripperConnected = 0;

  componentStates.forEach(comp => {
    const isConnected = comp.status === nf.telemetry.ConnStatus.CONNSTATUS_CONNECTED;
    
    if (comp.type === 'Anchor') {
      if (isConnected) anchorConnected++;
    } else if (comp.type === 'Gripper') {
      if (isConnected) gripperConnected++;
    }
  });

  const btnText = document.getElementById('component-status-text');
  if (btnText) {
    btnText.textContent = `Anchors (${anchorConnected}/${anchorCount}) Gripper (${gripperConnected}/${gripperCount})`;
  }

  const menu = document.getElementById('component-menu');
  if (menu) {
    menu.innerHTML = '';
    
    const sortedKeys = Array.from(componentStates.keys()).sort();

    if (sortedKeys.length === 0) {
      menu.innerHTML = '<div class="menu-item disabled">Waiting for telemetry...</div>';
      return;
    }

    sortedKeys.forEach(key => {
      const comp = componentStates.get(key)!;
      const row = document.createElement('div');
      row.className = 'comp-row';

      const isConnected = comp.status === nf.telemetry.ConnStatus.CONNSTATUS_CONNECTED;
      const statusClass = isConnected ? 'comp-status-good' : 'comp-status-bad';
      const statusText = isConnected ? 'Connected' : 'Disconnected';
      const ip = comp.ip || 'Unknown IP';
      
      row.innerHTML = `
        <div class="comp-header">
          <span>${comp.name}</span>
          <span class="${statusClass}">${statusText}</span>
        </div>
        <div class="comp-details">
          <span class="cd-ip-copyable" title="Copy IP address"><span class="comp-ip-text">${ip}</span><svg class="copy-icon" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" fill="currentColor"><path d="M4 2a2 2 0 0 1 2-2h6a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V2zm2-1a1 1 0 0 0-1 1v9a1 1 0 0 0 1 1h6a1 1 0 0 0 1-1V2a1 1 0 0 0-1-1H6z"/><path d="M2 5a1 1 0 0 0-1 1v9a1 1 0 0 0 1 1h6a1 1 0 0 0 1-1v-1H8v1H2V6h1V5H2z"/></svg></span>
          <span></span>
        </div>
      `;
      const ipEl = row.querySelector<HTMLElement>('.cd-ip-copyable');
      ipEl?.addEventListener('click', (e) => {
        e.stopPropagation();
        const text = ipEl.querySelector('.comp-ip-text')?.textContent ?? '';
        if (!text || text === 'Unknown IP') return;
        navigator.clipboard.writeText(text).then(() => {
          const icon = ipEl.querySelector<SVGElement>('.copy-icon');
          if (!icon) return;
          icon.classList.add('copied');
          setTimeout(() => icon.classList.remove('copied'), 1500);
        });
      });
      menu.appendChild(row);
    });
  }
}

function handleComponentConnStatus(data: nf.telemetry.IComponentConnStatus) {
  let name = "Unknown";
  let type: 'Anchor' | 'Gripper' = 'Anchor';

  if (data.isGripper) {
    type = 'Gripper';
    name = "Arpeggio Gripper";
  } else {
    type = 'Anchor';
    name = `Anchor ${data.anchorNum}`;
  }

  componentStates.set(name, {
    name: name,
    type: type,
    status: data.websocketStatus ?? nf.telemetry.ConnStatus.CONNSTATUS_NOT_DETECTED,
    ip: data.ipAddress ?? "",
    errorMessage: data.errorMessage ?? undefined,
    temp: data.temp ?? undefined,
    motorTorque: data.motorEnabled ?? undefined,
  });

  updateComponentStatusUI();

  // Keeps an open detail panel live. Matched on identity, not on the name string: a panel
  // opened before this component first reported still holds the placeholder name.
  const isForOpenPanel = data.isGripper
    ? activeComponentData?.type === 'Gripper'
    : activeComponentData?.type === 'Anchor' && activeComponentData.index === data.anchorNum;
  if (isForOpenPanel) refreshComponentPanel();
}

function handleTargetList(data: nf.telemetry.ITargetList) {
  const targets = data.targets ?? [];

  // show the targets in every video feed
  overheadVideofeeds.forEach(feed => {feed.updateList(data)});
  targetListManager.updateList(targets);
  // and as rings over the orthographic floor projection in the 3D view
  floorProjection.updateTargets(targets);
}

function hidePopup() {
  document.getElementById('popup-overlay')?.classList.add('hidden');
}

// Fill the popup's button row. An empty list of labels means a single "OK".
// onClick gets the index of the button that was clicked.
function setPopupButtons(labels: string[], onClick: (index: number) => void) {
  const container = document.getElementById('popup-buttons');
  if (!container) return;
  container.replaceChildren();
  (labels.length ? labels : ['OK']).forEach((label, index) => {
    const btn = document.createElement('button');
    btn.textContent = label;
    btn.addEventListener('click', () => onClick(index));
    container.appendChild(btn);
  });
}

// Show a popup whose message and buttons are already set. A single button is an
// acknowledgment, so it takes focus and Enter dismisses; focus after unhiding, since a
// display:none element cannot take it. A popup offering a real choice gets no default.
function revealPopup(overlay: HTMLElement) {
  overlay.classList.remove('hidden');
  const buttons = overlay.querySelectorAll<HTMLButtonElement>('#popup-buttons button');
  if (buttons.length === 1) buttons[0].focus();
}

function showPopup(data: nf.telemetry.IPopup) {
  const overlay = document.getElementById('popup-overlay');
  const msgEl = document.getElementById('popup-message');

  if (overlay && msgEl && data.message) {
    // handleGetTicket restyles this element for the ticket blob; undo that so a
    // later popup isn't rendered in tiny monospace with words broken mid-letter.
    msgEl.style.wordBreak = '';
    msgEl.style.fontFamily = '';
    msgEl.style.fontSize = '';
    msgEl.textContent = data.message;
    // Whoever sent a popup with an id is waiting on a PopupAck to know which
    // button the user picked.
    const id = data.id;
    setPopupButtons(data.buttons ?? [], (index) => {
      hidePopup();
      if (id != null) {
        sendControl([nf.control.ControlItem.create({
          popupAck: {id: id, button: index}
        })]);
      }
    });
    revealPopup(overlay);
  }
}

function handleNamedPosition(data: nf.telemetry.INamedObjectPosition) {
  if (!data.name) return;
  // the point the gripper orbits under gamepad control comes from one of these: the
  // 'gamepad' apriltag, or the 'person' the robot's person detector reports

  gamepad.setNamedPosition(data.name, data.position ?? null);
  if (DynamicRoom.hasProp(data.name)) {
    if (data.position) room.setNamedObjectPosition(data.name, data.position);
  } else {
    room.setGenericMarker(data.name, data.position ?? null);
  }
}

// --- Target route source/destination pickers ---

const TARGET_ROUTE_SOURCE_OPTIONS = ['All targets', 'User targets', 'Toybox', 'Hamper', 'Trash', 'Gamepad', 'Origin'];
// "All targets" and "User targets" describe groups of targets, not a single named location — only valid as a source.
const TARGET_ROUTE_DESTINATION_OPTIONS = ["Stringman's choice", 'Toybox', 'Hamper', 'Trash', 'Gamepad', 'Origin', 'Drop position'];

const ROUTE_POINT_BY_LABEL: Record<string, nf.common.RoutePoint> = {
  'All targets': nf.common.RoutePoint.ROUTEPOINT_ALL_TARGETS,
  'User targets': nf.common.RoutePoint.ROUTEPOINT_USER_TARGETS,
  'Toybox': nf.common.RoutePoint.ROUTEPOINT_TOYBOX,
  'Hamper': nf.common.RoutePoint.ROUTEPOINT_HAMPER,
  'Trash': nf.common.RoutePoint.ROUTEPOINT_TRASH,
  'Gamepad': nf.common.RoutePoint.ROUTEPOINT_GAMEPAD,
  'Origin': nf.common.RoutePoint.ROUTEPOINT_ORIGIN,
  // Set from the run menu rather than picked here, but it needs a label like any other
  'Drop position': nf.common.RoutePoint.ROUTEPOINT_DROP_POSITION,
  // Wherever the drop point model says the item in the gripper belongs
  "Stringman's choice": nf.common.RoutePoint.ROUTEPOINT_PREDICTED_DROP,
};

const ROUTE_POINT_LABELS: Record<number, string> = Object.fromEntries(
  Object.entries(ROUTE_POINT_BY_LABEL).map(([label, point]) => [point, label])
);

function initTargetRoutePicker(btnId: string, menuId: string, options: string[], onChange: (value: string) => void) {
  const btn = document.getElementById(btnId);
  const label = btn?.querySelector('.route-select-label');
  const menu = document.getElementById(menuId);
  if (!btn || !label || !menu) return;

  for (const option of options) {
    const item = document.createElement('div');
    item.className = 'menu-item';
    item.textContent = option;
    item.addEventListener('click', (e) => {
      e.stopPropagation();
      menu.classList.remove('show');
      onChange(option);
    });
    menu.appendChild(item);
  }

  btn.addEventListener('click', (e) => {
    e.stopPropagation();
    menu.classList.toggle('show');
  });

  document.addEventListener('click', () => menu.classList.remove('show'));
}

function initTargetRoutePickers() {
  initTargetRoutePicker('route-source-btn', 'route-source-menu', TARGET_ROUTE_SOURCE_OPTIONS, (value) => {
    sendControl([nf.control.ControlItem.create({
      setPoint: { routeSource: ROUTE_POINT_BY_LABEL[value] }
    })]);
  });
  initTargetRoutePicker('route-destination-btn', 'route-destination-menu', TARGET_ROUTE_DESTINATION_OPTIONS, (value) => {
    sendControl([nf.control.ControlItem.create({
      setPoint: { routeDestination: ROUTE_POINT_BY_LABEL[value] }
    })]);
  });
}
initTargetRoutePickers();

// VideoReady.feed_number identifies the stream. Not the anchor num in stringman pilot:
//   0: gripper camera
//   1: first preferred anchor camera
//   2: second preferred anchor camera
//   3: reprojected floor image (handled by floorProjection below)
async function handleVideoReady(data: nf.telemetry.IVideoReady) {
  const feedNumber = data.feedNumber!;
  // Kept so a driver-slot change can re-run this without the robot re-announcing.
  lastVideoReady.set(feedNumber, data);

  if (feedNumber === 3) {
    if (isLanMode && data.localUri) {
      floorProjection.connectLocal(data.localUri);
    } else if (data.streamPath) {
      let ticket: string | undefined;
      if (!isSimMode && currentRobotId) {
        try {
          const token = await AuthManager.getAuthToken();
          ticket = await AuthManager.apiGetStreamTicket(currentRobotId, token);
        } catch (e) {
          console.warn("Could not get a stream ticket for floor projection:", e);
        }
      }
      if (currentAccessLevel === 'spectator') {
        floorProjection.connectHLS(data.streamPath, ticket);
      } else {
        floorProjection.connectWebRTC(data.streamPath, ticket);
      }
    }
    return;
  }

  const videoManager = [gripperVideo, firstOverheadVideo, secondOverheadVideo][feedNumber];

  if (!videoManager) {
    console.warn(`handleVideoReady: no video manager for feed number ${feedNumber}, ignoring`);
    return;
  }

  if (isLanMode && data.localUri) {
    // Connect to the video streams at the local UDP address for this camera. example udp:127.0.0.1:1234
    videoManager.connectLocal(data.localUri);
  } else if (data.streamPath) {
    // Connect with WebRTC to the production server at data.streamPath
    let ticket: string | undefined;
    if (!isSimMode && currentRobotId) {
      try {
        const token = await AuthManager.getAuthToken();
        ticket = await AuthManager.apiGetStreamTicket(currentRobotId, token);
      } catch (e) {
        console.warn("Could not get a stream ticket for video auth:", e);
      }
    }
    // Spectators watch the scalable HLS remux instead of a per-viewer WebRTC feed.
    if (currentAccessLevel === 'spectator') {
      videoManager.connectHLS(data.streamPath, ticket);
    } else {
      videoManager.connectWebRTC(data.streamPath, ticket);
    }
  }

  // Assign the feed's anchor num and vitual camera for target overlay math
  if (!data.isGripper && data.anchorNum != null) {
    const anchorIndex = data.anchorNum;
    videoManager.assign(anchorIndex); // anchor num is here
    const corner = corners[anchorIndex];
    if (corner instanceof ArpAnchor) {
      // The anchor's GLTF model (and thus .camera) loads asynchronously and may
      // not be ready yet when this telemetry arrives — wait for it.
      await corner.ready;
      // Re-fetch after the await in case something else replaced this corner in the meantime.
      const loadedCorner = corners[anchorIndex];
      if (loadedCorner instanceof ArpAnchor && loadedCorner.camera) {
        const storedTilt = lastTiltAngles[anchorIndex];
        if (storedTilt != null) {
          applyAnchorCamTilt(anchorIndex, loadedCorner.camera, storedTilt);
        }
        videoManager.setVirtualCamera(loadedCorner.camera);
        attachCameraHelper(anchorIndex, loadedCorner.camera);

        // When the mouse moves on this video feed and a ray intersects the floor
        videoManager.onFloorPoint = (point) => {
          room.setReticule(point)
        };
      }
    }
  }
}

function handleUplinkStatus(data: nf.telemetry.IUplinkStatus) {
  updateOnlineStatus(data.online ?? false);
}

function handleGripSensors(data: nf.telemetry.IGripperSensors) {
  gripper.setSensorValues(data, laserReadings);
  
  if (data.pressure !== undefined && data.pressure !== null) {
    currentGripperPressure = data.pressure;
  }
  
  if (data.targetForce !== undefined && data.targetForce !== null) {
    currentGripperTargetForce = data.targetForce;
  } else {
    currentGripperTargetForce = null;
  }
}

function handleTaskStatus(data: nf.telemetry.ITaskStatus) {
  const sourceLabel = document.querySelector('#route-source-btn .route-select-label');
  if (sourceLabel && data.routeSource !== undefined && data.routeSource !== null) {
    sourceLabel.textContent = ROUTE_POINT_LABELS[data.routeSource] ?? sourceLabel.textContent;
  }

  const destinationLabel = document.querySelector('#route-destination-btn .route-select-label');
  if (destinationLabel && data.routeDestination !== undefined && data.routeDestination !== null) {
    destinationLabel.textContent = ROUTE_POINT_LABELS[data.routeDestination] ?? destinationLabel.textContent;
  }
}

/** True while swing cancellation is currently enabled on the robot. */
export function isSwingCancellationEnabled(): boolean {
  return swingCancellationEnabled;
}

export function isAutoTargetingEnabled(): boolean {
  return autoTargetEnabled;
}

function handleSwingCancellationState(data: nf.telemetry.ISwingCancellationState) {
  swingCancellationEnabled = data.enabled ?? false;
  const btn = document.getElementById('btn-swing-cancel');
  const indicator = document.getElementById('swing-cancel-indicator');

  if (btn && indicator) {
    if (swingCancellationEnabled) {
      btn.classList.add('perspective-button-selected');
      indicator.classList.remove('status-offline');
    } else {
      btn.classList.remove('perspective-button-selected');
      indicator.classList.add('status-offline');
    }
  }
}

// --- Menu state toggles (torque, tension regulation) ---
// Robot-reported on/off states, not one-shot commands, so they render as the swing
// cancellation switch: the knob shows the robot's state, a click sends the matching
// enable/disable command, and the menu stays open so the state coming back is visible.
interface MenuToggle {
  knob: HTMLElement;
  enabled: boolean;
  enableCmd: nf.control.Command;
  disableCmd: nf.control.Command;
}
const menuToggles = new Map<string, MenuToggle>();

function initMenuToggle(elementId: string, knobId: string,
                        enableCmd: nf.control.Command, disableCmd: nf.control.Command) {
  const el = document.getElementById(elementId);
  const knob = document.getElementById(knobId);
  if (!el || !knob) return;

  // Both states are on by default on the robot (see spool_dm), so start on here
  // too and let the first telemetry correct it.
  menuToggles.set(elementId, { knob, enabled: true, enableCmd, disableCmd });

  el.addEventListener('click', (e) => {
    // Keep the menu open: the document-level handler closes it on any click.
    e.stopPropagation();
    if (el.classList.contains('disabled')) return;
    const toggle = menuToggles.get(elementId)!;
    simpleCommand(toggle.enabled ? toggle.disableCmd : toggle.enableCmd);
  });
}

// Called from telemetry. The switch only ever shows robot-reported state, never
// what was just clicked, so a command the robot drops leaves the knob where it was.
function setMenuToggleState(elementId: string, enabled: boolean) {
  const toggle = menuToggles.get(elementId);
  if (!toggle) return;
  toggle.enabled = enabled;
  toggle.knob.classList.toggle('status-offline', !enabled);
}

function handleTensionRegulationState(data: nf.telemetry.ITensionRegulationState) {
  setMenuToggleState('action-toggle-tension-reg', data.enabled ?? false);
}

function handleTorqueState(data: nf.telemetry.ITorqueState) {
  torqueEnabled = data.enabled ?? false;
  setMenuToggleState('action-toggle-torque', torqueEnabled);
  applyCableColors();
}

// Parked or ready, next to the online status. Hidden until a parking location is recorded,
// and while offline, since the last report could be stale by then.
function handleParkingState(data: nf.telemetry.IParkingState) {
  const badge = document.getElementById('parking-badge');
  if (!badge) return;
  const parked = data.parked ?? false;
  badge.textContent = parked ? 'Parked' : 'Ready';
  badge.classList.toggle('parked', parked);
  badge.classList.toggle('hidden', !(data.locationRecorded ?? false));
}

function handleAutoTargetingState(data: nf.telemetry.IAutoTargetingState) {
  autoTargetEnabled = data.enabled ?? false;
  const btn = document.getElementById('btn-auto-target');
  btn?.classList.toggle('active', autoTargetEnabled);
}

// Last reported state, so callers can spot the offline->online edge. Cloud mode reports
// online on every uplinkStatus tick, so acting on `online` alone would re-send per tick.
let wasOnline = false;

// The gripper orbits the detected 'person' rather than the 'gamepad' apriltag.
let orbitPerson = false;

function updateOnlineStatus(online: boolean) {
  const cameOnline = online && !wasOnline;
  wasOnline = online;

  const statusDot = document.getElementById('status-dot-el');
  const statusText = document.getElementById('status-text');
  const runBtn = document.getElementById('run-btn');

  if (statusDot && statusText && runBtn) {
    if (online) {
      statusDot.classList.remove('status-offline');
      
      let text = 'Online';
      if (isLanMode) text = 'Online (Local)';
      if (isSimMode) text = 'Online (Sim)';
      
      statusText.textContent = text;
      runBtn.classList.remove('disabled');
    } else {
      statusDot.classList.add('status-offline');
      statusText.textContent = 'Offline';
      document.getElementById('parking-badge')?.classList.add('hidden');
      runBtn.classList.add('disabled');

      firstOverheadVideo.setOffline();
      secondOverheadVideo.setOffline();
      gripperVideo.setOffline();
      floorProjection.setOffline();

      componentStates.forEach(comp => {
        comp.status = nf.telemetry.ConnStatus.CONNSTATUS_NOT_DETECTED;
      });
      updateComponentStatusUI();
    }
  }

  // Outside the DOM guard: re-arming the robot doesn't depend on the status elements.
  if (cameOnline) resumeLogForwardingIfOpen();
  // The robot starts with its person locator off, so a reconnect has to ask again.
  if (cameOnline && orbitPerson) simpleCommand(nf.control.Command.COMMAND_ENABLE_PERSON_LOCATOR);
}

// Function called when mode changes
function onPerspectiveChanged(mode: number) {
  switch (mode) {
  case perspViewport:
    gamepad.setOrbitCenter(camera);
    break;

  case perspPerson:
    gamepad.setOrbitOperator();
    break;

  case perspTop:
    if (firstOverheadVideo.virtualCamera) {
      gamepad.setOrbitCenter(firstOverheadVideo.virtualCamera);
    }
    break;

  case perspBottom:
    if (secondOverheadVideo.virtualCamera) {
      gamepad.setOrbitCenter(secondOverheadVideo.virtualCamera);
    }
    break;

  case perspGripper:
    gamepad.setSeatOrbitMode(false);

  }
}

// Helper to handle state change and UI updates
function setPerspective(mode: number) {
    // Update state
  currentPerspective = mode;

    // Update UI classes
  const buttonIds: Record<number, string> = {
    [perspViewport]: 'btn-viewport',
    [perspPerson]: 'btn-person',
    [perspTop]: 'btn-top',
    [perspBottom]: 'btn-bottom',
    [perspGripper]: 'btn-gripper'
  };

    // Remove 'perspective-button-selected' from all buttons
  Object.values(buttonIds).forEach(id => {
    document.getElementById(id)?.classList.remove('perspective-button-selected');
  });

    // Add 'perspective-button-selected' to the active button
  const activeId = buttonIds[mode];
  document.getElementById(activeId)?.classList.add('perspective-button-selected');

  onPerspectiveChanged(mode);
}

// Initialize listeners for perspective button
function initPerspectiveControls() {
  document.getElementById('btn-viewport')?.addEventListener('click', () => setPerspective(perspViewport));
  document.getElementById('btn-person')?.addEventListener('click', () => setPerspective(perspPerson));
  document.getElementById('btn-top')?.addEventListener('click', () => setPerspective(perspTop));
  document.getElementById('btn-bottom')?.addEventListener('click', () => setPerspective(perspBottom));
  document.getElementById('btn-gripper')?.addEventListener('click', () => setPerspective(perspGripper));

  setPerspective(currentPerspective);
}

initPerspectiveControls();

// --- Mobile Shell ---
// Detects mobile (or `?mobile=1`), sets up the tab UI, locks the 3D camera,
// and hosts the simulated joystick. Safe no-op on desktop.
const mobileShell = new MobileShell({
  controls,
  camera,
  renderer,
  setPerspective,
  perspectives: { top: perspTop, bottom: perspBottom, gripper: perspGripper },
});
gamepad.touchProvider = () => mobileShell.getTouchInputState();

// Send a list of ControlItems immediately
function sendControl(items: Array<nf.control.ControlItem>) {
  // Spectators are view-only: never emit control messages. (The backend also
  // drops them, but this avoids pointless traffic and keeps the UI honest.)
  if (!canSendControl()) return;

  // Determine robot ID context
  let rId = currentRobotId ?? "unknown";
  if (isLanMode) rId = "local";
  if (isSimMode) rId = "simulated";

  const batchData = nf.control.ControlBatchUpdate.create({
    robotId: rId,
    updates: items
  });

  // protobufjs method of serialization
  const writer = nf.control.ControlBatchUpdate.encode(batchData);
  const serializedBinaryData = writer.finish();
  if (socket && socket.readyState === WebSocket.OPEN) {
    // agents ignore the error on the following line.
    socket.send(serializedBinaryData);
  }
}

// Send a single command to the robot.
function simpleCommand(cmdEnum: nf.control.Command) {
  sendControl([nf.control.ControlItem.create({
    command: {name: cmdEnum}
  })]);
}

// send a command that concerns a single component
function sendSingleComponentAction(type: string, index: number, actionEnum: nf.control.ComponentAction) {
  const isGripper = (type === 'Gripper');
  const action = nf.control.ControlItem.create({
    singleComponentAction: {
      isGripper: isGripper,
      anchorNum: isGripper ? undefined : index,
      action: actionEnum
    }
  });
  sendControl([action]);
}

overheadVideofeeds.forEach(feed => {feed.sendFn = sendControl});
targetListManager.sendFn = sendControl;

// A floor point clicked in the 3D view is already in room coordinates, so it goes straight
// to the robot; no anchor cam needs to see it. Any popup closing takes the provisional
// target down with it.
targetListManager.onPopupClosed = () => floorProjection.setProvisionalTarget(null);

targetListManager.onAddTargetAtFloorPoint = (point: THREE.Vector3) => {
  sendControl([nf.control.ControlItem.create({
    addRoomTarget: { x: point.x, y: -point.z }
  })]);
};

// One row per scheme in theme.ts, plus a row that hands the choice back to the
// browser's dark mode preference. The tick follows whatever is in effect, so a
// scheme change from anywhere (the console, the OS) shows up here.
function initThemeMenu() {
  const container = document.getElementById('theme-menu-items');
  if (!container) return;

  const rows = [{ id: null as string | null, label: 'Follow system' }, ...SCHEMES];
  rows.forEach(scheme => {
    const row = document.createElement('div');
    row.className = 'menu-item menu-item-choice';
    row.innerHTML = '<span></span><span class="menu-check">&check;</span>';
    (row.firstChild as HTMLElement).textContent = scheme.label;
    row.addEventListener('click', (e) => {
      e.stopPropagation();
      setTheme(scheme.id);
    });
    container.appendChild(row);
    onThemeChange(() => row.classList.toggle('selected', pinnedTheme() === scheme.id));
  });
  // The scheme is already applied by now, so tick the current row once up front.
  rows.forEach((scheme, i) => {
    container.children[i].classList.toggle('selected', pinnedTheme() === scheme.id);
  });
}

// --- Run menu ---
function initRunMenu() {
  const runBtn = document.getElementById('run-btn');
  const runMenu = document.getElementById('run-menu');
  const maintMenu = document.getElementById('maintenance-menu');
  const parkMenu = document.getElementById('parking-menu');
  const themeMenu = document.getElementById('theme-menu');
  const stopBtn = document.getElementById('stop-btn');

  // Every menu that can be showing. Closing "the menu" has to close whichever one is
  // up, so everything below goes through this rather than naming them one by one.
  const allMenus = [runMenu, maintMenu, parkMenu, themeMenu];
  const closeMenus = () => allMenus.forEach(m => m?.classList.remove('show'));

    // Toggle Main Menu
  if (runBtn && runMenu) {
    runBtn.addEventListener('click', (e) => {
      e.stopPropagation();
            // Close any sub-menu that is open, toggle main menu
      const wasOpen = runMenu.classList.contains('show');
      closeMenus();
      runMenu.classList.toggle('show', !wasOpen);

      // Pick and drop / auto grasp require every anchor and gripper to be connected.
      const actionsAvailable = isFullyConnected() && isFullyCalibrated();
      document.getElementById('action-pick-drop')?.classList.toggle('disabled', !actionsAvailable);
      document.getElementById('action-grasp')?.classList.toggle('disabled', !actionsAvailable);
    });
  }

    // Sub-menus. A section header in the run menu swaps it for one, and that
    // sub-menu's back item swaps it back.
  const bindSubMenu = (headerId: string, menu: HTMLElement | null, backId: string) => {
    const header = document.getElementById(headerId);
    const back = document.getElementById(backId);
    if (!header || !back || !menu || !runMenu) return;
    header.addEventListener('click', (e) => {
      e.stopPropagation();
      runMenu.classList.remove('show');
      menu.classList.add('show');
    });
    back.addEventListener('click', (e) => {
      e.stopPropagation();
      menu.classList.remove('show');
      runMenu.classList.add('show');
    });
  };

  bindSubMenu('action-parking', parkMenu, 'action-park-back');
  bindSubMenu('action-maintenance', maintMenu, 'action-maint-back');
  bindSubMenu('action-theme', themeMenu, 'action-theme-back');
  initThemeMenu();

    // Prevent input click from closing menu
  const debugInput = document.getElementById('debug-input');
  if (debugInput) {
    debugInput.addEventListener('click', (e) => e.stopPropagation());
  }

    // Debug Send Action
  const debugSendBtn = document.getElementById('action-debug-send');
  if (debugSendBtn && debugInput) {
    debugSendBtn.addEventListener('click', () => {
      const val = (debugInput as HTMLInputElement).value;
      if (val) {
        sendDebugAction(val);
        closeMenus();
      }
    });
  }

    // Close menu when clicking outside
  document.addEventListener('click', () => closeMenus());

    // Helper to bind menu items to simpleCommand
  const bindCommand = (elementId: string, cmdEnum: nf.control.Command) => {
    const el = document.getElementById(elementId);
    if (el) {
      el.addEventListener('click', () => {
        if (!el.classList.contains('disabled')) {
          simpleCommand(cmdEnum);
                    // close menu after selection
          closeMenus();
        }
      });
    }
  };

    // Bind all menu actions
  const Command = nf.control.Command;

  bindCommand('action-pick-drop',       Command.COMMAND_PICK_AND_DROP);
  // bindCommand('action-tension',        Command.COMMAND_TIGHTEN_LINES);
  document.getElementById('action-full-cal')?.addEventListener('click', () => {
    if (document.getElementById('action-full-cal')?.classList.contains('disabled')) return;
    closeMenus();
    openFullCalOverlay();
  });
  bindCommand('action-restore-swing',  Command.COMMAND_RESTORE_SWING_CANCELLATION);
  bindCommand('action-half-cal',       Command.COMMAND_HALF_CAL);
  bindCommand('action-grasp',          Command.COMMAND_GRASP);
  bindCommand('action-dataset',        Command.COMMAND_SUBMIT_TARGETS_TO_DATASET);
  bindCommand('action-update-firmware', Command.COMMAND_UPDATE_FIRMWARE);
  bindCommand('action-park',           Command.COMMAND_PARK);
  bindCommand('action-unpark',         Command.COMMAND_UNPARK);
  bindCommand('action-record-park',    Command.COMMAND_RECORD_PARK);
  bindCommand('action-record-drop',    Command.COMMAND_RECORD_DROP);
  bindCommand('action-shutdown-components', Command.COMMAND_SAFE_COMPONENT_SHUTDOWN);
  // State toggles. Both show what the robot reports (torque_state and
  // tension_regulation_state telemetry) rather than what was last clicked.
  initMenuToggle('action-toggle-torque', 'toggle-torque-indicator',
    Command.COMMAND_ENABLE_TORQUE, Command.COMMAND_DISABLE_TORQUE);
  initMenuToggle('action-toggle-tension-reg', 'toggle-tension-reg-indicator',
    Command.COMMAND_ENABLE_TENSION_REG, Command.COMMAND_DISABLE_TENSION_REG);

  // Where the point the gripper orbits under gamepad control comes from: the 'gamepad'
  // apriltag, or the 'person' the robot's person detector reports. A UI choice, so the
  // knob follows the click;
  // the robot only runs its person locator while some UI wants it.
  const orbitToggle = document.getElementById('action-toggle-orbit-person');
  const orbitKnob = document.getElementById('toggle-orbit-person-indicator');
  if (orbitToggle && orbitKnob) {
    orbitKnob.classList.toggle('status-offline', !orbitPerson);
    orbitToggle.addEventListener('click', (e) => {
      // Keep the menu open: the document-level handler closes it on any click.
      e.stopPropagation();
      if (orbitToggle.classList.contains('disabled')) return;
      orbitPerson = !orbitPerson;
      gamepad.setOrbitSource(orbitPerson ? 'person' : 'gamepad');
      simpleCommand(orbitPerson ? Command.COMMAND_ENABLE_PERSON_LOCATOR
                                : Command.COMMAND_DISABLE_PERSON_LOCATOR);
      orbitKnob.classList.toggle('status-offline', !orbitPerson);
      const orbitBtn = document.getElementById('btn-person');
      const orbitLabel = document.getElementById('btn-person-label');
      if (orbitLabel) orbitLabel.textContent = orbitPerson ? 'Orbit Me' : 'Orbit Tag';
      if (orbitBtn) orbitBtn.title = orbitPerson
          ? 'Control orbits you, located by the robot in its anchor cameras.'
          : 'Control orbits the gamepad tag position in the room.';
      if (orbitPerson) setPerspective(perspPerson);
    });
  }

  // View setting like the props toggle below: named positions with no prop of their
  // own (parking spot, drop position, basket fixes...), other than the person.
  const namedToggle = document.getElementById('action-toggle-named-positions');
  const namedKnob = document.getElementById('toggle-named-positions-indicator');
  if (namedToggle && namedKnob) {
    namedToggle.addEventListener('click', (e) => {
      e.stopPropagation();
      const visible = !room.getOtherMarkersVisible();
      room.setOtherMarkersVisible(visible);
      namedKnob.classList.toggle('status-offline', !visible);
    });
  }

  // Purely a view setting, so it isn't an initMenuToggle: there is no robot state
  // to wait for and the knob follows the click directly.
  const propsToggle = document.getElementById('action-toggle-props');
  const propsKnob = document.getElementById('toggle-props-indicator');
  if (propsToggle && propsKnob) {
    propsToggle.addEventListener('click', (e) => {
      // Keep the menu open: the document-level handler closes it on any click.
      e.stopPropagation();
      const visible = !room.getPropsVisible();
      room.setPropsVisible(visible);
      propsKnob.classList.toggle('status-offline', !visible);
    });
  }

  document.getElementById('action-toggle-edit-zones')?.addEventListener('click', (e) => {
    // Keep the menu open: the document-level handler closes it on any click.
    e.stopPropagation();
    if (!canSendControl()) return; // spectators can't save an edit
    zoneEditor.setActive(!zoneEditor.active);
  });

  document.getElementById('action-get-ticket')?.addEventListener('click', () => {
    closeMenus();
    handleGetTicket();
  });


  // Log panel toggle (from the Calibration & Maintenance menu)
  document.getElementById('action-toggle-logs')?.addEventListener('click', () => {
    closeMenus();
    toggleLogPanel();
  });
  document.getElementById('log-panel-close')?.addEventListener('click', () => {
    hideLogPanel();
  });

  // Bind bind action (connecting your robot to your account so you can use cloud relay)
  const bindAction = document.getElementById('action-bind');
  if (bindAction) {
    bindAction.addEventListener('click', () => {
      handleBindAction();
      runMenu?.classList.remove('show');
    });
  }

  // stop
  if (stopBtn) {
    stopBtn.addEventListener('click', () => {
      console.log("Stop current task");
      simpleCommand(Command.COMMAND_STOP_ALL);
    });
  }
}

// Initialize run menu listeners
initRunMenu();

// --- Header Menu ---
function initHeader() {
  document.getElementById('btn-header-back')?.addEventListener('click', () => {
    // Disconnect and stop reconnection loops
    disconnect();
    // Show landing layer
    document.getElementById('landing-layer')?.classList.remove('hidden');
    // Ensure we are on the main options screen, not the robot list or bind screen
    document.getElementById('landing-options')?.classList.remove('hidden');
    document.getElementById('robot-list-panel')?.classList.add('hidden');
    document.getElementById('bind-robot-panel')?.classList.add('hidden');
  });

  // robot list back button
  document.getElementById('btn-robot-list-back')?.addEventListener('click', () => {
    document.getElementById('robot-list-panel')?.classList.add('hidden');
    document.getElementById('landing-layer')?.classList.remove('hidden');
    document.getElementById('landing-options')?.classList.remove('hidden');
  });

  // sign-in overlay: close on X button or background click
  document.getElementById('btn-signin-back')?.addEventListener('click', () => {
    AuthManager.hideSignInUI();
  });
  document.getElementById('signin-overlay')?.addEventListener('click', (e) => {
    if (e.target === e.currentTarget) AuthManager.hideSignInUI();
  });
}
initHeader();

// --- Controls Panel ---
function initControlsPanel() {
  const btnControls = document.getElementById('btn-header-controls');
  const overlay = document.getElementById('controls-overlay');
  const closeBtn = document.getElementById('close-controls-panel');
  const catcher = document.getElementById('controls-bg-catcher');

  btnControls?.addEventListener('click', () => {
    overlay?.classList.remove('hidden');
  });

  const closePanel = () => overlay?.classList.add('hidden');
  closeBtn?.addEventListener('click', closePanel);
  catcher?.addEventListener('click', closePanel);
}
initControlsPanel();

async function handleGetTicket() {
  if (!detectedRobotId) {
    showPopup({ message: "No robot ID detected. Connect to a robot first." });
    return;
  }
  try {
    const token = await AuthManager.getAuthToken();
    const ticket = await AuthManager.apiGetStreamTicket(detectedRobotId, token);

    const overlay = document.getElementById('popup-overlay');
    const msgEl = document.getElementById('popup-message');
    if (!overlay || !msgEl) return;

    msgEl.style.whiteSpace = 'pre-wrap';
    msgEl.style.wordBreak = 'break-all';
    msgEl.style.fontFamily = 'monospace';
    msgEl.style.fontSize = '0.8rem';

    try {
      await navigator.clipboard.writeText(ticket);
      msgEl.textContent = `Stream ticket (copied to clipboard):\n\n${ticket}\n\nMust be used with lerobot/stringman.py within 60 seconds.`;
    } catch {
      msgEl.textContent = `Stream ticket:\n\n${ticket}`;
    }
    setPopupButtons([], hidePopup);
    revealPopup(overlay);
  } catch (e) {
    showPopup({ message: "Failed to get ticket. Are you logged in?" });
  }
}

// --- Share Access Dialog ---

async function handleShareAction() {
    const overlay = document.getElementById('share-overlay');
    overlay?.classList.remove('hidden');
    await openShareDialog();
}

async function openShareDialog() {
    const container = document.getElementById('share-list-container');
    if (!container || !detectedRobotId) return;
    container.innerHTML = '<div style="padding:15px; color:#888;">Loading...</div>';

    const token = await AuthManager.getAuthToken();
    const guests = await AuthManager.apiListAuthorized(detectedRobotId, token);

    container.innerHTML = '';
    if (guests.length === 0) {
        container.innerHTML = '<div style="padding:15px; color:#666; font-size:0.85rem;">Not shared with anyone yet.</div>';
        return;
    }

    const LEVEL_LABELS: Record<string, string> = {
        full: 'Full', limited_driver: 'Limited', spectator: 'Spectator',
    };

    guests.forEach(g => {
        const row = document.createElement('div');
        row.className = 'share-user-row';
        const levelLabel = LEVEL_LABELS[g.access_level] ?? g.access_level;
        row.innerHTML = `
            <span class="share-email">${g.email}</span>
            <span class="share-level" style="color:#fff; opacity:0.7; font-size:0.8rem; margin:0 8px;">${levelLabel}</span>
            <button class="btn-revoke" data-email="${g.email}">Revoke</button>
        `;
        const btn = row.querySelector('.btn-revoke') as HTMLButtonElement;
        btn.onclick = async () => {
            if (btn.classList.contains('confirming')) {
                btn.disabled = true;
                btn.textContent = "...";
                await executeRevoke(g.email);
                openShareDialog(); // refresh
            } else {
                btn.textContent = "confirm?";
                btn.classList.add('confirming');
                // Reset others
                container.querySelectorAll('.btn-revoke').forEach(other => {
                    if (other !== btn) { other.textContent = "Revoke"; other.classList.remove('confirming'); }
                });
            }
        };
        container.appendChild(row);
    });
}

async function executeRevoke(email: string) {
    if (!detectedRobotId) return;
    const token = await AuthManager.getAuthToken();
    await fetch(`/share/${detectedRobotId}/${encodeURIComponent(email)}`, {
        method: 'DELETE',
        headers: { 'Authorization': `Bearer ${token}` }
    });
}

// --- LeRobot Recording Panel ---

function sendEpisodeCommand(commandVal: nf.common.EpCommand) {
  sendControl([nf.control.ControlItem.create({
    episodeControl: { command: commandVal }
  })]);
}

function sendPrompt(text: string) {
  sendControl([nf.control.ControlItem.create({
    episodeControl: { prompt: text }
  })]);
  const display = document.getElementById('lerobot-last-prompt');
  if (display) display.textContent = text ? `"${text}"` : '';
}

async function triggerSetPrompt() {
  if (!isLeRobotSessionActive) return;
  const btn = document.getElementById('btn-lerobot-set-prompt') as HTMLButtonElement | null;
  if (btn) { btn.textContent = 'Listening...'; btn.disabled = true; }
  try {
    const transcript = await Listen();
    const input = document.getElementById('lerobot-prompt-input') as HTMLInputElement | null;
    if (input) input.value = transcript;
    sendPrompt(transcript);
  } catch (e) {
    console.warn('Speech recognition error:', e);
  } finally {
    if (btn) { btn.textContent = '🎤 Set Prompt'; btn.disabled = false; }
  }
}

// Renders the LeRobot panel (header button, inactive "start" view, active session view)
// from the module-level state below. Call after any of them change.
//
// - isLeRobotSessionActive: inactive panel vs. active panel. Set in handleEpisodeControl:
//   false for NA/null and terminal REC_ALL_COMPLETE/EVAL_ALL_COMPLETE/ERROR, true otherwise.
// - leRobotState (LerobotStatus): which action buttons render (Start Episode /
//   Complete+Abandon / Stop Episode), the header icon, and the REC_ALL_COMPLETE finish
//   that overrides the active/inactive split.
// - isLeRobotStarting: between clicking a Start button and the first status. Shows the
//   pending spinner and disables the three start buttons.
// - sentFinalizeCommand: between End Session and the terminal status. Shows the
//   "FINALIZING DATASET..." spinner in place of the action buttons, except on ERROR
//   (see handleLeRobotFinalize).
// - lerobotError: latest status.error. Rendered in the active panel's error box, or the
//   inactive panel's start-error box; handleEpisodeControl also pops it up on change.
// - numEpisodesRecorded, datasetEpCount, hfRepoId, policyRepoId, episodesUntilCheckpoint:
//   display fields from the status payload.
function updateLeRobotUI() {
  const headerBtn = document.getElementById('btn-header-lerobot');
  const panelInactive = document.getElementById('lerobot-panel-inactive');
  const panelActive = document.getElementById('lerobot-panel-active');
  const inactiveContent = document.getElementById('lerobot-inactive-content');
  const pendingOverlay = document.getElementById('lerobot-pending-overlay');

  const startRecBtnLinked = document.getElementById('btn-lerobot-start-rec-linked') as HTMLButtonElement;
  const startRecBtnLan = document.getElementById('btn-lerobot-start-rec-lan') as HTMLButtonElement;
  const startEvalBtn = document.getElementById('btn-lerobot-start-eval') as HTMLButtonElement;

  const sessionEpsEl = document.getElementById('lerobot-session-eps');
  const totalEpsEl = document.getElementById('lerobot-total-eps');
  const repoEl = document.getElementById('lerobot-repo-id');
  const repoLabel = document.getElementById('lerobot-repo-label');
  const errorBox = document.getElementById('lerobot-error-box');
  const titleEl = document.getElementById('lerobot-title');
  const actionButtons = document.getElementById('lerobot-action-buttons');
  const completionLink = document.getElementById('lerobot-completion-link');
  const hfBtn = document.getElementById('hf-vis-btn') as HTMLAnchorElement;

  if (headerBtn) {
    if (isSimMode || !canUseLeRobot()) {
      headerBtn.classList.add('hidden');
    } else {
      headerBtn.classList.remove('hidden');
      if (isLeRobotSessionActive) {
        let icon = '';
        const iconStyle = 'display: inline-block; margin-right: 6px; vertical-align: middle; color: #f44336;';
        if (leRobotState === nf.common.LerobotStatus.LEROBOTSTATUS_REC_READY || leRobotState === nf.common.LerobotStatus.LEROBOTSTATUS_EVAL_IDLE) {
          icon = `<span style="${iconStyle} font-size: 1.2em;">○</span>`;
        } else if (leRobotState === nf.common.LerobotStatus.LEROBOTSTATUS_RECORDING || leRobotState === nf.common.LerobotStatus.LEROBOTSTATUS_EVAL_ACTIVE) {
          icon = `<span style="${iconStyle} font-size: 1.2em;">●</span>`;
        } else if (leRobotState === nf.common.LerobotStatus.LEROBOTSTATUS_REC_PROCESSING) {
          icon = `<span style="${iconStyle} font-weight: bold; letter-spacing: 1px;">⸭</span>`;
        }
        headerBtn.innerHTML = `${icon} Session Connected`;
      } else {
        headerBtn.textContent = "Record";
      }
    }
  }

  if (panelInactive && panelActive && actionButtons) {
    // Special case: Successful Session Finish
    if (!isLeRobotSessionActive && leRobotState === nf.common.LerobotStatus.LEROBOTSTATUS_REC_ALL_COMPLETE) {
      panelInactive.classList.add('hidden');
      panelActive.classList.remove('hidden');
      completionLink?.classList.remove('hidden');
      if (hfBtn) {
        const encodedPath = encodeURIComponent('/' + hfRepoId.replace(/^\//, ''));
        hfBtn.href = `https://huggingface.co/spaces/lerobot/visualize_dataset?path=${encodedPath}`;
      }
      actionButtons.innerHTML = '';
      document.getElementById('btn-lerobot-finalize')?.classList.add('hidden');
      document.getElementById('lerobot-prompt-section')?.classList.add('hidden');
      return;
    }

    if (isLeRobotSessionActive) {
      panelInactive.classList.add('hidden');
      panelActive.classList.remove('hidden');
      completionLink?.classList.add('hidden');

      const isEval = (leRobotState === nf.common.LerobotStatus.LEROBOTSTATUS_EVAL_IDLE || leRobotState === nf.common.LerobotStatus.LEROBOTSTATUS_EVAL_ACTIVE);
      if (titleEl) titleEl.textContent = "LeRobot Session";
      if (repoLabel) repoLabel.textContent = isEval ? "Policy" : "Dataset";
      if (repoEl) repoEl.textContent = isEval ? policyRepoId : hfRepoId;

      if (sessionEpsEl) sessionEpsEl.textContent = numEpisodesRecorded.toString();
      if (totalEpsEl) totalEpsEl.textContent = (datasetEpCount + numEpisodesRecorded).toString();

      const checkpointLine = document.getElementById('lerobot-checkpoint-line');
      const checkpointEl = document.getElementById('lerobot-eps-checkpoint');
      if (!isEval && checkpointLine && checkpointEl) {
        if (leRobotState === nf.common.LerobotStatus.LEROBOTSTATUS_REC_CHECKPOINT) {
          checkpointLine.classList.remove('hidden');
          checkpointEl.textContent = 'Uploading...';
        } else if (episodesUntilCheckpoint !== null) {
          checkpointLine.classList.remove('hidden');
          checkpointEl.textContent = episodesUntilCheckpoint.toString();
        } else {
          checkpointLine.classList.add('hidden');
        }
      } else if (checkpointLine) {
        checkpointLine.classList.add('hidden');
      }

      if (lerobotError && errorBox) {
        errorBox.textContent = lerobotError;
        errorBox.classList.remove('hidden');
      } else if (errorBox) { errorBox.classList.add('hidden'); }

      actionButtons.innerHTML = '';

            // Handle Spinner state during Finalization within the active panel
      if (sentFinalizeCommand && leRobotState !== nf.common.LerobotStatus.LEROBOTSTATUS_ERROR) {
        actionButtons.innerHTML = `
                    <div class="pending-container">
                        <div class="spinner"></div>
                        <div class="starting-text">FINALIZING DATASET...</div>
                    </div>
        `;
        document.getElementById('btn-lerobot-finalize')?.classList.add('hidden');
        document.getElementById('lerobot-prompt-section')?.classList.add('hidden');
      } else {
        document.getElementById('btn-lerobot-finalize')?.classList.remove('hidden');
        document.getElementById('lerobot-prompt-section')?.classList.remove('hidden');

        if (leRobotState === nf.common.LerobotStatus.LEROBOTSTATUS_REC_READY || leRobotState === nf.common.LerobotStatus.LEROBOTSTATUS_EVAL_IDLE) {
          const btn = document.createElement('button');
          btn.className = 'run-button btn-green';
          btn.style.width = '100%';
          btn.style.justifyContent = 'center';
          btn.textContent = 'Start Episode';
          btn.onclick = () => sendEpisodeCommand(nf.common.EpCommand.EPCOMMAND_EVAL_START);
          actionButtons.appendChild(btn);
        } 
        else if (leRobotState === nf.common.LerobotStatus.LEROBOTSTATUS_RECORDING) {
          const wrapper = document.createElement('div');
          wrapper.className = 'side-by-side-container';

          const btnComp = document.createElement('button');
          btnComp.className = 'run-button btn-green';
          btnComp.style.flex = '1';
          btnComp.style.justifyContent = 'center';
          btnComp.textContent = 'Complete Episode';
          btnComp.onclick = () => sendEpisodeCommand(nf.common.EpCommand.EPCOMMAND_EVAL_STOP);

          const btnAban = document.createElement('button');
          btnAban.className = 'run-button btn-red';
          btnAban.style.flex = '1';
          btnAban.style.justifyContent = 'center';
          btnAban.textContent = 'Abandon Episode';
          btnAban.onclick = () => sendEpisodeCommand(nf.common.EpCommand.EPCOMMAND_ABANDON);

          wrapper.appendChild(btnComp);
          wrapper.appendChild(btnAban);
          actionButtons.appendChild(wrapper);
        }
        else if (leRobotState === nf.common.LerobotStatus.LEROBOTSTATUS_EVAL_ACTIVE) {
          const btn = document.createElement('button');
          btn.className = 'run-button btn-green';
          btn.style.width = '100%';
          btn.style.justifyContent = 'center';
          btn.textContent = 'Stop Episode';
          btn.onclick = () => sendEpisodeCommand(nf.common.EpCommand.EPCOMMAND_EVAL_STOP);
          actionButtons.appendChild(btn);
        }
      }

    } else {
      panelInactive.classList.remove('hidden');
      panelActive.classList.add('hidden');

      if (isLeRobotStarting) {
        inactiveContent?.classList.add('hidden');
        pendingOverlay?.classList.remove('hidden');
        if (startRecBtnLinked) startRecBtnLinked.disabled = true;
        if (startRecBtnLan) startRecBtnLan.disabled = true;
        if (startEvalBtn) startEvalBtn.disabled = true;
      } else {
        pendingOverlay?.classList.add('hidden');
        const unavailableEl = document.getElementById('lerobot-unavailable');
        if (!isFullyConnected()) {
          inactiveContent?.classList.add('hidden');
          unavailableEl?.classList.remove('hidden');
        } else {
          unavailableEl?.classList.add('hidden');
          inactiveContent?.classList.remove('hidden');
          if (startRecBtnLinked) startRecBtnLinked.disabled = false;
          if (startRecBtnLan) startRecBtnLan.disabled = false;
          if (startEvalBtn) startEvalBtn.disabled = false;
          updateSessionLocationUI();

          const startErrorEl = document.getElementById('lerobot-start-error');
          if (startErrorEl) {
            if (lerobotError) {
              startErrorEl.textContent = lerobotError;
              startErrorEl.classList.remove('hidden');
            } else {
              startErrorEl.classList.add('hidden');
            }
          }
        }
      }
    }
  }
}

function handleLeRobotStart(type: 'recording' | 'eval', repoId: string) {
  isLeRobotStarting = true;
  lerobotError = null;
  poppedLerobotError = null;
  sentFinalizeCommand = false;
  episodesUntilCheckpoint = null;

  if (type === 'recording') {
    sendControl([nf.control.ControlItem.create({
      manageLerobotSession: { action: nf.control.LerobotSessionAction.LEROBOTSESSIONACTION_START_RECORD, repoId: repoId }
    })]);
  } else {
    sendControl([nf.control.ControlItem.create({
      manageLerobotSession: { action: nf.control.LerobotSessionAction.LEROBOTSESSIONACTION_START_EVAL, repoId: repoId }
    })]);
  }
  updateLeRobotUI();
}

function handleLeRobotFinalize() {
    // if there is an error status let the button fix the UI state, otherwise send a message
  if (leRobotState === nf.common.LerobotStatus.LEROBOTSTATUS_ERROR) {
    isLeRobotSessionActive = false;
    updateLeRobotUI();
  } else {
    sentFinalizeCommand = true;
    sendEpisodeCommand(nf.common.EpCommand.EPCOMMAND_END_RECORDING);
    updateLeRobotUI();
  }
}

async function refreshHfStatus() {
  const lanSection = document.getElementById('lerobot-rec-lan');
  const linkedInputs = document.getElementById('lerobot-rec-linked-inputs');
  const locationLan = document.getElementById('lerobot-location-lan');

  lanSection?.classList.add('hidden');
  linkedInputs?.classList.add('hidden');
  locationLan?.classList.add('hidden');

  if (isLanMode) {
    lanSection?.classList.remove('hidden');
    locationLan?.classList.remove('hidden');
    return;
  }
  linkedInputs?.classList.remove('hidden');

  try {
    const token = await AuthManager.getAuthToken();
    const res = await fetch('/huggingface/status', {
      headers: { 'Authorization': `Bearer ${token}` }
    });
    const data = await res.json();
    const usernameEl = document.getElementById('lerobot-hf-username');
    if (usernameEl && data.hf_username) usernameEl.textContent = data.hf_username;
  } catch (e) {
    console.warn('Could not fetch HF status:', e);
  }
  updateSessionLocationUI();
}

function updateSessionLocationUI() {
  const usernameEl = document.getElementById('lerobot-hf-username');
  const slashEl = document.getElementById('lerobot-dataset-slash');
  const nameInput = document.getElementById('lerobot-input-dataset-name') as HTMLInputElement | null;

  // Recording always runs as a subprocess of stringman-headless, so the dataset
  // is given as a full "owner/name" repo id rather than split into username + name.
  if (usernameEl) usernameEl.style.display = 'none';
  if (slashEl) slashEl.style.display = 'none';
  if (nameInput) nameInput.placeholder = 'username/my-dataset';
}

function initLeRobotPanel() {
  const headerBtn = document.getElementById('btn-header-lerobot');
  const overlay = document.getElementById('lerobot-overlay');
  const closeBtn = document.getElementById('close-lerobot-panel');
  const catcher = document.getElementById('lerobot-bg-catcher');
  const startEvalBtn = document.getElementById('btn-lerobot-start-eval');
  const finalizeBtn = document.getElementById('btn-lerobot-finalize');

  headerBtn?.addEventListener('click', () => {
    if (isSimMode) return;
    overlay?.classList.remove('hidden');
    updateLeRobotUI();
    if (!isLeRobotSessionActive) {
      refreshHfStatus();
    }
  });

  const closePanel = () => {
    overlay?.classList.add('hidden');
    if (!isLeRobotSessionActive && leRobotState === nf.common.LerobotStatus.LEROBOTSTATUS_REC_ALL_COMPLETE) {
      leRobotState = nf.common.LerobotStatus.LEROBOTSTATUS_NA;
    }
  }
  closeBtn?.addEventListener('click', closePanel);
  catcher?.addEventListener('click', closePanel);

  document.getElementById('btn-lerobot-start-rec-linked')?.addEventListener('click', () => {
    const nameInput = document.getElementById('lerobot-input-dataset-name') as HTMLInputElement;
    handleLeRobotStart('recording', nameInput?.value ?? '');
  });

  document.getElementById('btn-lerobot-start-rec-lan')?.addEventListener('click', () => {
    const input = document.getElementById('lerobot-input-dataset') as HTMLInputElement;
    handleLeRobotStart('recording', input.value);
  });

  startEvalBtn?.addEventListener('click', () => {
    const input = document.getElementById('lerobot-input-policy') as HTMLInputElement;
    handleLeRobotStart('eval', input.value);
  });

  finalizeBtn?.addEventListener('click', () => {
    handleLeRobotFinalize();
  });

  document.getElementById('btn-lerobot-set-prompt')?.addEventListener('click', () => {
    triggerSetPrompt();
  });

  const promptInput = document.getElementById('lerobot-prompt-input') as HTMLInputElement | null;
  promptInput?.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') sendPrompt(promptInput.value);
  });
  document.getElementById('btn-lerobot-send-prompt')?.addEventListener('click', () => {
    if (promptInput) sendPrompt(promptInput.value);
  });

  updateLeRobotUI();
}
initLeRobotPanel();

function openFullCalOverlay() {
  const overlay = document.getElementById('fullcal-overlay');
  const content = document.getElementById('fullcal-content');
  const unavailable = document.getElementById('fullcal-unavailable');
  if (!overlay) return;
  if (!isFullyConnected()) {
    content?.classList.add('hidden');
    unavailable?.classList.remove('hidden');
  } else {
    unavailable?.classList.add('hidden');
    content?.classList.remove('hidden');
  }
  applyFullCalVersionGates();
  for (let i = 0; i < 2; i++) showConfiguredTilt(i);
  showConfiguredPole();
  overlay.classList.remove('hidden');
}

/** Whether calibration should be told the tilts and pole, rather than measuring them itself. */
function fullCalAsksForTiltAndPole(): boolean {
  return !hostSupports('calibrationMeasuresTiltAndPole');
}

/** Show the tilt and pole inputs only to a host that still needs to be told them. */
function applyFullCalVersionGates() {
  const hide = !fullCalAsksForTiltAndPole();
  document.getElementById('fullcal-tilt-section')?.classList.toggle('hidden', hide);
  document.getElementById('fullcal-pole-section')?.classList.toggle('hidden', hide);
}

/** Preselect the tilt the robot reported for this anchor, so starting calibration without
 * touching the control keeps the configured angle rather than the markup's default. */
function showConfiguredTilt(anchorNum: number) {
  const sel = document.getElementById(`fullcal-teeth-${anchorNum}`) as HTMLSelectElement | null;
  const configured = lastTiltAngles[anchorNum];
  if (!sel) return;
  sel.querySelector(`option[value="${CONFIGURED_TILT_OPTION}"]`)?.remove();
  if (configured == null) return;
  // Tolerant match: the angle round-trips through a 32-bit proto float.
  const teeth = TILT_TEETH_ANGLES.findIndex(a => Math.abs(a - configured) < 0.05);
  if (teeth >= 0) {
    sel.value = teeth.toString();
    return;
  }
  // An angle off the adapter scale (hand-set via component details) is still what this robot
  // is calibrated around, so it gets its own option rather than being rounded onto the scale.
  const opt = document.createElement('option');
  opt.value = CONFIGURED_TILT_OPTION;
  opt.textContent = `${configured.toFixed(1)}° — as configured`;
  sel.appendChild(opt);
  sel.value = CONFIGURED_TILT_OPTION;
}

function readFullCalTiltAngle(anchorNum: number): number {
  const sel = document.getElementById(`fullcal-teeth-${anchorNum}`) as HTMLSelectElement | null;
  if (sel?.value === CONFIGURED_TILT_OPTION) return lastTiltAngles[anchorNum] ?? DEFAULT_CAM_TILT;
  const teeth = parseInt(sel?.value ?? '', 10);
  return TILT_TEETH_ANGLES[teeth] ?? DEFAULT_CAM_TILT;
}

/** Preselect the pole the robot reported, the same contract as showConfiguredTilt. A
 * config predating the field reports UNSPECIFIED, which the host reads as ABS500, so
 * select that rather than leaving the markup's default proposing a different pole. */
function showConfiguredPole() {
  const sel = document.getElementById('fullcal-pole') as HTMLSelectElement | null;
  if (!sel || lastPoleType == null) return;
  const name = nf.common.PoleType[lastPoleType];
  sel.value = name === 'POLETYPE_UNSPECIFIED' ? 'POLETYPE_ABS500' : name;
}

function readFullCalPoleType(): nf.common.PoleType {
  const sel = document.getElementById('fullcal-pole') as HTMLSelectElement | null;
  const chosen = (nf.common.PoleType as any)[sel?.value ?? ''];
  return chosen ?? lastPoleType ?? nf.common.PoleType.POLETYPE_CARBON270;
}

function initFullCalPanel() {
  const close = () => document.getElementById('fullcal-overlay')?.classList.add('hidden');
  document.getElementById('close-fullcal-panel')?.addEventListener('click', close);
  document.getElementById('fullcal-bg-catcher')?.addEventListener('click', close);

  document.getElementById('btn-fullcal-start')?.addEventListener('click', () => {
    // Gated on the version rather than on visibility: the hidden selects still hold values,
    // and sending them to a host that measures both would overwrite what its measurement
    // falls back on with whatever the markup defaulted to.
    if (fullCalAsksForTiltAndPole()) {
      sendControl([
        nf.control.ControlItem.create({
          singleComponentAction: {
            isGripper: false, anchorNum: 0,
            action: nf.control.ComponentAction.COMPONENTACTION_SET_CAM_ANGLE,
            camAngle: readFullCalTiltAngle(0),
          }
        }),
        nf.control.ControlItem.create({
          singleComponentAction: {
            isGripper: false, anchorNum: 1,
            action: nf.control.ComponentAction.COMPONENTACTION_SET_CAM_ANGLE,
            camAngle: readFullCalTiltAngle(1),
          }
        }),
        // Ahead of the calibration, since the pole decides the gantry marker and how far
        // the gripper hangs below it - both of which the calibration measures against.
        nf.control.ControlItem.create({
          singleComponentAction: {
            isGripper: true,
            action: nf.control.ComponentAction.COMPONENTACTION_SET_POLE_TYPE,
            poleType: readFullCalPoleType(),
          }
        }),
      ]);
    }

    simpleCommand(nf.control.Command.COMMAND_FULL_CAL);
    close();
  });
}
initFullCalPanel();

function initSharePanel() {
    document.getElementById('close-share-panel')?.addEventListener('click', () => document.getElementById('share-overlay')?.classList.add('hidden'));
    document.getElementById('share-bg-catcher')?.addEventListener('click', () => document.getElementById('share-overlay')?.classList.add('hidden'));
    document.getElementById('btn-share-submit')?.addEventListener('click', async () => {
        const input = document.getElementById('share-input-email') as HTMLInputElement;
        const levelSelect = document.getElementById('share-input-level') as HTMLSelectElement;
        const email = input.value.trim();
        if (!email || !detectedRobotId) return;
        const level = levelSelect?.value || 'full';
        const btn = document.getElementById('btn-share-submit') as HTMLButtonElement;
        btn.disabled = true; btn.textContent = "Sharing...";
        try {
            const token = await AuthManager.getAuthToken();
            await AuthManager.apiShareRobot(detectedRobotId, email, level, token);
            input.value = ''; openShareDialog();
        } finally { btn.disabled = false; btn.textContent = "Share Access"; }
    });
}
initSharePanel();

// --- Video Feed Expand ---
const ALL_FEED_IDS = ['firstOverhead', 'secondOverhead', 'gripper'];

function expandFeed(feedId: string, perspective: number) {
  if (expandedFeedId) collapseFeed();
  const panelRight = document.getElementById('panel-right');
  const feed = document.getElementById(feedId);
  if (!panelRight || !feed) return;

  for (const id of ALL_FEED_IDS) {
    if (id !== feedId) document.getElementById(id)?.classList.add('hidden');
  }

  panelRight.classList.add('panel-right-expanded');
  expandedFeedId = feedId;
  layoutExpandedFeed(); // measured after grid reflow
  feed.style.position = 'fixed';
  feed.style.zIndex = '50';
  feed.style.borderRadius = '12px';

  panelRight.style.overflowY = 'hidden';
  feed.querySelector<HTMLElement>('.feed-expand-btn')?.classList.add('hidden');
  feed.querySelector<HTMLElement>('.feed-collapse-btn')?.classList.remove('hidden');

  setPerspective(perspective);
}

function gripGaugeDocked(): boolean {
  return expandedFeedId === 'gripper';
}

// Largest box at the feed's native aspect ratio that fits in #panel-right, which spans the
// space between header and footer while expanded. The gripper feed also reserves a strip
// under it for the grip gauge. Centered in the panel.
function layoutExpandedFeed() {
  if (!expandedFeedId) return;
  const panelRight = document.getElementById('panel-right');
  const feed = document.getElementById(expandedFeedId);
  if (!panelRight || !feed) return;
  const rect = panelRight.getBoundingClientRect();
  const strip = gripGaugeDocked() ? GRIP_GAUGE_STRIP_PX : 0;
  const ratio = feedAspectRatio(feed);
  const availH = Math.max(0, rect.height - strip);
  const width = Math.min(rect.width, availH * ratio);
  const height = width / ratio;
  // The rects are in screen px but the feed lives inside #ui-layer's CSS zoom, which
  // scales whatever we write, so undo it.
  const zoom = (feed as any).currentCSSZoom ?? 1;
  feed.style.left = `${(rect.left + (rect.width - width) / 2) / zoom}px`;
  feed.style.top = `${(rect.top + (availH - height) / 2) / zoom}px`;
  feed.style.width = `${width / zoom}px`;
  feed.style.height = `${height / zoom}px`;
}

// Width / height from the feed's CSS aspect-ratio (e.g. "16 / 9"); 16:9 if unset.
function feedAspectRatio(feed: HTMLElement): number {
  const m = getComputedStyle(feed).aspectRatio.match(/([\d.]+)\s*\/\s*([\d.]+)/);
  return m ? parseFloat(m[1]) / parseFloat(m[2]) : 16 / 9;
}

function collapseFeed() {
  if (!expandedFeedId) return;
  const feed = document.getElementById(expandedFeedId);
  const panelRight = document.getElementById('panel-right');

  for (const id of ALL_FEED_IDS) {
    document.getElementById(id)?.classList.remove('hidden');
  }

  if (feed) {
    feed.style.position = '';
    feed.style.left = '';
    feed.style.top = '';
    feed.style.width = '';
    feed.style.height = '';
    feed.style.zIndex = '';
    feed.style.aspectRatio = '';
    feed.style.borderRadius = '';
    feed.querySelector<HTMLElement>('.feed-expand-btn')?.classList.remove('hidden');
    feed.querySelector<HTMLElement>('.feed-collapse-btn')?.classList.add('hidden');
  }
  if (panelRight) {
    panelRight.style.overflowY = '';
    panelRight.classList.remove('panel-right-expanded');
  }
  expandedFeedId = null;
}

function initFeedExpand() {
  const feeds: Array<{ id: string; perspective: number }> = [
    { id: 'firstOverhead',  perspective: perspTop },
    { id: 'secondOverhead', perspective: perspBottom },
    { id: 'gripper',        perspective: perspGripper },
  ];
  for (const { id, perspective } of feeds) {
    const feed = document.getElementById(id);
    feed?.querySelector('.feed-expand-btn')?.addEventListener('click', () => expandFeed(id, perspective));
    feed?.querySelector('.feed-collapse-btn')?.addEventListener('click', collapseFeed);
  }
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && expandedFeedId) collapseFeed();
  });
}
initFeedExpand();

// --- Component Status Menu ---
function initComponentMenu() {
  const compBtn = document.getElementById('component-status-btn');
  const compMenu = document.getElementById('component-menu');

  if (compBtn && compMenu) {
    compBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      compMenu.classList.toggle('show');
    });
  }

  // Close menu when clicking outside.
  document.addEventListener('click', () => {
    if (compMenu && compMenu.classList.contains('show')) {
      compMenu.classList.remove('show');
    }
  });
}

initComponentMenu();

// The last debug command actually sent, so the gamepad can send it again without the menu.
let lastDebugAction = '';

function sendDebugAction(action: string) {
  console.log("Sending debug cmd:", action);
  lastDebugAction = action;
  sendControl([nf.control.ControlItem.create({
    debug: {action: action}
  })]);
}

function repeatLastDebugAction() {
  // Nothing sent yet this session falls back to whatever is typed in the debug box, so the
  // first repeat works after typing a command rather than only after sending one.
  const typed = (document.getElementById('debug-input') as HTMLInputElement | null)?.value ?? '';
  const action = lastDebugAction || typed;
  if (!action) {
    Say('No debug command to repeat');
    return;
  }
  Say(action);
  sendDebugAction(action);
}

function toggleSwingCancellation() {
  if (!isFullyConnected() || !isFullyCalibrated()) return;
  sendControl([nf.control.ControlItem.create({
    setSwingCancellation: { enabled: !swingCancellationEnabled, present: '.' }
  })]);
}

/** Swing cancellation requires every anchor/gripper connected and full calibration to be meaningful. */
function updateSwingToggleAvailability() {
  const available = isFullyConnected() && isFullyCalibrated();
  const btn = document.getElementById('btn-swing-cancel');
  btn?.classList.toggle('disabled', !available);
  if (btn) {
    btn.title = available
      ? 'Actively cancel gripper swing. (left stick click)'
      : 'Swing cancellation is only available after calibration';
  }
}

function toggleAutoTarget() {
  sendControl([nf.control.ControlItem.create({
    setTargetModel: {
      action: autoTargetEnabled
        ? nf.control.TargetModelAction.TARGET_MODEL_DISABLE
        : nf.control.TargetModelAction.TARGET_MODEL_ENABLE_DEFAULT
    }
  })]);
}
document.getElementById('btn-auto-target')?.addEventListener('click', toggleAutoTarget);

function clearTargets() {
  sendControl([nf.control.ControlItem.create({
    deleteTarget: { clearAll: true }
  })]);
}
document.getElementById('btn-clear-targets')?.addEventListener('click', clearTargets);

// --- Swing Control Menu ---
function initSwingControl() {
  const btn = document.getElementById('btn-swing-cancel');
  btn?.addEventListener('click', toggleSwingCancellation);
  gamepad.toggleSwingC = toggleSwingCancellation;
  gamepad.onSetPrompt = triggerSetPrompt;
  gamepad.repeatLastDebug = repeatLastDebugAction;

  const slider = document.getElementById('swing-latency-slider') as HTMLInputElement | null;
  const valueDisplay = document.getElementById('swing-latency-value');
  slider?.addEventListener('input', () => {
    const val = parseFloat(slider.value).toFixed(2);
    if (valueDisplay) valueDisplay.textContent = val + 's';
    sendControl([nf.control.ControlItem.create({
      debug: { action: `swinglatency ${val}` }
    })]);
  });

  updateSwingToggleAvailability();
}
initSwingControl();

// --- Component Interaction & Details Panel ---

const raycaster = new THREE.Raycaster();
const mouse = new THREE.Vector2();
let currentHoverType: string | null = null;
let currentHoverIndex: number = -1;
let activeComponentData: { type: string, index: number, name: string } | null = null;
let lastTiltAngles: number[] = [];
// The pole the robot says it has, null until setup telemetry arrives. The full calibration
// panel preselects it so opening and starting cannot silently change the pole.
let lastPoleType: nf.common.PoleType | null = null;
// Tracks the tilt angle (degrees) currently applied to each anchor's camera so deltas are correct.
const appliedCamTilt: (number | null)[] = [null, null];

function applyAnchorCamTilt(anchorIndex: number, camera: THREE.PerspectiveCamera, tiltDeg: number) {
  const prev = appliedCamTilt[anchorIndex] ?? DEFAULT_CAM_TILT;
  const delta = THREE.MathUtils.degToRad(tiltDeg - prev);
  camera.rotateX(-delta);
  appliedCamTilt[anchorIndex] = tiltDeg;
}

function attachCameraHelper(anchorIndex: number, camera: THREE.PerspectiveCamera) {
  if (!SHOW_ANCHOR_CAMERA_FRUSTUMS) return;
  const existing = cameraHelpers[anchorIndex];
  if (existing) {
    if (existing.camera === camera) return;
    scene.remove(existing);
    existing.dispose();
  }
  const helper = new THREE.CameraHelper(camera);
  scene.add(helper);
  cameraHelpers[anchorIndex] = helper;
}

function clearHover() {
  outlinePass.selectedObjects = [];
  currentHoverType = null;
  currentHoverIndex = -1;
  document.body.style.cursor = 'default';
}

function applyHover(targetMesh: THREE.Object3D, type: string, index: number) {
  if (currentHoverType === type && currentHoverIndex === index) return;
  clearHover();

  currentHoverType = type;
  currentHoverIndex = index;
  document.body.style.cursor = 'pointer';

    // OutlinePass traverses the hierarchy itself, so no material hacking and no
    // shared-material bug.
  outlinePass.selectedObjects = [targetMesh];
}

function isDescendant(child: THREE.Object3D, parent: THREE.Object3D): boolean {
  let current: THREE.Object3D | null = child;
  while (current) {
    if (current === parent) return true;
    current = current.parent;
  }
  return false;
}

// The target this 3D view is hovering, so leaving the canvas only clears a hover this
// view set; hovers from the target list or a video feed are theirs to clear.
let floorHoverId: string | null = null;

renderer.domElement.addEventListener('pointerleave', () => {
  if (floorHoverId) {
    floorHoverId = null;
    targetListManager.setHoveredId(null);
  }
});

window.addEventListener('pointermove', (event) => {
  if (event.target !== renderer.domElement) {
    clearHover();
    return;
  }
  // while editing zones the pointer is the zone editor's
  if (zoneEditor.active) return;

  mouse.x = (event.clientX / window.innerWidth) * 2 - 1;
  mouse.y = -(event.clientY / window.innerHeight) * 2 + 1;

  raycaster.setFromCamera(mouse, camera);

  const intersects = raycaster.intersectObjects(scene.children, true);

  let foundType: string | null = null;
  let foundIndex = -1;
  let hoverTarget: THREE.Object3D | null = null;
  let floorTargetId: string | null = null;

    // Check all intersections along the ray to bypass invisible room walls
  for (const hit of intersects) {
    const obj = hit.object;

    const gripperMesh = gripper.getInteractableMesh();
    if (gripperMesh && isDescendant(obj, gripperMesh)) {
      foundType = 'Gripper';
      foundIndex = 0;
      hoverTarget = gripperMesh;
      break;
    }

    for (let i = 0; i < corners.length; i++) {
      const corner = corners[i];
      if (corner instanceof ArpAnchor) {
        const anchorMesh = corner.getInteractableMesh();
        if (anchorMesh && isDescendant(obj, anchorMesh)) {
          foundType = 'Anchor';
          foundIndex = i;
          hoverTarget = anchorMesh;
          break;
        }
      }
    }

    // Check if hitting the room mesh (floor)
    if (obj === room.mesh) {
      // Verify if hit point is roughly at the floor plane (Y=0) because the mesh also includes the walls and celing.
      if (Math.abs(hit.point.y) < 0.05) {
        room.setReticule(hit.point);
        floorTargetId = floorProjection.pickTarget(hit.point);
      }
    }
  }

  if (foundType && hoverTarget) {
    applyHover(hoverTarget, foundType, foundIndex);
    floorTargetId = null; // a component is in front of the floor
  } else {
    clearHover();
  }

  // Hovering a target ring on the floor highlights it everywhere, since hover is
  // shared with the video feeds and the target list.
  floorHoverId = floorTargetId;
  targetListManager.setHoveredId(floorTargetId);
  if (floorTargetId && !foundType) {
    document.body.style.cursor = 'pointer';
  }
});

// A camera drag ends in a click event on the canvas, which would otherwise open
// the floor popup wherever the drag happened to stop. Only a press that stayed
// put counts as a click on the floor.
const DRAG_SLOP_PX = 5;
let pressDragged = false;
let pressX = 0;
let pressY = 0;

renderer.domElement.addEventListener('pointerdown', (event) => {
  pressDragged = false;
  pressX = event.clientX;
  pressY = event.clientY;
});

window.addEventListener('pointermove', (event) => {
  if (event.buttons === 0) return;
  if (Math.hypot(event.clientX - pressX, event.clientY - pressY) > DRAG_SLOP_PX) {
    pressDragged = true;
  }
});

window.addEventListener('click', (event) => {
  if (event.target !== renderer.domElement) return;
  if (pressDragged) return;
  if (zoneEditor.active) return;
  raycaster.setFromCamera(mouse, camera);
  const intersects = raycaster.intersectObjects(scene.children, true);
  if (currentHoverType) {
    openComponentPanel(currentHoverType, currentHoverIndex);
  } else {
    let hitFloor = false;
    for (const hit of intersects) {
      if (hit.object === room.mesh && Math.abs(hit.point.y) < 0.05) {
        // Clicking a target ring selects it (in every view); clicking bare floor
        // clears the selection, matching the video feeds' behavior.
        const clickedId = floorProjection.pickTarget(hit.point);
        targetListManager.setSelectedId(clickedId);
        targetListManager.showFloorPopup(event.clientX, event.clientY, hit.point, clickedId);
        // Preview what "Add target" would create. Set after the popup, which
        // clears any previous preview on its way up.
        floorProjection.setProvisionalTarget(clickedId ? null : hit.point);
        hitFloor = true;
        break;
      }
    }
    if (!hitFloor) {
      targetListManager.hideGotoPopup();
    }
  }
});

/** The componentStates key for a component; for the gripper, whatever name its telemetry
 * arrived under rather than a fixed string. Resolved on every render, so a panel opened
 * before the gripper ever reported picks up its real entry once it does. */
function componentPanelName(type: string, index: number): string {
  if (type === 'Anchor') return `Anchor ${index}`;
  for (const key of componentStates.keys()) {
    if (componentStates.get(key)?.type === 'Gripper') return key;
  }
  return "Gripper";
}

/** Paint the open detail panel's fields from the current componentStates entry, so a
 * ComponentConnStatus arriving while the panel is open refreshes it in place; components
 * report their temperature every second. A no-op when no panel is open. */
function refreshComponentPanel() {
  if (!activeComponentData) return;
  const overlay = document.getElementById('component-details-overlay');
  const title = document.getElementById('cd-title');
  const ipEl = document.getElementById('cd-ip');
  const statusEl = document.getElementById('cd-status');
  const tempEl = document.getElementById('cd-temp');
  const motorTorqueEl = document.getElementById('cd-motor-torque');
  const sensorsEl = document.getElementById('cd-sensors');

  if (!overlay || !title || !ipEl || !statusEl || !tempEl || !motorTorqueEl || !sensorsEl) return;

  const { type, index } = activeComponentData;
  const name = componentPanelName(type, index);
  activeComponentData.name = name;
  title.textContent = `${name} Details`;

  const state = componentStates.get(name);
  ipEl.textContent = state?.ip || "Unknown";
  let connected = state?.status === nf.telemetry.ConnStatus.CONNSTATUS_CONNECTED;
  statusEl.textContent = connected ? "Connected" : "Disconnected";

  tempEl.textContent = state?.temp != null ? `${state.temp.toFixed(1)} °C` : "—";

  if (state?.motorTorque === nf.telemetry.MotorTorque.MOTORTORQUE_ENABLED) {
    motorTorqueEl.textContent = "Enabled";
  } else if (state?.motorTorque === nf.telemetry.MotorTorque.MOTORTORQUE_DISABLED) {
    motorTorqueEl.textContent = "Disabled";
  } else {
    motorTorqueEl.textContent = "—";
  }

  if (state?.errorMessage) {
    sensorsEl.textContent = state.errorMessage;
  } else if (connected) {
    sensorsEl.textContent = "sensors nominal";
  } else {
    sensorsEl.textContent = "";
  }

    // set 'disabled' state for all action buttons in this panel based on whether component is connected
  const actionButtons = overlay.querySelectorAll('.run-button');
  actionButtons.forEach(btn => {
    btn.classList.toggle('disabled', !connected);
  });
}

function openComponentPanel(type: string, index: number) {
  const overlay = document.getElementById('component-details-overlay');
  const anchorActions = document.getElementById('cd-anchor-actions');

  if (!overlay || !anchorActions) return;

  if (type === 'Anchor') {
    anchorActions.style.display = 'flex';
    // Only on open: refreshComponentPanel() must not overwrite what the user is
    // partway through typing here.
    const camInput = document.getElementById('cd-cam-angle-input') as HTMLInputElement | null;
    if (camInput && lastTiltAngles[index] != null) {
      camInput.value = lastTiltAngles[index].toString();
    }
  } else {
    anchorActions.style.display = 'none';
  }

  activeComponentData = { type, index, name: componentPanelName(type, index) };
  refreshComponentPanel();

  overlay.classList.remove('hidden');
}

function initComponentDetailsPanel() {
  document.getElementById('cd-bg-catcher')?.addEventListener('click', () => {
    document.getElementById('component-details-overlay')?.classList.add('hidden');
    activeComponentData = null;
  });
  document.getElementById('close-component-panel')?.addEventListener('click', () => {
    document.getElementById('component-details-overlay')?.classList.add('hidden');
    activeComponentData = null;
  });
  document.getElementById('cd-ip-row')?.addEventListener('click', () => {
    const ip = document.getElementById('cd-ip')?.textContent ?? '';
    if (!ip || ip === 'Unknown') return;
    navigator.clipboard.writeText(ip).then(() => {
      const icon = document.querySelector<SVGElement>('#cd-ip-row .copy-icon');
      if (!icon) return;
      icon.classList.add('copied');
      setTimeout(() => icon.classList.remove('copied'), 1500);
    });
  });

    // Helper to bind buttons and respect the 'disabled' class
  const bindCdBtn = (id: string, actionFn: (type: string, index: number) => void) => {
    document.getElementById(id)?.addEventListener('click', (e) => {
      const btn = e.currentTarget as HTMLElement;
      if (!btn.classList.contains('disabled') && activeComponentData) {
        actionFn(activeComponentData.type, activeComponentData.index);
      }
    });
  };

  bindCdBtn('btn-cd-identify', handleComponentIdentify);

  bindCdBtn('btn-cd-tighten', (type, index) => {
    if (type === 'Anchor') handleAnchorTighten(index);
  });
  bindCdBtn('btn-cd-relax', (type, index) => {
    if (type === 'Anchor') handleAnchorRelax(index);
  });
  bindCdBtn('btn-cd-reset-motor-fault', (type, index) => {
    if (type === 'Anchor') handleResetMotorFault(index);
  });
  bindCdBtn('btn-cd-set-cam-angle', (type, index) => {
    if (type === 'Anchor') handleSetCamAngle(index);
  });
  bindCdBtn('btn-cd-shutdown', handleComponentShutdown);
}


function handleComponentIdentify(type: string, index: number) {
  sendSingleComponentAction(type, index, nf.control.ComponentAction.COMPONENTACTION_IDENTIFY);
}

// The component drops off the network and only a power cycle brings it back, so this asks
// first. The panel closes because what it is describing is on its way out.
function handleComponentShutdown(type: string, index: number) {
  const name = componentPanelName(type, index);
  askConfirm(`Shut down ${name}? It powers off and stays off until you power cycle it.`, () => {
    sendSingleComponentAction(type, index, nf.control.ComponentAction.COMPONENTACTION_SHUTDOWN);
    document.getElementById('component-details-overlay')?.classList.add('hidden');
    activeComponentData = null;
  });
}

function handleAnchorTighten(index: number) {
  sendSingleComponentAction('Anchor', index, nf.control.ComponentAction.COMPONENTACTION_TIGHTEN);
}

function handleAnchorRelax(index: number) {
  sendSingleComponentAction('Anchor', index, nf.control.ComponentAction.COMPONENTACTION_RELAX);
}

// Asks first because the recovered motor goes straight back to keeping its line taut.
function handleResetMotorFault(index: number) {
  askConfirm(`Reset motor faults on Anchor ${index}? Its spools may start reeling in right away, so check that the lines are clear.`, () => {
    sendSingleComponentAction('Anchor', index, nf.control.ComponentAction.COMPONENTACTION_RESET_MOTOR_FAULT);
  });
}

function handleSetCamAngle(index: number) {
  const input = document.getElementById('cd-cam-angle-input') as HTMLInputElement;
  const angle = parseFloat(input?.value ?? String(DEFAULT_CAM_TILT));
  sendControl([nf.control.ControlItem.create({
    singleComponentAction: {
      isGripper: false,
      anchorNum: index,
      action: nf.control.ComponentAction.COMPONENTACTION_SET_CAM_ANGLE,
      camAngle: isNaN(angle) ? DEFAULT_CAM_TILT : angle,
    }
  })]);
}

initComponentDetailsPanel();