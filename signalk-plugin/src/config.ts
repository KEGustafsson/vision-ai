// Plugin configuration: TypeScript type + JSON Schema (for the SignalK admin UI).

export interface PluginConfig {
  containerUrl: string;
  // Master on/off for detection in the container. Persisted default; the captain
  // webapp can flip it live (the live state is re-synced to the container).
  enableDetection: boolean;
  // Output toggle — publish each georeferenced target as a sensor target
  // (targets.camera:<id>, see sensorTargets.ts). No vision.targets.* data tree.
  enableVisualRadar: boolean;
  enableAisFusion: boolean; // AIS correlation + dark-target detection + vision.fusion.*
  enableCollision: boolean; // CPA/TCPA + threatLevel (drives target SOG/COG + collision notify)
  // Notification toggles — raise/clear the SignalK alert. Collision and dark
  // target require their computation (above) to be on.
  enableMob: boolean; // notifications.mob (no separate computation)
  notifyCollision: boolean; // notifications.navigation.closestApproach.visionai-*
  notifyDarkTarget: boolean; // notifications.vision.darkTarget.*
  enableContextControl: boolean;
  detectClasses: string[]; // object types to surface (person | vessel | buoy | ...); 'vessel' includes its subtypes; empty => all
  // Thresholds
  minConfidence: number;
  minTargetRangeM: number; // drop any detection closer than this (own-hull / very-near clutter); 0 => off
  maxTargets: number; // maximum detections/tracks kept per frame in the container
  minRangeConfidence: number; // gate georeferencing
  ownAisMinRangeM: number; // ignore AIS contacts this close to own-ship
  ownNavMaxAgeS: number; // treat own-ship nav (position/heading/SOG/COG) older than this as unknown; 0 => off
  aisMaxAgeS: number; // ignore AIS contacts whose position is older than this; 0 => off
  darkTargetRangeM: number;
  correlationBearingDeg: number;
  correlationRangeFrac: number; // tolerance as fraction of range
  collisionTcpaS: number; // warn threshold
  collisionAlarmTcpaS: number; // alarm threshold
  collisionCpaM: number;
  notifyHoldS: number; // keep a collision/dark notification up this long after it clears (anti-flap)
  mobMinConfidence: number;
  mobPersistFrames: number;
  underwaySogMs: number; // SOG above which we consider "underway"
  trackTimeoutS: number; // age out a visual track after this idle time
  blipHoldS: number; // keep a chart target this long after its last detection
  eventMaxAgeS: number; // reject detection events whose timestamp is older than this (replay/buffer guard); 0 => off
  processIntervalMs: number; // cadence of the fusion/CPA/notify/publish cycle
  // IMU horizon compensation: forward navigation.attitude (pitch/roll) to the
  // container so it shifts/tilts the calibrated horizon with trim and heel.
  enableAttitudeCompensation: boolean;
  attitudeSmoothingS: number; // low-pass time constant; 0 => raw (follows waves, latency-sensitive)
  attitudeMaxAgeS: number; // ignore navigation.attitude older than this; 0 => no age check
  attitudeIntervalMs: number; // cadence of the attitude push to the container
}

export const DEFAULT_CONFIG: PluginConfig = {
  containerUrl: 'http://localhost:7000',
  enableDetection: true,
  enableVisualRadar: false,
  enableAisFusion: true,
  enableCollision: true,
  enableMob: true,
  notifyCollision: true,
  notifyDarkTarget: true,
  enableContextControl: true,
  detectClasses: ['person', 'vessel', 'buoy'],
  minConfidence: 0.4,
  minTargetRangeM: 8,
  maxTargets: 20,
  minRangeConfidence: 0.3,
  ownAisMinRangeM: 25,
  ownNavMaxAgeS: 5,
  aisMaxAgeS: 120,
  darkTargetRangeM: 800,
  correlationBearingDeg: 8,
  correlationRangeFrac: 0.4,
  collisionTcpaS: 600,
  collisionAlarmTcpaS: 180,
  collisionCpaM: 100,
  notifyHoldS: 10,
  mobMinConfidence: 0.5,
  mobPersistFrames: 3,
  underwaySogMs: 1.0,
  trackTimeoutS: 5,
  blipHoldS: 15,
  eventMaxAgeS: 10,
  processIntervalMs: 1000,
  // Off until the install's signs and calibration reference are verified on the
  // overlay (docs/geometry.md): a wrong-signed IMU would double the error it is
  // meant to remove.
  enableAttitudeCompensation: false,
  attitudeSmoothingS: 5,
  attitudeMaxAgeS: 2,
  attitudeIntervalMs: 200,
};

export function schema(): object {
  return {
    type: 'object',
    title: 'Marine Vision-AI',
    description:
      'Controls the YOLO vision container and turns detections into a ' +
      'georeferenced "visual radar", AIS fusion, MOB and collision alerts.',
    properties: {
      containerUrl: {
        type: 'string',
        title: 'Vision container base URL',
        default: DEFAULT_CONFIG.containerUrl,
      },
      enableDetection: {
        type: 'boolean',
        title: 'Enable detection (master on/off)',
        description: 'When off, the vision container keeps running but releases the cameras and stops all inference. Can also be toggled live from the captain webapp.',
        default: true,
      },
      // --- Computation: run the analysis and publish its data paths. ---
      enableVisualRadar: {
        type: 'boolean',
        title: 'Publish targets to the chart (camera sensor targets)',
        description: 'Publishes each georeferenced target as a Signal K sensor target, targets.camera:visionai-<camera>-<session>-<stable_id>, named VIS-<camera>-<overlay number>, with navigation.position and (when "Compute: collision" is on) SOG/COG. Chartplotters that show sensor targets (Freeboard-SK 3.5 and later) draw them as camera targets, not as AIS vessels. With the Target Fusion plugin installed, a boat the cameras and AIS both see is drawn once, as its AIS vessel, and Collision Alerts alarms on these targets itself. Data only — never raises a notification. Off by default.',
        default: false,
      },
      enableCollision: {
        type: 'boolean',
        title: 'Compute: collision (CPA/TCPA)',
        description: 'Computes CPA/TCPA, SOG/COG and threat level for each target (SOG/COG are published on the chart targets above). Required for the collision notification below.',
        default: true,
      },
      enableAisFusion: {
        type: 'boolean',
        title: 'Compute: AIS fusion / dark targets',
        description: 'Correlates visual targets with AIS contacts and flags non-AIS ("dark") targets; feeds the vision.fusion.* counts. Required for the dark-target notification below.',
        default: true,
      },
      // --- Notifications: raise/clear the SignalK alert (cleared when resolved). ---
      enableMob: {
        type: 'boolean',
        title: 'Notify: man overboard',
        description: 'Raises notifications.mob (state: emergency, visual+sound) when a person-in-water persists. Requires "person" in the detected object types below.',
        default: true,
      },
      notifyCollision: {
        type: 'boolean',
        title: 'Notify: collision risk',
        description: 'Raises one notifications.navigation.closestApproach.visionai-<boat> alarm per boat (state: warn, then alarm; visual+sound) for risky approaches, which chartplotters draw on the chart. Never two alarms for one boat: tracks of the same boat (both cameras, or a camera and its AIS match) raise one, and a boat another plugin (e.g. Collision Alerts) already alarms raises none here, until that alarm clears. Needs "Compute: collision" on.',
        default: true,
      },
      notifyDarkTarget: {
        type: 'boolean',
        title: 'Notify: dark target (non-AIS)',
        description: 'Raises notifications.vision.darkTarget.<boat> (state: alert, visual) for targets with no AIS match, once per boat. A boat under a collision alarm gets none, its collision alarm saying it has no AIS instead. Needs "Compute: AIS fusion" on.',
        default: true,
      },
      enableContextControl: {
        type: 'boolean',
        title: 'Context-aware camera/model control',
        description:
          'Automatically adapts the active camera and detection sensitivity to the situation. ' +
          'By speed: underway (SOG ≥ "Underway SOG threshold") watches the forward camera; ' +
          'slow/stopped switches to the aft camera for docking. By daylight: after dark (the sun ' +
          'more than 6° below the horizon at your position — so it follows the season and ' +
          'latitude, not the clock) the confidence threshold is lowered by 0.1 (floor 0.25) to ' +
          'catch dimmer targets; with no position fix it falls back to 21:00–06:00 server time. ' +
          'When off, the camera stays fixed (no auto-switch) and confidence stays at ' +
          '"Minimum detection confidence" — pick the camera manually from the captain webapp.',
        default: true,
      },
      detectClasses: {
        type: 'array',
        title: 'Object types to detect',
        description:
          'Which detections to surface, draw on the video, and alert on. ' +
          '"Vessel" means any vessel: it also covers Boat / Sailboat / Ship / ' +
          'Speedboat / Warship, so it works with every model. Pick a subtype ' +
          'without "Vessel" to surface only that kind. ' +
          'The default archipelago model produces Person / Boat / Sailboat / ' +
          'Ship / Buoy (all covered by Person / Vessel / Buoy); the COCO model ' +
          'produces Person / Vessel / Buoy; Debris / ' +
          'Kayak / Log require the forward-watch model; Speedboat / Warship ' +
          'require the marine-surveillance model, which also has Boat / Sailboat (see ' +
          'detector.model in deepstream.yaml). The plugin warns if you pick ' +
          'labels the active model cannot produce. Note: man-overboard detection ' +
          'requires "person", which only the COCO and archipelago models have. ' +
          'Leave all unchecked to detect everything.',
        items: {
          type: 'string',
          enum: ['person', 'vessel', 'buoy', 'debris', 'kayak', 'log',
                 'boat', 'sailboat', 'ship', 'speedboat', 'warship'],
        },
        uniqueItems: true,
        default: ['person', 'vessel', 'buoy'],
      },
      minConfidence: { type: 'number', title: 'Minimum detection confidence', default: 0.4, minimum: 0, maximum: 1 },
      maxTargets: {
        type: 'number',
        title: 'Maximum targets per frame',
        description: 'Caps YOLO detections before tracking/event generation. Lower values reduce workload in busy scenes.',
        default: 20,
        minimum: 1,
        maximum: 300,
      },
      minTargetRangeM: {
        type: 'number',
        title: 'Ignore detections closer than (m)',
        description: 'Drops any detected object whose estimated range is below this — own-hull artifacts and very-near clutter that swamp the frame and create phantom alerts. Filtered in the vision container, so too-close objects are removed from BOTH the target list and the annotated video overlay. Person is exempt (man-overboard must be seen up close); detections with no range estimate are kept. Set 0 to disable.',
        default: 8,
        minimum: 0,
      },
      minRangeConfidence: { type: 'number', title: 'Minimum range confidence to georeference', default: 0.3, minimum: 0, maximum: 1 },
      ownAisMinRangeM: {
        type: 'number',
        title: 'Ignore AIS contacts closer than (m)',
        description: 'Filters duplicate own-ship AIS entries before visual/AIS correlation. Set 0 to disable.',
        default: 25,
        minimum: 0,
      },
      ownNavMaxAgeS: {
        type: 'number',
        title: 'Own-ship nav max age (s)',
        description: 'SignalK keeps the last own-ship position/heading/SOG/COG long after the sensor stops updating. Ignore any of these values older than this so a frozen GPS/heading feed can’t (a) georeference targets to a stale fix, or (b) be read as zero own velocity and suppress a real collision (CPA) warning. Stale/missing own kinematics are treated as unknown, never as a stationary ship. Set 0 to disable the age check.',
        default: 5,
        minimum: 0,
      },
      aisMaxAgeS: {
        type: 'number',
        title: 'Ignore AIS contacts older than (s)',
        description: 'SignalK retains an AIS contact’s last-known position long after it stops transmitting. Ignore contacts whose position is older than this so a stale fix can’t (a) suppress a real dark-target alarm by false-matching a vessel that is no longer transmitting, or (b) feed a wrong CPA. Fail-closed: while the age check is on, a contact with no verifiable (parseable, recent) position timestamp is ignored too, and AIS COG/SOG older than this are dropped so they can’t feed CPA. Set 0 to disable the age check (then timestamp-less contacts are kept).',
        default: 120,
        minimum: 0,
      },
      darkTargetRangeM: { type: 'number', title: 'Dark-target alert range (m)', default: 800, minimum: 0 },
      correlationBearingDeg: { type: 'number', title: 'AIS correlation bearing tolerance (deg)', default: 8 },
      correlationRangeFrac: { type: 'number', title: 'AIS correlation range tolerance (fraction)', default: 0.4 },
      collisionTcpaS: { type: 'number', title: 'Collision warn TCPA (s)', default: 600 },
      collisionAlarmTcpaS: { type: 'number', title: 'Collision alarm TCPA (s)', default: 180 },
      collisionCpaM: { type: 'number', title: 'Collision CPA threshold (m)', default: 100, minimum: 0 },
      notifyHoldS: {
        type: 'number',
        title: 'Collision/dark-target notification hold (s)',
        description: 'Keep a collision or dark-target notification raised for at least this long after the condition clears, so a target hovering around a threshold (noisy monocular range) doesn’t flap the audible alarm on/off every cycle. Set 0 for no hold.',
        default: 10,
        minimum: 0,
      },
      mobMinConfidence: { type: 'number', title: 'MOB minimum confidence', default: 0.5, minimum: 0, maximum: 1 },
      mobPersistFrames: { type: 'number', title: 'MOB persistence (frames)', default: 3 },
      underwaySogMs: { type: 'number', title: 'Underway SOG threshold (m/s)', default: 1.0 },
      trackTimeoutS: { type: 'number', title: 'Track age-out timeout (s)', default: 5 },
      blipHoldS: {
        type: 'number',
        title: 'Chart target hold (s)',
        description: 'Keep a chart target this long after its track was last detected, so brief detection gaps (waves, occlusion) don’t drop it from the chart and break its fusion link. Nothing is republished while it is held: chartplotters see its last sighting age. After the hold its track is published as lost and it leaves the chart.',
        default: 15,
        minimum: 1,
      },
      eventMaxAgeS: {
        type: 'number',
        title: 'Detection event max age (s)',
        description: 'Reject detection events whose timestamp is older than this, so delayed, buffered or replayed frames can’t be treated as live and enter CPA/fusion history. Events with an invalid timestamp, or out-of-order frames older than the last one accepted for that camera, are always dropped. Keep this comfortably above normal network/processing latency. Set 0 to disable the absolute age check (the out-of-order guard stays active).',
        default: 10,
        minimum: 0,
      },
      processIntervalMs: { type: 'number', title: 'Processing cadence (ms)', default: 1000, minimum: 200 },
      enableAttitudeCompensation: {
        type: 'boolean',
        title: 'IMU horizon compensation',
        description: 'Forward the boat’s attitude (navigation.attitude roll/pitch, e.g. NMEA 2000 PGN 127257 from a heading/attitude sensor) to the vision container, which moves and tilts each camera’s calibrated horizon with trim, squat and heel. Without it, range is only right at the attitude the horizon was calibrated at. Enable only after recording the attitude at calibration in the container config (horizon_ref_pitch_deg / horizon_ref_roll_deg) and checking on the video overlay that the horizon line follows the real horizon when the boat heels and trims — a reversed sign doubles the error instead of removing it. If attitude goes missing or stale the container falls back to the uncompensated horizon.',
        default: false,
      },
      attitudeSmoothingS: {
        type: 'number',
        title: 'Attitude smoothing time constant (s)',
        description: 'Low-pass filter on pitch/roll before they reach the container. The default follows slow changes — moored vs underway trim, squat, planing, heel on a tack — while ignoring wave motion, which the network and camera latency would otherwise compensate out of phase. 0 sends the raw attitude (follows waves; only worthwhile on a low-latency, high-rate IMU).',
        default: 5,
        minimum: 0,
      },
      attitudeMaxAgeS: {
        type: 'number',
        title: 'Attitude max age (s)',
        description: 'Ignore navigation.attitude older than this (SignalK keeps the last value after the sensor goes quiet), so a frozen heel/trim is never applied. Set 0 to disable the age check.',
        default: 2,
        minimum: 0,
      },
      attitudeIntervalMs: {
        type: 'number',
        title: 'Attitude push cadence (ms)',
        description: 'How often the smoothed attitude is sent to the container. The container drops attitude it has not heard for 2 s, so this is capped at 1000 ms.',
        default: 200,
        minimum: 100,
        maximum: 1000,
      },
    },
  };
}

export function uiSchema(): object {
  return {
    'ui:order': [
      'containerUrl',
      'enableDetection',
      // Output: publish targets as synthetic AIS vessels.
      'enableVisualRadar',
      // Computation toggles.
      'enableCollision',
      'enableAisFusion',
      // …then the notification toggles.
      'enableMob',
      'notifyCollision',
      'notifyDarkTarget',
      'enableContextControl',
      'detectClasses',
      'minConfidence',
      'minTargetRangeM',
      'maxTargets',
      'ownAisMinRangeM',
      '*',
    ],
  };
}

// http/https only — guards the MJPEG/PTZ proxy (router.ts) from being pointed at
// a non-HTTP scheme (file:, etc.) by a bad config value.
function validContainerUrl(url: unknown): string {
  if (typeof url === 'string') {
    try {
      const u = new URL(url);
      if (u.protocol === 'http:' || u.protocol === 'https:') return url;
    } catch {
      /* fall through to default */
    }
  }
  return DEFAULT_CONFIG.containerUrl;
}

const clampMin = (v: number, min: number, fallback: number): number =>
  Number.isFinite(v) && v >= min ? v : fallback;

const clampRange = (v: number, min: number, max: number, fallback: number): number =>
  Number.isFinite(v) && v >= min && v <= max ? v : fallback;

export function withDefaults(partial: Partial<PluginConfig> | undefined): PluginConfig {
  const cfg = { ...DEFAULT_CONFIG, ...(partial || {}) };
  // Validate / clamp values the admin UI doesn't reliably enforce, so a bad
  // saved setting can't busy-loop the process or feed nonsense into the math.
  cfg.containerUrl = validContainerUrl(cfg.containerUrl);
  cfg.processIntervalMs = clampMin(cfg.processIntervalMs, 200, DEFAULT_CONFIG.processIntervalMs);
  // The container ages attitude out after 2 s (geometry.attitude_max_age_s), so
  // a slower push would flicker compensation on and off between samples.
  cfg.attitudeIntervalMs = clampRange(
    cfg.attitudeIntervalMs, 100, 1000, DEFAULT_CONFIG.attitudeIntervalMs);
  cfg.attitudeSmoothingS = clampMin(cfg.attitudeSmoothingS, 0, DEFAULT_CONFIG.attitudeSmoothingS);
  cfg.attitudeMaxAgeS = clampMin(cfg.attitudeMaxAgeS, 0, DEFAULT_CONFIG.attitudeMaxAgeS);
  cfg.trackTimeoutS = clampMin(cfg.trackTimeoutS, 0.1, DEFAULT_CONFIG.trackTimeoutS);
  cfg.blipHoldS = clampMin(cfg.blipHoldS, 1, DEFAULT_CONFIG.blipHoldS);
  cfg.collisionCpaM = clampMin(cfg.collisionCpaM, 0, DEFAULT_CONFIG.collisionCpaM);
  cfg.darkTargetRangeM = clampMin(cfg.darkTargetRangeM, 0, DEFAULT_CONFIG.darkTargetRangeM);
  cfg.aisMaxAgeS = clampMin(cfg.aisMaxAgeS, 0, DEFAULT_CONFIG.aisMaxAgeS);
  cfg.ownNavMaxAgeS = clampMin(cfg.ownNavMaxAgeS, 0, DEFAULT_CONFIG.ownNavMaxAgeS);
  cfg.notifyHoldS = clampMin(cfg.notifyHoldS, 0, DEFAULT_CONFIG.notifyHoldS);
  cfg.eventMaxAgeS = clampMin(cfg.eventMaxAgeS, 0, DEFAULT_CONFIG.eventMaxAgeS);
  cfg.minConfidence = clampRange(cfg.minConfidence, 0, 1, DEFAULT_CONFIG.minConfidence);
  // MOB is the most safety-critical path in the plugin and its persistence
  // counter is an integer frame count: a non-numeric saved value made every
  // `count >= mobPersistFrames` comparison false — man-overboard would never
  // fire, with nothing logged — and 0/negative fired on a single frame.
  cfg.mobPersistFrames = clampMin(
    Math.round(cfg.mobPersistFrames), 1, DEFAULT_CONFIG.mobPersistFrames);
  cfg.mobMinConfidence = clampRange(cfg.mobMinConfidence, 0, 1, DEFAULT_CONFIG.mobMinConfidence);
  cfg.collisionTcpaS = clampMin(cfg.collisionTcpaS, 0, DEFAULT_CONFIG.collisionTcpaS);
  cfg.collisionAlarmTcpaS = clampMin(
    cfg.collisionAlarmTcpaS, 0, DEFAULT_CONFIG.collisionAlarmTcpaS);
  return cfg;
}
