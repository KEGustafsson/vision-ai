// Marine Vision-AI SignalK plugin entrypoint.
//
// Consumes detection events from the YOLO vision container, enriches them
// with own-ship navigation, fuses with AIS, computes CPA/TCPA, raises
// notifications, and publishes the vision.* tree. Also serves a captain webapp
// and proxies the annotated video stream (see router.ts).

import { ContainerClient, ControlBody, HealthInfo } from './containerClient';
import { CpaEstimator } from './cpa';
import { EventStream } from './eventStream';
import { PluginConfig, schema, uiSchema, withDefaults } from './config';
import { collectAisContacts, dropAisMatch, fuse, isAisVessel } from './aisFusion';
import { enrichTarget } from './enrich';
import {
  AlarmCoordination,
  NOTIFICATION_SOURCE,
  NotificationManager,
  TrackLinks,
  degradedFaultKey,
  overriddenAisMatches,
} from './notifications';
import { ForeignAlarmWatch, othersAlarmedRefs } from './alarmCoordination';
import { Publisher } from './publisher';
import { SessionTokens, readSameAs, sensorTargetContext, sensorTargetId } from './sensorTargets';
import { readAttitude, readOwnShip } from './nav';
import { AttitudeSmoother, AttitudeWatch } from './attitude';
import { redactUrl, registerRoutes, SharedState } from './router';
import { ContainerHealth, containerDownMessage, describeError } from './containerStatus';
import { HostInfo, readHostInfo } from './hostInfo';
import { Plugin, ServerApp } from './skapp';
import { DetectionEvent, EnrichedTarget, LatLon } from './types';
import { isNight } from './geo';
import { expandLabels, labelAllowed, unproducibleLabels } from './labels';

export = function (app: ServerApp): Plugin {
  const pluginId = 'signalk-vision-ai';

  let cfg: PluginConfig = withDefaults(undefined);
  let client: ContainerClient | null = null;
  let stream: EventStream | null = null;
  let publisher: Publisher | null = null;
  let notifier: NotificationManager | null = null;
  let cpa: CpaEstimator | null = null;
  // Other producers' closest-approach alarms, re-checked as they are raised.
  const foreignAlarms = new ForeignAlarmWatch();
  let lastCycle: { all: EnrichedTarget[]; darkKeys: Set<string>; links: Map<string, string | null> } | null = null;
  let recheckQueued = false;
  let processTimer: NodeJS.Timeout | null = null;
  let syncTimer: NodeJS.Timeout | null = null;
  let attitudeTimer: NodeJS.Timeout | null = null;
  let attitudeSmoother: AttitudeSmoother | null = null;
  // One attitude push in flight at a time: at 5 Hz against a container that is
  // down, each request would otherwise wait out the 4 s client timeout and
  // twenty would pile up.
  let attitudeInFlight = false;
  // Availability transitions, so a missing/stale IMU is logged once, not per
  // push — and not at all while SignalK is still coming up after a restart.
  let attitudeWatch: AttitudeWatch | null = null;

  const targets = new Map<string, EnrichedTarget>();
  // Last cycle's AIS association (target key -> mmsi). Persisted across process
  // cycles so fuse() can keep a stable target on the same contact instead of
  // flapping its identity as the noisy monocular range wanders.
  let aisAssignment = new Map<string, string>();
  // The current event-stream connection's token; see forgetPreviousConnection.
  const sessionTokens = new SessionTokens();
  let session: string | null = null;
  const lastEventByCamera = new Map<string, DetectionEvent>();
  const frameCount = new Map<string, number>();
  let activeCamera = 'forward';
  let modeHint: string | null = null;
  let lastStatsAt = 0;
  // Live master on/off. Seeded from the persisted config in start(), but the
  // captain webapp can flip it at runtime (see router POST /detection). Held
  // here (not in cfg) so a live toggle isn't reverted by the next sync.
  let detectionEnabled = true;
  let maxTargets = cfg.maxTargets;
  // Reachability of the container for the webapp's setup guide; replaced on
  // every start so a new containerUrl starts from "not checked yet".
  let health = new ContainerHealth(cfg.containerUrl);
  // Read once: the hardware does not change while the server runs.
  let hostInfo: HostInfo | null = null;

  const shared: SharedState = {
    get targets() {
      return [...targets.values()];
    },
    get ownShip() {
      return readOwnShip(app, cfg.ownNavMaxAgeS);
    },
    get system() {
      return {
        activeCamera,
        cameras: [...lastEventByCamera.keys()],
        detectionEnabled,
        maxTargets,
      };
    },
    get container() {
      return health.snapshot();
    },
    host() {
      if (!hostInfo) hostInfo = readHostInfo();
      return hostInfo;
    },
    setDetection(on: boolean) {
      detectionEnabled = on;
      if (!on) {
        // Detection switched OFF by the operator: the chart must not keep
        // showing vision contacts nobody is watching anymore. Withdraw every
        // sensor target immediately (reset() publishes each one's track as
        // lost) instead of letting them age out through blipHoldS, and drop
        // the target list so the REST API / captain webapp agree. Detection
        // back ON simply repopulates from fresh events.
        targets.clear();
        if (publisher) publisher.reset();
        // Nor may a re-check between cycles alarm the withdrawn targets.
        lastCycle = null;
      }
      // Push immediately so the webapp toggle takes effect without waiting for
      // the next periodic sync.
      void syncContainer();
    },
    setMaxTargets(value: number) {
      // Only the container's per-frame detection cap; the plugin's target list
      // keeps every tracked target (recently-seen but not currently-active ones
      // included) so the captain view can show them all.
      maxTargets = value;
      void syncContainer();
    },
    client: () => client,
  };

  // Per-camera timestamp (ms) of the last event accepted, to drop out-of-order /
  // replayed frames whose timestamp is not newer than the last one we took.
  const lastEventTsByCamera = new Map<string, number>();

  // --- Ingest: cheap, runs per WebSocket frame ---
  // Only update the target map here; the heavy fusion/CPA/notify/publish work
  // is debounced to a fixed cadence in processCycle() so it doesn't scale with
  // (and flap at) the camera frame rate. Tracked detections are keyed by
  // camera.stable_id (falling back to the recycled camera.track_id for older
  // containers); untracked boxes are dropped (no stable key for CPA/fusion
  // persistence) EXCEPT untracked person-in-water, which is a man-overboard
  // candidate too important to discard (see below).
  function handleEvent(ev: DetectionEvent): void {
    // Detection is off: drop events entirely. The container tears its pipeline
    // down when disabled, but frames already in flight (or arriving before the
    // /control push lands) must not repopulate a target — setDetection(false)
    // just wiped the map and withdrew every chart target.
    if (!detectionEnabled) return;
    // eventStream already rejected invalid/over-age timestamps; here we enforce
    // monotonic per-camera ordering so a buffered burst of older-but-not-stale
    // frames can't rewind a track's position into CPA/fusion history. Use the
    // event time (not arrival time) so freshness reflects when the frame was
    // actually captured.
    const evTs = Date.parse(ev.timestamp);
    if (!Number.isFinite(evTs)) return; // belt-and-braces; eventStream filters these
    const nowMs = Date.now();
    const prevTs = lastEventTsByCamera.get(ev.camera);
    // Drop out-of-order / replayed frames — but never order against a
    // last-accepted time that is itself in the future. The container and
    // SignalK are separate clocks (often RTC-less, stepped by GPS/chrony after
    // boot): one future-dated frame would otherwise become a high-water mark
    // that silently starves every real frame until wall-clock catches up.
    if (prevTs !== undefined && evTs <= prevTs && prevTs <= nowMs) return;
    lastEventTsByCamera.set(ev.camera, evTs);

    lastEventByCamera.set(ev.camera, ev);
    frameCount.set(ev.camera, (frameCount.get(ev.camera) ?? 0) + 1);
    // Evaluate own-ship freshness against the frame's capture time, not delivery
    // time, so georeferencing uses the nav that was current when the frame was
    // shot and a lagged-but-accepted frame doesn't null otherwise-valid nav just
    // because delivery was slow. Clamp to now: nav ages are measured on
    // SignalK's clock, so a container clock running ahead would otherwise make
    // every current nav value read as older than ownNavMaxAgeS and null the
    // whole own-ship state — no georeferencing, no fusion, no CPA — silently.
    // The same clamp keeps a future capture time out of lastSeen, where it
    // would hold a departed track past its age-out.
    const seenAt = Math.min(evTs, nowMs);
    const own = readOwnShip(app, cfg.ownNavMaxAgeS, seenAt);
    // "vessel" also admits boat/sailboat/ship/... — the same expansion the
    // container filters on (labels.ts).
    const allowed = expandLabels(cfg.detectClasses);

    // `targets` is optional in the wire contract (default empty list); guard so a
    // valid event that omits it can't throw in this per-frame hot path.
    for (const raw of ev.targets ?? []) {
      // NB: do NOT re-filter by raw.confidence here. The container is the single
      // source of truth for what to surface — its stabilizer keeps a track shown
      // via EMA/hysteresis/coasting even when the per-frame confidence dips below
      // the threshold (and context control may lower that threshold at night).
      // Re-gating on raw.confidence would drop exactly those stabilized tracks,
      // so they'd appear on the video overlay but never in the list. The
      // operator's minConfidence is enforced on the container (syncContainer).
      if (!labelAllowed(allowed, raw.label)) continue;
      // NB: minimum-range filtering (minTargetRangeM) is done in the container
      // (pushed via syncContainer), so events already exclude too-close objects
      // from both the target list AND the annotated overlay.
      if (raw.track_id === null) {
        // Untracked detection: normally dropped (no stable id to persist across
        // frames). EXCEPTION: an untracked person-in-water is a MOB candidate, so
        // route it through with a per-camera stable key ("mob-anon") instead of
        // enrich's churning anon-x-y key — that lets the MOB persistence counter
        // accumulate across frames and fire even without a track id. Non-MOB
        // untracked boxes stay excluded from the AIS/CPA path.
        if (!raw.is_person_in_water) continue;
        const t = enrichTarget(raw, ev.camera, own, cfg, seenAt);
        t.key = `${ev.camera}.mob-anon`;
        t.session = session ?? undefined;
        targets.set(t.key, t);
        continue;
      }
      const t = enrichTarget(raw, ev.camera, own, cfg, seenAt);
      // A coasted frame is the container's prediction: the last real
      // detection stays the one the chart ages from.
      t.observedAt = t.coasting ? targets.get(t.key)?.observedAt : seenAt;
      t.session = session ?? undefined;
      targets.set(t.key, t);
    }
    pruneLabelSelection();
  }

  function pruneLabelSelection(): void {
    const allowed = expandLabels(cfg.detectClasses);
    if (allowed === null) return;
    for (const [key, t] of targets) {
      if (!labelAllowed(allowed, t.label)) targets.delete(key);
    }
  }

  // --- Process: fixed cadence, does the expensive correlated work ---
  function processCycle(): void {
    const now = Date.now();
    const own = readOwnShip(app, cfg.ownNavMaxAgeS, now);

    // Age out stale tracks first so downstream sees only live targets. When
    // visual radar is on, retain at least the publisher's hold window —
    // blipHoldS with the same two-process-cycle floor as publisher activeMs —
    // so a held chart target survives the detection gap it is masking
    // (MOB/notification logic already guards against retained-but-stale
    // tracks re-counting).
    const timeoutMs = Math.max(
      cfg.trackTimeoutS * 1000,
      cfg.enableVisualRadar ? Math.max(cfg.blipHoldS * 1000, cfg.processIntervalMs * 2) : 0
    );
    for (const [key, t] of [...targets]) {
      if (now - t.lastSeen > timeoutMs) targets.delete(key);
    }
    pruneLabelSelection();
    const all = [...targets.values()];

    // The fusion links as they stand now, read once: CPA and every alarm
    // decision until the next cycle, re-checks included, use the same links,
    // so no alarm names a vessel its assessment was not made for.
    const links = readLinks(all);
    let darkKeys = new Set<string>();
    let aisCount = 0;
    // Scanning every vessel in the SignalK model (hundreds in a busy harbour)
    // costs a haversine + bearing each, so skip it entirely when there is
    // nothing to correlate — the common case at sea is no visual target at all.
    if (cfg.enableAisFusion && all.length > 0) {
      const contacts = collectAisContacts(
        app.getPath('vessels'), own, cfg.ownAisMinRangeM, cfg.aisMaxAgeS * 1000, now);
      const res = fuse(all, contacts, cfg, aisAssignment);
      aisAssignment = res.assignment;
      const overridden = overriddenAisMatches(all, trackLinks(links));
      // Where a fusion link names a different vessel than this plugin's own
      // match, the link wins before CPA, so no collision assessment is made
      // from one vessel's AIS kinematics and raised under another's name: the
      // track falls back to its own camera observation.
      for (const t of all) if (overridden.has(t.key)) dropAisMatch(t);
      // Without an own-ship position there are no AIS contacts to compare
      // against (collectAisContacts returns nothing), so a "no AIS match" result
      // says nothing about the target. Same reasoning as the bearing gate in
      // fuse(): don't raise dark-target alerts a lost fix made unfalsifiable.
      darkKeys = own.position ? new Set(res.darkTargetKeys) : new Set<string>();
      aisCount = res.aisCorrelatedCount - overridden.size;
    } else if (aisAssignment.size > 0) {
      // Nothing to correlate — fusion off, or no visual target at all. Drop the
      // hysteresis state so a later cycle starts from live associations instead
      // of target→MMSI mappings nothing has maintained (their target keys are
      // gone in the no-targets case anyway).
      aisAssignment = new Map<string, string>();
    }

    if (cfg.enableCollision && cpa) cpa.update(all, own, cfg, now);
    // Publish before alarming, so an alarm names a target the chart already has.
    if (publisher) {
      publisher.publishTargets(all, now);
      if (cfg.enableAisFusion) publisher.publishFusionSummary(darkKeys.size, aisCount);
    }
    if (notifier) notifier.evaluate(all, darkKeys, now, alarmCoordination(all, links));
    lastCycle = { all, darkKeys, links };

    publishSystemStats(now);
  }

  /** Re-run the alarm decisions on the last cycle's targets as soon as another
   * producer raises or clears an alarm, so a boat is never alarmed twice, or
   * not at all, for the rest of the cycle. Deferred a tick so the server has applied the delta to the model
   * the coordination reads. */
  function recheckAlarms(): void {
    if (recheckQueued) return;
    recheckQueued = true;
    setImmediate(() => {
      recheckQueued = false;
      if (!notifier || !lastCycle) return;
      try {
        const { all, darkKeys, links } = lastCycle;
        notifier.evaluate(all, darkKeys, Date.now(), alarmCoordination(all, links));
      } catch (e) {
        app.error(`vision-ai: alarm re-check failed: ${e}`);
      }
    });
  }

  /** The context a target is published under, or null. */
  function publishedContext(t: EnrichedTarget): string | null {
    const id = sensorTargetId(t);
    const context = id === null ? null : sensorTargetContext(id);
    return context !== null && publisher?.isPublished(context) ? context : null;
  }

  /** The fusion link on each published target, read from the model now. A
   * target published later in the cycle is new and has none yet. */
  function readLinks(all: EnrichedTarget[]): Map<string, string | null> {
    const links = new Map<string, string | null>();
    for (const t of all) {
      const context = publishedContext(t);
      if (context !== null) links.set(context, readSameAs(app, context));
    }
    return links;
  }

  /** Which targets are on the chart, and the fusion links read for them. */
  function trackLinks(links: Map<string, string | null>): TrackLinks {
    return { publishedContext, sameAs: (context) => links.get(context) ?? null };
  }

  /** What the notifier needs to alarm each boat once: which targets are on
   * the chart, their fusion links, and what other plugins already alarm. */
  function alarmCoordination(all: EnrichedTarget[], links: Map<string, string | null>): AlarmCoordination {
    return {
      ...trackLinks(links),
      isAisVessel: (context) => {
        if (!context.startsWith('vessels.')) return false;
        try {
          return isAisVessel(context.slice('vessels.'.length), app.getPath(context));
        } catch {
          return false;
        }
      },
      // Read only when there is a boat that could be alarmed.
      othersAlarmed:
        all.length > 0 ? othersAlarmedRefs(app, NOTIFICATION_SOURCE) : new Set<string>(),
    };
  }

  function publishSystemStats(now: number): void {
    if (!publisher) return;
    const perCameraCounts: Record<string, number> = {};
    for (const cam of lastEventByCamera.keys()) {
      perCameraCounts[cam] = [...targets.values()].filter((t) => t.camera === cam).length;
    }
    // Inference FPS over the actual elapsed window (not a hardcoded interval).
    let totalFrames = 0;
    for (const [, c] of frameCount) totalFrames += c;
    const elapsedS = lastStatsAt ? Math.max((now - lastStatsAt) / 1000, 1e-3) : 1;
    const fps = totalFrames / elapsedS;
    frameCount.clear();
    lastStatsAt = now;

    const sample = lastEventByCamera.get(activeCamera) ?? [...lastEventByCamera.values()][0];
    publisher.publishSystem({
      activeCamera,
      mode: modeHint ?? undefined,
      backend: sample?.inference.backend,
      inferenceFps: fps,
      horizonY: sample?.horizon_y ?? null,
      // Only with the feature on: without an IMU the published tree stays as it was.
      attitudeCompensated:
        cfg.enableAttitudeCompensation && sample ? sample.attitude_compensated === true : undefined,
      perCameraCounts,
    });
    // While the container is down the admin shows the outage (set as the
    // plugin's error in checkHealth); a green "0 targets" here would read as
    // a healthy, empty sea.
    if (app.setPluginStatus && !containerDownActive) {
      app.setPluginStatus(
        `${targets.size} targets, ${fps.toFixed(1)} fps, active=${activeCamera}`
      );
    }
  }

  // IMU horizon compensation: read navigation.attitude, low-pass it, and push it
  // to the container, which moves/tilts each camera's horizon with it. When the
  // attitude is missing or stale nothing is sent and the container falls back to
  // the uncompensated horizon once its copy ages out (geometry.attitude_max_age_s).
  function pushAttitude(): void {
    const c = client;
    const smoother = attitudeSmoother;
    const watch = attitudeWatch;
    if (!c || !smoother || !watch) return;
    const now = Date.now();
    const att = smoother.update(readAttitude(app, cfg.attitudeMaxAgeS, now), now);
    const navFlowing = () => {
      const own = readOwnShip(app, cfg.ownNavMaxAgeS, now);
      return own.position !== null || own.headingTrue !== null;
    };
    switch (watch.update(att !== null, navFlowing, now)) {
      case 'arrived':
        app.debug('vision-ai: navigation.attitude received — horizon compensation active');
        break;
      case 'never-arrived':
        app.error(
          'vision-ai: no navigation.attitude (pitch/roll) received since start — ' +
            'camera horizons are not compensated for trim/heel'
        );
        break;
      case 'lost':
        app.error(
          'vision-ai: navigation.attitude (pitch/roll) missing or stale — ' +
            'camera horizons are not compensated for trim/heel'
        );
        break;
      case 'resumed':
        app.debug('vision-ai: navigation.attitude available again — horizon compensation resumed');
        break;
    }
    if (!att || attitudeInFlight) return;
    attitudeInFlight = true;
    c.attitude({ pitch_rad: att.pitch, roll_rad: att.roll })
      .catch((e) => app.debug(`vision-ai: attitude push failed: ${e}`))
      .finally(() => {
        attitudeInFlight = false;
      });
  }

  // Push runtime settings to the container. Always syncs the operator's
  // object-type selection (so it survives a container restart even with context
  // control off); when context control is on it also picks the active camera
  // and a day/night confidence. Re-run on a timer so a restarted container
  // re-learns the settings.
  async function syncContainer(): Promise<void> {
    const c = client;
    if (!c) return;
    // Always carry the master on/off and the object-type selection so a
    // restarted container re-learns both even when context control is off.
    const body: ControlBody = {
      labels: cfg.detectClasses,
      enabled: detectionEnabled,
      max_targets: maxTargets,
      // The container does the minimum-range filtering EARLY (events + overlay);
      // this is the single source of truth, pushed so it survives a restart.
      min_target_range_m: cfg.minTargetRangeM,
      // Always push the confidence threshold so the container (and its stabilizer)
      // gates at the operator's value even when context control is off. The
      // context-control block below overrides it with the night-lowered value.
      confidence: cfg.minConfidence,
    };
    let nextCamera: string | null = null;
    let nextModeHint: string | null = null;
    if (cfg.enableContextControl) {
      const own = readOwnShip(app, cfg.ownNavMaxAgeS);
      const underway = (own.sog ?? 0) >= cfg.underwaySogMs;
      const night = isNightNow(own.position);
      // Underway: watch ahead. Low speed (docking/manoeuvring): watch astern.
      nextCamera = underway ? 'forward' : 'aft';
      nextModeHint = underway ? 'underway' : 'docking';
      body.active_camera = nextCamera;
      body.mode_hint = nextModeHint;
      // Night: lower the threshold by 0.1 to catch dimmer targets, floored at
      // 0.25 — but never RAISE it above the operator's day value (an operator
      // who set e.g. 0.2 already asked for higher sensitivity than the floor).
      body.confidence = night
        ? Math.max(Math.min(cfg.minConfidence, 0.25), cfg.minConfidence - 0.1)
        : cfg.minConfidence;
    }
    try {
      await c.control(body);
      // The plugin was stopped (or restarted with a new client) while the
      // request was in flight: its outcome belongs to the old instance.
      if (client !== c) return;
      // Only reflect a camera switch locally once the container accepted it.
      if (nextCamera) {
        activeCamera = nextCamera;
        modeHint = nextModeHint;
      }
    } catch (e) {
      app.debug(`vision-ai: container sync failed: ${e}`);
    }
  }

  // Night lowers the detection threshold, so it has to mean "dark here", not
  // "late on the server's clock". A boat computer commonly runs UTC and the
  // vessel crosses time zones; at Baltic latitudes the hour rule is wrong in
  // both directions — the sun is still up at 23:00 in June (the threshold drops
  // while it is broad daylight) and it is dark by 16:00 in December (dim
  // targets go unhelped). Fall back to the hour only with no position.
  function isNightNow(position: LatLon | null, at: Date = new Date()): boolean {
    if (position) return isNight(position, at);
    const hour = at.getHours();
    return hour < 6 || hour >= 21;
  }

  let lastMismatchSig: string | null = null;
  // Transition tracking for the container health notifications so we emit on
  // change only, not every 5s poll cycle.
  let containerDownActive = false;
  // Degraded is tracked twice: the fault (which cameras, which causes) decides
  // when to log, the full text decides when to refresh the notification.
  let lastDegradedSig: string | null = null;
  let lastDegradedDetail: string | null = null;

  /**
   * Drop everything tracked over the previous event-stream connection. Track
   * serials (`stable_id`) are unique within one container session only, and a
   * container restart always drops the connection, so every new connection may
   * be a new session whose serials start over. Its targets are withdrawn from
   * the chart (track lost) and their CPA and AIS history forgotten before the
   * first event on the new connection, so a new boat that receives a reused
   * serial starts as a new target. The new connection also gets a new session
   * token, which goes into every target id, so its targets never reuse an old
   * context: a consumer that reads the model on a timer and missed the
   * withdrawal still cannot mistake a new boat for an old one. A reconnect
   * within one container session costs only a fresh start for its tracks.
   */
  function forgetPreviousConnection(): void {
    session = sessionTokens.next(Date.now());
    if (targets.size > 0) {
      app.debug('vision-ai: event stream (re)connected — dropping the previous connection\'s targets');
    }
    targets.clear();
    // A re-check must not replay the previous connection's targets.
    lastCycle = null;
    aisAssignment = new Map<string, string>();
    lastEventTsByCamera.clear();
    if (cpa) cpa.reset();
    if (publisher) publisher.reset();
    // Per-track MOB counts restart too: a reused key on the new connection is
    // a different sighting. A raised MOB alarm keeps its hold.
    if (notifier) notifier.forgetTracks();
  }

  async function checkHealth(): Promise<void> {
    const c = client;
    if (!c || !notifier) return;
    let info: HealthInfo;
    const h = health;
    try {
      info = await c.health();
    } catch (e) {
      // Stopped mid-poll: don't re-raise a notification clearAll() just retracted.
      if (client !== c || !notifier) return;
      h.markDown(e);
      // Container unreachable supersedes any status-derived alert: clear a
      // previously-latched degraded/label warning so it can't linger
      // contradicting the containerDown alarm through a sustained outage.
      if (lastDegradedSig !== null) {
        lastDegradedSig = null;
        lastDegradedDetail = null;
        notifier.clearContainerDegraded();
      }
      if (lastMismatchSig !== null) {
        lastMismatchSig = null;
        notifier.clearLabelMismatch();
      }
      // Container unreachable: the vision sensor is offline. Raise once on the
      // down transition; the poll keeps running and clears it on recovery.
      if (!containerDownActive) {
        containerDownActive = true;
        const msg = containerDownMessage(redactUrl(cfg.containerUrl));
        notifier.setContainerDown(msg);
        if (app.setPluginError) app.setPluginError(msg);
        app.error(`vision-ai: ${msg} (${describeError(e)})`);
      }
      return;
    }
    if (client !== c || !notifier) return;
    h.markUp();
    if (containerDownActive) {
      containerDownActive = false;
      notifier.clearContainerDown();
      // The next process cycle puts the normal status back.
      if (app.setPluginStatus) app.setPluginStatus('Vision container connected');
      app.debug('vision-ai: container reachable again');
    }

    // Degraded: container is up but reporting a camera stall or pipeline
    // restart (app/api/rest.py sets status="degraded"). Surface the detail.
    if (info.status === 'degraded') {
      const parts: string[] = [];
      const errs = info.camera_errors ?? {};
      for (const [cam, err] of Object.entries(errs)) parts.push(`${cam}: ${err}`);
      if (info.pipeline_restarts) {
        parts.push(
          `pipeline restarted ${info.pipeline_restarts}x` +
            (info.pipeline_last_error ? ` (${info.pipeline_last_error})` : '')
        );
      }
      const detail = parts.length ? parts.join('; ') : 'unspecified';
      const msg = `Vision container degraded — ${detail}.`;
      if (detail !== lastDegradedDetail) {
        // Keep the operator's notification current, stall age included.
        lastDegradedDetail = detail;
        notifier.setContainerDegraded(msg);
      }
      // Log only when the fault changes. The stall age is a live counter, so
      // logging on every text change wrote a line per poll for as long as a
      // camera stayed down: 22 lines for one 110 s outage on the boat, some
      // 17,000 a day for a dome that stays dead.
      const sig = degradedFaultKey(detail);
      if (sig !== lastDegradedSig) {
        lastDegradedSig = sig;
        app.error(`vision-ai: ${msg}`);
      }
    } else if (lastDegradedSig !== null) {
      lastDegradedSig = null;
      lastDegradedDetail = null;
      notifier.clearContainerDegraded();
    }

    const modelLabels = info.model_labels;
    if (!modelLabels || modelLabels.length === 0) {
      if (lastMismatchSig !== null) {
        lastMismatchSig = null;
        notifier.clearLabelMismatch();
      }
      return; // old container, skip
    }

    const selected = cfg.detectClasses;
    if (selected.length === 0) {
      if (lastMismatchSig !== null) {
        lastMismatchSig = null;
        notifier.clearLabelMismatch();
      }
      return; // "all" — always valid
    }

    // "vessel" is producible by a model that emits only vessel subtypes (archipelago).
    const invalid = unproducibleLabels(selected, modelLabels);
    if (invalid.length > 0) {
      const sig = `${info.model ?? 'unknown'}|${invalid.sort().join(',')}`;
      if (sig === lastMismatchSig) return;
      lastMismatchSig = sig;
      const msg =
        `Detection model "${info.model ?? 'unknown'}" cannot produce: ${invalid.join(', ')}. ` +
        `It supports: ${modelLabels.join(', ')}. ` +
        'Uncheck invalid labels in the plugin settings or switch the container model.';
      notifier.setLabelMismatch(msg);
      app.error(`vision-ai: ${msg}`);
    } else if (lastMismatchSig !== null) {
      lastMismatchSig = null;
      notifier.clearLabelMismatch();
    }
  }

  return {
    id: pluginId,
    name: 'Marine Vision-AI',
    description:
      'YOLO visual radar: georeferenced targets, AIS fusion / dark-target ' +
      'alerts, man-overboard and collision (CPA/TCPA) detection.',
    schema,
    uiSchema,

    start(settings: Partial<PluginConfig>) {
      cfg = withDefaults(settings);
      detectionEnabled = cfg.enableDetection;
      maxTargets = cfg.maxTargets;
      client = new ContainerClient(cfg.containerUrl);
      health = new ContainerHealth(cfg.containerUrl);
      publisher = new Publisher(app, pluginId, cfg);
      notifier = new NotificationManager(app, pluginId, cfg);
      cpa = new CpaEstimator();
      foreignAlarms.start(app, NOTIFICATION_SOURCE, recheckAlarms);

      stream = new EventStream(
        client.wsUrl(),
        handleEvent,
        {
          debug: (m, ...a) => app.debug(m, ...a),
          error: (m) => app.error(m),
        },
        (version) => {
          if (!notifier) return;
          if (version === null) {
            notifier.clearSchemaMismatch();
          } else {
            notifier.setSchemaMismatch(
              `Vision container speaks event schema ${version}, but this plugin ` +
              `understands 1.x. Update the plugin or the container so they match — ` +
              `events are being ignored until then.`
            );
          }
        },
        () => cfg.eventMaxAgeS * 1000,
        (stale) => {
          if (!notifier) return;
          if (stale) {
            notifier.setStaleEvents(
              `Vision detection events are arriving older than ${cfg.eventMaxAgeS}s and ` +
              `are being ignored — detection is effectively offline. Check the vision ` +
              `container, the network link, and clock sync between the container and SignalK.`
            );
          } else {
            notifier.clearStaleEvents();
          }
        },
        { onConnected: forgetPreviousConnection }
      );
      stream.start();

      lastStatsAt = Date.now();
      // Timer callbacks run outside any caller's try/catch: an unguarded throw
      // here is an uncaughtException (and an unhandled rejection in the async
      // pair below), which takes down the whole SignalK server — not just this
      // plugin. Log and keep the timer running instead.
      processTimer = setInterval(() => {
        try {
          processCycle();
        } catch (e) {
          app.error(`vision-ai: process cycle failed: ${e}`);
        }
      }, cfg.processIntervalMs);
      // Always sync (the object-type selection must reach the container even
      // when context control is off); push once now, then keep it in sync.
      // The container health check (reachability, degraded status, model
      // labels) runs once on start and then every sync cycle.
      const guard = (p: Promise<void>) =>
        void p.catch((e) => app.error(`vision-ai: container poll failed: ${e}`));
      guard(syncContainer());
      guard(checkHealth());
      syncTimer = setInterval(() => {
        guard(syncContainer());
        guard(checkHealth());
      }, 5000);
      if (cfg.enableAttitudeCompensation) {
        attitudeSmoother = new AttitudeSmoother(cfg.attitudeSmoothingS);
        attitudeWatch = new AttitudeWatch(Date.now());
        attitudeTimer = setInterval(() => {
          try {
            pushAttitude();
          } catch (e) {
            app.error(`vision-ai: attitude push failed: ${e}`);
          }
        }, cfg.attitudeIntervalMs);
      }
      app.debug(`vision-ai: started, container=${cfg.containerUrl}`);
    },

    stop() {
      if (processTimer) clearInterval(processTimer);
      if (syncTimer) clearInterval(syncTimer);
      if (attitudeTimer) clearInterval(attitudeTimer);
      processTimer = syncTimer = attitudeTimer = null;
      attitudeSmoother = null;
      attitudeInFlight = false;
      attitudeWatch = null;
      if (stream) stream.stop();
      foreignAlarms.stop();
      lastCycle = null;
      if (notifier) notifier.clearAll();
      if (publisher) publisher.reset();
      if (cpa) cpa.reset();
      // Abort whatever is still in flight, then drop the instances: a request
      // that resolves after stop() (see the identity checks in syncContainer /
      // checkHealth) must not publish, notify, or land a pre-restart /control
      // body on the container behind the restarted plugin's own push.
      if (client) client.close();
      client = publisher = notifier = cpa = null;
      targets.clear();
      aisAssignment = new Map<string, string>();
      lastEventByCamera.clear();
      lastEventTsByCamera.clear();
      frameCount.clear();
      activeCamera = 'forward';
      modeHint = null;
      maxTargets = cfg.maxTargets;
      lastStatsAt = 0;
      lastMismatchSig = null;
      containerDownActive = false;
      health = new ContainerHealth(cfg.containerUrl);
      lastDegradedSig = null;
      lastDegradedDetail = null;
      stream = null;
    },

    registerWithRouter(router: any) {
      registerRoutes(router, shared, () => cfg);
    },

    statusMessage() {
      return `${targets.size} targets tracked`;
    },
  };
};
