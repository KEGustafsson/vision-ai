// The operator's object-type selection (detectClasses) against models that
// name vessels by subtype. The archipelago model emits boat/sailboat/ship and
// never the literal "vessel", so an exact-match filter on the default selection
// (person, vessel, buoy) silently dropped every vessel it saw — no collision or
// dark-target input at all.

import { afterEach, describe, expect, it } from 'vitest';
import { AddressInfo } from 'net';
import { createServer, Server } from 'http';
import { WebSocketServer, WebSocket } from 'ws';
import createPlugin from '../src/index';
import { withDefaults } from '../src/config';
import { Delta, Plugin, ServerApp } from '../src/skapp';
import { VESSEL_SUBTYPES, expandLabels, labelAllowed, unproducibleLabels } from '../src/labels';

const ARCHIPELAGO_LABELS = ['boat', 'buoy', 'person', 'sailboat', 'ship'];
const COCO_LABELS = ['buoy', 'person', 'vessel'];

describe('expandLabels / labelAllowed', () => {
  it('the default selection admits every archipelago vessel', () => {
    const allowed = expandLabels(['person', 'vessel', 'buoy']);
    for (const l of ['person', 'vessel', 'buoy', 'boat', 'sailboat', 'ship', 'speedboat', 'warship']) {
      expect(labelAllowed(allowed, l), l).toBe(true);
    }
    // Kayak is its own selectable type, not a vessel subtype.
    for (const l of ['kayak', 'debris', 'log']) expect(labelAllowed(allowed, l), l).toBe(false);
  });

  it('a subtype selected without "vessel" still filters exactly', () => {
    const allowed = expandLabels(['ship']);
    expect(labelAllowed(allowed, 'ship')).toBe(true);
    expect(labelAllowed(allowed, 'boat')).toBe(false);
    expect(labelAllowed(allowed, 'vessel')).toBe(false);
  });

  it('an empty selection admits everything', () => {
    const allowed = expandLabels([]);
    expect(allowed).toBeNull();
    for (const l of ['boat', 'kayak', 'class_42']) expect(labelAllowed(allowed, l)).toBe(true);
  });

  it('does not mutate the selection', () => {
    const sel = ['vessel'];
    expandLabels(sel);
    expect(sel).toEqual(['vessel']);
    expect(VESSEL_SUBTYPES).not.toContain('kayak');
  });
});

describe('unproducibleLabels (model/label mismatch check)', () => {
  it('"vessel" is producible by a model that only emits vessel subtypes', () => {
    expect(unproducibleLabels(['person', 'vessel', 'buoy'], ARCHIPELAGO_LABELS)).toEqual([]);
    expect(unproducibleLabels(['vessel'], ['boat', 'buoy', 'kayak', 'sailboat'])).toEqual([]);
    expect(unproducibleLabels(['vessel'], COCO_LABELS)).toEqual([]);
  });

  it('still flags labels the model cannot produce', () => {
    expect(unproducibleLabels(['vessel', 'debris'], ARCHIPELAGO_LABELS)).toEqual(['debris']);
    expect(unproducibleLabels(['ship'], COCO_LABELS)).toEqual(['ship']);
    expect(unproducibleLabels(['vessel', 'person'], ['buoy', 'debris', 'log'])).toEqual(['vessel', 'person']);
  });
});

// ── The whole plugin against a local fake container ─────────────────────────

function until(cond: () => boolean, timeoutMs = 6000): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  return new Promise((resolve, reject) => {
    const tick = () => {
      if (cond()) return resolve();
      if (Date.now() > deadline) return reject(new Error('condition not met in time'));
      setTimeout(tick, 10);
    };
    tick();
  });
}

class FakeApp implements ServerApp {
  deltas: Delta[] = [];
  handleMessage(_id: string, delta: Delta): void { this.deltas.push(delta); }
  getSelfPath(path: string): any {
    const now = new Date().toISOString();
    const values: Record<string, unknown> = {
      'navigation.position': { latitude: 60, longitude: 25 },
      'navigation.headingTrue': 0,
      'navigation.speedOverGround': 0,
      'navigation.courseOverGroundTrue': 0,
    };
    return path in values ? { value: values[path], timestamp: now } : undefined;
  }
  getPath(): any { return undefined; }
  debug(): void {}
  error(): void {}
  targetContexts(): string[] {
    return [...new Set(this.deltas.map((d) => String(d.context)).filter((c) => c.startsWith('targets.')))];
  }
  notification(path: string): any {
    for (let i = this.deltas.length - 1; i >= 0; i--) {
      for (const u of this.deltas[i].updates) {
        for (const v of u.values ?? []) if (v.path === path) return v.value;
      }
    }
    return undefined;
  }
}

// One archipelago frame: three vessels by subtype plus a buoy and a log.
function archipelagoEvent(): string {
  const target = (n: number, label: string, cls: number, bearingDeg: number) => ({
    track_id: 10 + n, stable_id: n, label, coco_class: cls, confidence: 0.9,
    bbox: { x: 10 + 50 * n, y: 20, w: 30, h: 40 }, is_person_in_water: false,
    geometry: { relative_bearing_deg: bearingDeg, range_m: 400, range_method: 'horizon', range_confidence: 0.7 },
    pixel_velocity: { vx: 0, vy: 0 }, first_seen: null, age_frames: 3, coasting: false,
  });
  return JSON.stringify({
    schema_version: '1.0',
    camera: 'forward',
    timestamp: new Date().toISOString(),
    frame_seq: 1,
    frame_size: { w: 1280, h: 960 },
    horizon_y: 350,
    inference: { backend: 'mock', latency_ms: 1 },
    calibration_status: 'auto',
    targets: [
      target(1, 'boat', 95, -20),
      target(2, 'sailboat', 96, -5),
      target(3, 'ship', 97, 10),
      target(4, 'buoy', 98, 25),
      target(5, 'log', 86, 40),
    ],
  });
}

describe('plugin — archipelago model with the default object-type selection', () => {
  let plugin: Plugin | null = null;
  let http: Server | null = null;
  let wss: WebSocketServer | null = null;

  afterEach(async () => {
    plugin?.stop();
    for (const c of wss?.clients ?? []) c.terminate();
    await new Promise<void>((r) => (wss ? wss.close(() => r()) : r()));
    await new Promise<void>((r) => (http ? http.close(() => r()) : r()));
    plugin = null;
    http = null;
    wss = null;
  });

  async function run(settings: Record<string, unknown>): Promise<{ app: FakeApp; healthPolls: () => number }> {
    let polls = 0;
    http = createServer((req, res) => {
      res.setHeader('content-type', 'application/json');
      if (req.url === '/health') {
        polls++;
        res.end(JSON.stringify({
          status: 'ok', mode: 'deepstream', backend: 'deepstream', cameras: ['forward'],
          detection_enabled: true, labels: ['buoy', 'person', 'vessel'],
          model: 'archipelago', model_labels: ARCHIPELAGO_LABELS,
        }));
        return;
      }
      res.end(JSON.stringify({ applied: {} }));
    });
    wss = new WebSocketServer({ server: http, path: '/ws/events' });
    wss.on('connection', (sock: WebSocket) => sock.send(archipelagoEvent()));
    await new Promise<void>((r) => http!.listen(0, '127.0.0.1', r));
    const { port } = http.address() as AddressInfo;
    const app = new FakeApp();
    plugin = createPlugin(app);
    plugin.start({
      containerUrl: `http://127.0.0.1:${port}`,
      enableVisualRadar: true,
      processIntervalMs: 200,
      ...settings,
    });
    return { app, healthPolls: () => polls };
  }

  it('publishes boat, sailboat and ship as targets and drops what was not selected', async () => {
    expect(withDefaults(undefined).detectClasses).toEqual(['person', 'vessel', 'buoy']);
    const { app } = await run({}); // default detectClasses
    await until(() => app.targetContexts().length === 4);
    // Let a few more process cycles run: the log must never appear.
    await new Promise((r) => setTimeout(r, 500));
    const ids = app.targetContexts().map((c) => Number(c.split('-').pop())).sort();
    expect(ids).toEqual([1, 2, 3, 4]); // boat, sailboat, ship, buoy — not the log (5)
  }, 10_000);

  it('does not warn that the model cannot produce "vessel"', async () => {
    const { app, healthPolls } = await run({});
    await until(() => healthPolls() > 0 && app.targetContexts().length > 0);
    await new Promise((r) => setTimeout(r, 200));
    expect(app.notification('notifications.vision.labelMismatch')?.state).not.toBe('warn');
  }, 10_000);

  it('still warns for a selection the model really cannot produce', async () => {
    const { app } = await run({ detectClasses: ['vessel', 'debris'] });
    await until(() => app.notification('notifications.vision.labelMismatch')?.state === 'warn');
    expect(app.notification('notifications.vision.labelMismatch').message).toContain('cannot produce: debris');
  }, 10_000);
});
