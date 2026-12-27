// GPU check of the solveIslands option against the single solve workgroup. Needs a running dev server (R3F_URL).
import { R3F_URL, launch, openPage } from './browser';

const FRAMES = 60;

const problems: string[] = [];
const failures: string[] = [];
const check = (ok: boolean, what: string) => {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}`);
  if (!ok) failures.push(what);
};

interface Result {
  maxDiff: number;
  finite: boolean;
  asleep: number[];
  overflow: number;
  /** Bin of every body (and of every articulation after them), and the number of bins with rows, per sampled frame. */
  samples: { nodes: number[]; busy: number }[];
}

// Runs in the page: steps every scene with the option off and on, and compares poses.
async function compareInPage({ frames, engine }: { frames: number; engine: string }): Promise<Record<string, Result>> {
  const { Sim, SceneBuilder, initDevice } = await import(engine);
  const device = await initDevice();
  const at = (x: number, y: number, z: number) => [x, y, z, 0, 0, 0, 1];
  const solver = { substeps: 4, iterations: 8, enable_joint_limits: true };
  const build = (fill: (b: any, box: (xform: number[], shape?: object, body?: object) => number, rodAnchors: object[]) => void, extra = {}) => {
    const b = new SceneBuilder();
    const rodAnchors: object[] = [];
    b.addGroundPlane();
    fill(
      b,
      (xform, shape = {}, body = {}) => {
        const id = b.addBody({ xform, ...body });
        b.addShapeBox(id, { hx: 0.1, hy: 0.1, hz: 0.1, ...shape });
        return id;
      },
      rodAnchors,
    );
    const scene = b.finalize({ solver: { ...solver, ...extra } });
    if (rodAnchors.length) scene.json.rod_anchors = rodAnchors;
    return scene;
  };
  const piles = (count: number) => (_: any, box: any) => {
    for (let p = 0; p < count; p++) {
      for (let i = 0; i < 8; i++) box(at((p % 4) * 5 + (i & 1) * 0.2, (p >> 2) * 5 + ((i >> 1) & 1) * 0.2, 0.1 + (i >> 2) * 0.2));
    }
  };
  // Two cable segments whose root follows `anchor` at `offset` from its start `from`.
  const hang = (b: any, rodAnchors: object[], anchor: number, from: number[], offset: number[]) => {
    const start = from.map((v, i) => v + offset[i]);
    const segs = [0, 1].map((i) => b.addBody({ xform: at(start[0] + 0.1 + 0.2 * i, start[1], start[2]), mass: 0.05 }));
    b.addJointCable(segs[0], segs[1], { parentXform: at(0.1, 0, 0), childXform: at(-0.1, 0, 0), bendStiffness: 0.01, twistStiffness: 0.1 });
    rodAnchors.push({ body: segs[0], anchor_body: anchor, offset: [offset[0] + 0.1, offset[1], offset[2]], quat: [0, 0, 0, 1] });
  };
  const scenes: Record<string, () => any> = {
    // Body 0 slides into body 1 and knocks it away; bodies 2 and 3 are a stack to one side.
    'merge and split': () =>
      build(
        (_, box) => {
          const slick = { mu: 0.1, restitution: 0.8 };
          box(at(-1.2, 0, 0.1), slick, { twist: [4, 0, 0, 0, 0, 0] });
          box(at(0, 0, 0.1), slick);
          box(at(0, 2, 0.1));
          box(at(0, 2, 0.3));
        },
        { enable_restitution: true },
      ),
    // Two hinged links resting on bodies 0 and 1; body 2 rests alone.
    bridge: () =>
      build((b, box) => {
        box(at(0, 0, 0.1));
        box(at(1, 0, 0.1));
        box(at(4, 0, 0.1));
        const left = box(at(0, 0, 0.32));
        const right = box(at(1, 0, 0.32));
        b.addJointRevolute(left, right, { axis: [0, 1, 0], parentXform: at(0.5, 0, 0), childXform: at(-0.5, 0, 0) });
      }),
    sleeping: () => build(piles(6), { enable_sleeping: true }),
    piles: () => build(piles(16)),
    // Two boxes far apart on one moving slab, with the velocity pass and frozen prepare blocks reading its twist.
    kinematic: () =>
      build(
        (_, box) => {
          box(at(0, 0, 0.2), { hx: 4, hy: 1, hz: 0.1 }, { kinematic: true, twist: [0.4, 0, 0, 0, 0, 0.1] });
          box(at(-3, 0, 0.4));
          box(at(3, 0, 0.4));
        },
        { velocity_iterations: 2, prepare_interval: 2 },
      ),
    // Two separate sliders, each in its own bin.
    sliders: () =>
      build(
        (b, box) => {
          for (const x of [0, 4]) {
            const slide = box(at(x, 0, 0.6), {}, { twist: [0.5 + x, 0, 0, 0, 0, 0] });
            b.addJointPrismatic(-1, slide, { axis: [1, 0, 0], parentXform: at(x, 0, 0.6) });
          }
        },
        { velocity_iterations: 2, prepare_interval: 2 },
      ),
    // The first tree drops onto the slider. The second tree stays clear.
    'free trees': () =>
      build((b, box) => {
        const slide = box(at(0, 0, 0.1), { hx: 0.5, gap: 0.003 });
        b.addJointPrismatic(-1, slide, { axis: [1, 0, 0], parentXform: at(0, 0, 0.1) });
        for (const y of [0, 3]) {
          const pair = [-0.1, 0.1].map((x) => {
            const id = b.addBody({ xform: at(x, y, 0.45), mass: 0.05 });
            b.addShapeSphere(id, { radius: 0.05, gap: 0.003 });
            return id;
          });
          b.addJointCable(pair[0], pair[1], {
            parentXform: at(0.1, 0, 0),
            childXform: at(-0.1, 0, 0),
            stretchStiffness: 2000,
            stretchDamping: 1,
            bendStiffness: 0.01,
            twistStiffness: 0.1,
          });
        }
      }),
    // A cable hanging from body 0, a box sliding on the floor.
    'cable from box': () =>
      build((b, box, rodAnchors) => {
        hang(b, rodAnchors, box(at(0, 0, 0.1), { mu: 0.1 }, { twist: [2, 0, 0, 0, 0, 0] }), [0, 0, 0.1], [0.15, 0, 0.3]);
      }),
    // A cable hanging from body 0, a hinged arm swinging down.
    'cable from arm': () =>
      build((b, box, rodAnchors) => {
        const arm = box(at(0.5, 0, 1.5), { hx: 0.4, hy: 0.05, hz: 0.05 });
        b.addJointRevolute(-1, arm, { axis: [0, 1, 0], parentXform: at(0, 0, 1.5), childXform: at(-0.5, 0, 0) });
        hang(b, rodAnchors, arm, [0.5, 0, 1.5], [0.5, 0, 0]);
      }),
  };
  const out: Record<string, Result> = {};
  for (const [name, scene] of Object.entries(scenes)) {
    const off = await Sim.create(device, scene());
    const on = await Sim.create(device, scene(), { solveIslands: true });
    const { S_BMETA, S_BNODE } = on.layout.Sd;
    const result: Result = { maxDiff: 0, finite: true, asleep: [], overflow: 0, samples: [] };
    for (let f = 1; f <= frames; f++) {
      off.step(1);
      on.step(1);
      if (f % 4 !== 1 && f !== frames) continue;
      const [p, q] = await Promise.all([off.poses(), on.poses()]);
      for (let i = 0; i < p.length; i++) {
        result.finite &&= Number.isFinite(q[i]);
        result.maxDiff = Math.max(result.maxDiff, Math.abs(p[i] - q[i]));
      }
      const meta = new Uint32Array(await on.read('sched', on.C.BINS * 8, S_BMETA * 4));
      const nodes = new Uint32Array(await on.read('sched', (on.NB + on.C.NA + (on.C.ROD_NA ?? 0)) * 4, S_BNODE * 4));
      result.samples.push({ nodes: [...nodes], busy: [...meta].filter((v, i) => i % 2 === 1 && v > 0).length });
    }
    const stats = [await off.stats(), await on.stats()];
    result.asleep = stats.map((s) => s.asleep);
    result.overflow = stats[0].overflow.length + stats[1].overflow.length;
    off.destroy();
    on.destroy();
    out[name] = result;
  }
  // With extra independent sliders the same two mimic rows run through
  // sparse owner selection. Both belong to the last articulation.
  const mimics = (extra: number) =>
    build((b, box) => {
      for (let i = 0; i < extra; i++) {
        const pos = at(i, 4, 2);
        b.addJointPrismatic(-1, box(pos), { axis: [1, 0, 0], parentXform: pos });
      }
      const a = box(at(0, 0, 2));
      const j = b.addJointPrismatic(-1, a, { axis: [1, 0, 0], parentXform: at(0, 0, 2), targetKe: 200, targetPos: 0.15 });
      for (const sign of [-1, 1]) {
        const k = b.addJointPrismatic(a, box(at(0, sign, 2)), { axis: [1, 0, 0], parentXform: at(0, sign, 0) });
        b.setJointMimic(k, j, [0, sign]);
      }
    });
  const full = await Sim.create(device, mimics(0));
  const sparse = await Sim.create(device, mimics(10), { solveIslands: true });
  for (let i = 0; i < frames; i++) {
    full.step(1);
    sparse.step(1);
  }
  const baseline: Float32Array = await full.poses();
  const tail = (await sparse.poses()).slice(-baseline.length);
  if ((await sparse.stats()).maxDense !== 2 || Math.abs(baseline[0]) < 0.01 || !baseline.every((v, i) => Number.isFinite(v) && v === tail[i])) {
    throw new Error('Two mimic rows sharing a sparse owner diverged from the full articulation sweep');
  }
  full.destroy();
  sparse.destroy();
  device.destroy();
  return out;
}

const browser = await launch();
try {
  const url = new URL('/islands-check', R3F_URL).href;
  const page = await openPage(browser, url, problems, async (p) => {
    await p.route(url, (r) => r.fulfill({ contentType: 'text/html', body: '<!doctype html><link rel="icon" href="data:," />' }));
  });
  const results = await page.evaluate(compareInPage, { frames: FRAMES, engine: '/@id/@skild-ai/steel-webgpu' });
  for (const [name, r] of Object.entries(results)) {
    check(r.finite && r.maxDiff === 0, `${name}: poses match the single workgroup (max difference ${r.maxDiff})`);
    check(r.overflow === 0, `${name}: nothing overflowed`);
  }
  const together = (s: Result['samples'][number], a: number, b: number) => s.nodes[a] === s.nodes[b];
  const collision = results['merge and split'].samples;
  const merged = collision.findIndex((s) => together(s, 0, 1));
  check(!together(collision[0], 0, 1), 'merge and split: the slider starts in its own bin');
  check(merged > 0, 'merge and split: the slider joins the bin of the box it hits');
  check(
    collision.slice(merged).some((s) => !together(s, 0, 1)),
    'merge and split: they get separate bins again once apart',
  );
  check(
    results.bridge.samples.every((s) => together(s, 0, 1) && !together(s, 0, 2)),
    'bridge: the articulation keeps both boxes in one bin, apart from the third',
  );
  check(results.sleeping.samples[0].busy === 6, 'sleeping: six awake piles use six bins');
  check(
    results.sleeping.asleep.every((n) => n === 48),
    `sleeping: every body falls asleep (${results.sleeping.asleep})`,
  );
  check(
    results.piles.samples.every((s) => s.busy === 8),
    'piles: sixteen piles use all eight bins',
  );
  check(
    results.kinematic.samples.every((s) => !together(s, 1, 2)),
    'kinematic: the boxes on the slab keep separate bins',
  );
  check(
    results.sliders.samples.every((s) => !together(s, 2, 3)), // articulations follow the two bodies
    'sliders: each slider has its own bin',
  );
  check(
    results['cable from box'].samples.every((s) => s.nodes[0] === 0),
    'cable from box: the box shares the cable bin',
  );
  check(
    results['cable from arm'].samples.every((s) => s.nodes[3] === 0), // the arm's articulation follows the three bodies
    'cable from arm: the arm shares the cable bin',
  );
  const trees = results['free trees'].samples;
  // Five bodies, the slider articulation, then two cable nodes.
  check(!together(trees[0], 5, 6), 'free trees: slider starts in its own bin');
  check(
    trees.some((s) => together(s, 5, 6)),
    'free trees: contact merges the tree with the slider',
  );
  check(
    trees.every((s) => !together(s, 6, 7)),
    'free trees: the untouched cable remains independent',
  );
  check(problems.length === 0, `no console errors or warnings ${problems.join(' | ')}`);
} finally {
  await browser.close();
}
if (failures.length) {
  console.error(`${failures.length} failed`);
  process.exit(1);
}
