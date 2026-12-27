import { describe, expect, it } from 'vite-plus/test';
import { broadWGSL } from '../src/wgsl/broad.js';
import { rodTreeSolveHooksWGSL } from '../src/wgsl/cable.js';
import { prepareSplitStages } from '../src/wgsl/prepare.js';
import { solveSplitStages } from '../src/wgsl/solve.js';

const base = { NA: 2, NL: 6, MAXLP: 6, NLP: 6, MAXPATH: 3, NCOL: 64, NCOLW: 2, NB: 9, NBP: 9, NBP2: 18, NDP: 6, ND: 6, SLEEP: 1, VELITERS: 2, PREP_AMORT: 1 };
const stage = (stages: { name: string; code: string; groups?: number }[], name: string) => stages.find((s) => s.name === name)!;

describe('solveIslands shaders', () => {
  it('leaves the shaders alone without bins', () => {
    const solve = stage(solveSplitStages(base), 'solveMain');
    expect(solve.groups).toBe(1);
    expect(solve.code).not.toMatch(/gbin|own_body|S_BNODE/);
    expect(stage(prepareSplitStages(base), 'prepareSched').code).not.toContain('build_bins');
  });

  it('dispatches one solve workgroup per bin, and one for everything else', () => {
    const stages = solveSplitStages({ ...base, BINS: 8 });
    expect(stages.map((s) => s.groups)).toEqual([8, 1]);
    expect(stage(stages, 'solveMain').code).toContain('@builtin(workgroup_id)');
    expect(stage(prepareSplitStages({ ...base, BINS: 8 }), 'prepareSched').code).toContain('build_bins(tid, nu, total);');
  });

  it('publishes velocities, snapshots and block means only for the nodes a bin owns', () => {
    const code = stage(solveSplitStages({ ...base, BINS: 8 }), 'solveMain').code;
    expect(code).toContain('if (!own_dof(i)) { continue; } art[A_QD + i] = aqd[i];');
    expect(code).toMatch(/if \(!moves_body\(b\)\) \{ continue; \}\s+let vo = A_VMEAN/);
    expect(code).toMatch(/if \(!moves_body\(b\)\) \{ continue; \}\s+st3\(A_SNAP/);
    expect(code).toMatch(/if \(!moves_body\(b\)\) \{ continue; \}\s+let kind = body_kind\(i32\(b\)\);\s+if \(kind == 1u \|\| kind == 2u\) \{\s+vel\[/);
    expect(code).toMatch(/if \(!own_dof\(i\)\) \{ continue; \}\s+let qdo = A_VMEAN/);
    expect(code).toMatch(/if \(!own_unit\(atomicLoad\(&sched\[S_RUNIT \+ idx\]\)\)\) \{ continue; \}/);
  });

  it('loads only the joint speeds a bin owns', () => {
    const code = stage(solveSplitStages({ ...base, BINS: 8 }), 'solveMain').code;
    expect(code).toContain('if (!own_dof(i)) { continue; } aqd[i] = select(art[A_QDH + i], art[A_QD + i], prep_frozen_a);');
  });

  it('reads the prescribed twist of kinematic bodies in every stage', () => {
    for (const { code } of solveSplitStages({ ...base, BINS: 8 })) expect(code).toMatch(/if \(is_kinematic\(b\)\) \{/);
  });

  it('keeps cables and the bodies they hang from or are clamped to in one bin', () => {
    const code = stage(prepareSplitStages({ ...base, BINS: 8, HAS_CABLES: 1, ROD_NA: 2, ROD_NCLOS: 1, ROD_ALL_SPATIAL: 1 }), 'prepareSched').code;
    expect(code).toContain('island_join(pin, i32(NB + NA + a));');
    expect(code).toContain('island_join(pin, island_node(i32(statU[RU_ANCHOR + a * 2u]) - 1));');
    expect(code).toContain('island_join(pin, island_node(i32(statU[RU_CLOS + c * 4u + 3u]) - 1));');
  });

  it('assigns a free spatial tree to its owning bin before loading or clearing impulses', () => {
    const c = { ...base, HAS_FREE_BODIES: 0, BINS: 8, HAS_CABLES: 1, ROD_NA: 2, ROD_ALL_SPATIAL: 1, ROD_BINS: 1 };
    const schedule = stage(prepareSplitStages(c), 'prepareSched').code;
    expect(schedule).not.toContain('island_join(pin, i32(NB + NA + a))');
    expect(schedule).toContain('let first = NB;');
    expect(stage(prepareSplitStages({ ...c, HAS_FREE_BODIES: 1 }), 'prepareSched').code).toContain('let first = 0u;');
    const solve = stage(solveSplitStages(c, { cablesWGSL: rodTreeSolveHooksWGSL(c) }), 'solveMain').code;
    expect(solve).toMatch(/if \(!own_node\(i32\(NB \+ NA \+ a\)\)\) \{ continue; \}\s+let j_start/);
    expect(solve).not.toContain('workgroupUniformLoad(&wbusy) == 2u');
    expect(solve).toContain('solve_cables(WG - 1u - tid, it);');
  });
});

describe('broad phase', () => {
  it('rejects separated pairs early only when bounds are final', () => {
    for (const sweep of [0, 1]) {
      const code = broadWGSL({ ...base, SWEEP_VEL: sweep });
      const test = code.indexOf('if (any(lo_i > hi_j)');
      expect(test).toBeGreaterThan(code.indexOf('var lo_j = poses'));
      expect(test).toBeLessThan(code.indexOf('let slot = atomicAdd'));
      if (sweep) expect(test).toBeGreaterThan(code.indexOf('hi_j = hi_j + max'));
      else expect(test).toBeLessThan(code.indexOf('let bi = i32(statF'));
    }
  });
});
