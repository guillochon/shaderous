// The radiation passes of a block grid (radiation/radiation.ts; docs/numerics.md section 24):
// their atlas textures, pipelines and bind groups, and how a step encodes them. AmrSim owns one
// when radiation is on. One timestep for all blocks.
//
// R = (E, F) and G = (rho e, momentum gained) hold the leaves' cells, two parities each, which
// advance together as on the uniform grid (radiation/passes.ts). RA and RK are the radiation
// and kappa_R rho of every leaf's cells with two layers of ghosts, rebuilt from R before the
// advection and before every sweep (amr/rad_assemble.wgsl): the sweeps, the advection, the
// timestep (amr/rad_rate_on.wgsl) and re-meshing read them.
import { assemble } from '../gpu/shaders';
import { bindGroupUsed, computePipeline, type Bindable } from '../gpu/device';
import { Reducer } from '../gpu/reduce';
import type { SimConfig } from '../sim';
import { radSweeps } from '../radiation/radiation';
import { RAD_DIAG_OPS, RadRun } from '../radiation/passes';
import { BS, PAD } from './tree';

export interface AmrRadInit {
  device: GPUDevice;
  cfg: SimConfig;
  /** blocks the atlas holds */
  cap: number;
  /** an atlas texture laid out as the state's */
  texture: (label: string, format?: GPUTextureFormat) => GPUTexture;
  params: GPUBuffer;
  clock: GPUBuffer;
  bt: GPUBuffer;
  listLeaf: GPUBuffer;
  rg: GPUBuffer;
  /** state[parity] = [U1, U2] */
  state: GPUTexture[][];
  /** the primitives with ghosts, as the hydro's assembly leaves them: (density, velocity) */
  prim: GPUTexture;
  /** the face mass fluxes the update records (AmrSim.massFluxWindows) */
  massFlux: { lo: Bindable; hi: Bindable | null };
  /** dispatches over `count` leaves: cells and `reach` ghost layers, and interior cells */
  flat: (pass: GPUComputePassEncoder, count: number, reach: number) => void;
  interior: (pass: GPUComputePassEncoder, count: number) => void;
  /** RA made before this (a run with a field binds it in its own assembly, made first), to own from here */
  ra?: GPUTexture;
  /** with a field: its faces [parity], whose energy the commit takes off (mhd/amr_rad_field_on.wgsl) */
  faces?: GPUTexture[];
  /** the refinement indicator of each slot, which refinement on the radiation adds to (amr/rad_flag.wgsl) */
  flags: GPUBuffer;
}

export class AmrRad extends RadRun {
  /** GPU bytes per atlas texel: R and G at two parities, RA, and RK's one channel. */
  static readonly texelBytes = 5 * 16 + 4;
  readonly RA: GPUTexture;
  readonly RK: GPUTexture;
  private pAssemble!: GPUComputePipeline;
  private pAdvect!: GPUComputePipeline;
  private pSweep!: GPUComputePipeline;
  private pCommit!: GPUComputePipeline;
  private pRegrid!: GPUComputePipeline;
  private pEscape!: GPUComputePipeline;
  private pFlag!: GPUComputePipeline;
  private gFlag!: GPUBindGroup;
  /** the floor of refinement on the radiation (amr/rad_flag.wgsl) */
  private flagInfo: GPUBuffer;
  /** gEscape[state parity][R parity] */
  private gEscape: GPUBindGroup[][] = [];
  /** gAssemble[state parity][R parity][first] */
  private gAssemble: GPUBindGroup[][][] = [];
  /** gAdvect[state parity][R parity] */
  private gAdvect: GPUBindGroup[][] = [];
  /** gSweep[state parity][R parity][first] */
  private gSweep: GPUBindGroup[][][] = [];
  /** gCommit[state parity][G parity] */
  private gCommit: GPUBindGroup[][] = [];
  /** gRegrid[R parity] */
  private gRegrid: GPUBindGroup[] = [];

  private constructor(private o: AmrRadInit) {
    super(o.device, o.texture);
    this.RA = o.ra ?? o.texture('radiation with ghosts');
    this.RK = o.texture('opacity with ghosts', 'r32float');
    this.flagInfo = o.device.createBuffer({ label: 'radiation refinement', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  }

  static async create(o: AmrRadInit, slots: Record<string, string>, comp: Record<number, GPUTextureView>): Promise<AmrRad> {
    const r = new AmrRad(o);
    await r.rebuild(slots, comp);
    return r;
  }

  /** (Re)build the pipelines, for new equation-of-state, opacity or composition slots. */
  async rebuild(slots: Record<string, string>, comp: Record<number, GPUTextureView>) {
    const { device: d, params, clock, state, bt, listLeaf, cfg } = this.o;
    const v = (t: GPUTexture) => t.createView();
    const red = Reducer.create(
      d, [this.o.cap * BS, cfg.ndim === 1 ? 1 : BS, cfg.ndim < 3 ? 1 : BS], RAD_DIAG_OPS, 'amr/rad_diagnostics.wgsl', slots,
      [0, 1].flatMap((p) => [0, 1].map((q) => ({ 0: params, 1: v(state[p][0]), 2: v(state[p][1]), 3: v(this.R[q]), 30: bt, ...comp }))),
      'amr radiation diagnostics',
    );
    red.catch(() => {});
    const pipe = (file: string, label: string) => computePipeline(d, assemble(file, slots), label);
    [this.pAssemble, this.pAdvect, this.pSweep, this.pCommit, this.pRegrid, this.pEscape, this.pFlag] = await Promise.all([
      pipe('amr/rad_assemble.wgsl', 'amr radiation assembly'),
      pipe('amr/rad_advect.wgsl', 'amr radiation advection'),
      pipe('amr/rad_sweep.wgsl', 'amr radiation sweep'),
      pipe('amr/rad_commit.wgsl', 'amr radiation commit'),
      pipe('amr/rad_regrid.wgsl', 'amr radiation regrid'),
      pipe('amr/rad_escape.wgsl', 'amr radiation escaped'),
      computePipeline(d, assemble('amr/rad_flag.wgsl'), 'amr radiation refinement'),
    ]);
    this.red = await red;
    const tree = { 30: bt, 31: listLeaf };
    const both = <T>(f: (a: number, b: number) => T) => [0, 1].map((a) => [0, 1].map((b) => f(a, b)));
    const mf = { 7: this.o.massFlux.lo, ...((this.o.massFlux.hi ? { 32: this.o.massFlux.hi } : {}) as Record<number, Bindable>) };
    const ra = v(this.RA);
    const rk = v(this.RK);
    this.gAssemble = both((p, q) =>
      [0, 1].map((first) =>
        bindGroupUsed(d, this.pAssemble, { 0: params, 1: v(state[p][0]), 2: v(state[p][1]), 3: v(this.R[q]), 4: v(this.G[q]), 5: ra, 6: rk, 8: this.info[first], ...tree, ...comp }),
      ),
    );
    this.gAdvect = both((p, q) =>
      bindGroupUsed(d, this.pAdvect, { 0: params, 1: clock, 2: v(this.o.prim), 3: v(state[p][1]), 5: ra, 6: v(this.R[1 - q]), ...mf, ...tree, ...comp }),
    );
    this.gSweep = both((p, q) =>
      [0, 1].map((first) =>
        bindGroupUsed(d, this.pSweep, {
          0: params, 1: clock, 2: v(state[p][0]), 3: v(state[p][1]), 4: ra, 5: v(this.G[q]), 6: v(this.R[1 - q]), 7: v(this.G[1 - q]), 8: this.info[first], 9: rk, ...tree, ...comp,
        }),
      ),
    );
    this.gCommit = both((p, q) =>
      bindGroupUsed(d, this.pCommit, {
        0: params, 2: v(state[p][0]), 3: v(state[p][1]), 5: v(this.G[q]), 7: v(state[1 - p][0]), 8: v(state[1 - p][1]), ...tree, ...comp,
        ...((this.o.faces ? { 9: v(this.o.faces[p]) } : {}) as Record<number, GPUTextureView>),
      }),
    );
    this.gEscape = both((p, q) => bindGroupUsed(d, this.pEscape, { 0: params, 1: clock, 2: v(state[p][1]), 3: v(this.R[q]), 4: this.escaped, ...tree }));
    this.gFlag = bindGroupUsed(d, this.pFlag, { 0: params, 1: ra, 2: this.flagInfo, 3: this.o.flags, ...tree });
    this.gRegrid = [0, 1].map((q) => bindGroupUsed(d, this.pRegrid, { 0: params, 2: v(this.R[q]), 3: ra, 6: v(this.R[1 - q]), 7: this.o.rg, ...tree }));
  }

  /**
   * The radiation and opacity of `leaves` leaves with their ghosts (RA, RK), from the radiation as
   * it is and the gas at parity p: its temperature the state's (`first`), or the sweeps' own.
   */
  encodeAssemble(pass: GPUComputePassEncoder, p: number, leaves: number, first = true) {
    pass.setPipeline(this.pAssemble);
    pass.setBindGroup(0, this.gAssemble[p][this.cur][first ? 1 : 0]);
    this.o.flat(pass, leaves, 2);
  }

  /**
   * Carry the radiation with the gas: the update took the state from parity p, whose primitives
   * the hydro's assembly left, and encodeAssemble(p) ran as the step started.
   */
  encodeAdvect(pass: GPUComputePassEncoder, p: number, leaves: number) {
    pass.setPipeline(this.pAdvect);
    pass.setBindGroup(0, this.gAdvect[p][this.cur]);
    this.o.interior(pass, leaves);
    this.cur = 1 - this.cur;
  }

  /** The sweeps of a step, on the gas at parity s, then the commit into 1 - s. */
  encodeSweeps(pass: GPUComputePassEncoder, s: number, leaves: number) {
    const n = radSweeps(this.o.cfg);
    for (let k = 0; k < n; k++) {
      this.encodeAssemble(pass, s, leaves, k === 0);
      pass.setPipeline(this.pSweep);
      pass.setBindGroup(0, this.gSweep[s][this.cur][k === 0 ? 1 : 0]);
      this.o.interior(pass, leaves);
      this.cur = 1 - this.cur;
    }
    pass.setPipeline(this.pCommit);
    pass.setBindGroup(0, this.gCommit[s][this.cur]);
    this.o.interior(pass, leaves);
    // What left the box over this step (amr/rad_escape.wgsl).
    pass.setPipeline(this.pEscape);
    pass.setBindGroup(0, this.gEscape[s][this.cur]);
    pass.dispatchWorkgroups(1);
  }

  /**
   * Re-meshing: the new tree's leaves from the old radiation. encodeAssemble must have run on the
   * old mesh, in an encoder submitted before the new tree was uploaded.
   */
  encodeRegrid(pass: GPUComputePassEncoder, leaves: number) {
    pass.setPipeline(this.pRegrid);
    pass.setBindGroup(0, this.gRegrid[this.cur]);
    this.o.interior(pass, leaves);
    this.cur = 1 - this.cur;
  }

  /**
   * Refinement on the radiation energy, for a check of the state at parity p: its indicator,
   * where E is above `floor`, joins what the gas's pass (amr/flag.wgsl) left in the flags.
   * Assembles RA afresh first; the next step assembles it again as it starts.
   */
  encodeFlags(pass: GPUComputePassEncoder, p: number, leaves: number, floor: number) {
    this.o.device.queue.writeBuffer(this.flagInfo, 0, new Float32Array([floor, 0, 0, 0]));
    this.encodeAssemble(pass, p, leaves);
    pass.setPipeline(this.pFlag);
    pass.setBindGroup(0, this.gFlag);
    this.o.interior(pass, leaves);
  }

  /** The texture holding the current radiation of the leaves' cells. */
  get current(): GPUTexture {
    return this.R[this.cur];
  }

  /** GPU bytes per block. */
  static blockBytes(ndim: 1 | 2 | 3): number {
    return PAD ** ndim * AmrRad.texelBytes;
  }

  destroy() {
    super.destroy();
    for (const x of [this.RA, this.RK, this.flagInfo]) x.destroy();
  }
}
