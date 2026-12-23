// What the view from space (render/earth.wgsl) draws besides the run: the Earth's land and sea floor (sphere/earth_map.ts) as textures
// with their smaller copies (render/earth_mips.wgsl), and the noise that small clouds are made of.
import { assemble } from '../gpu/shaders';
import { earthMap, type EarthMap, type EarthMapName } from '../sphere/earth_map';

const FORMAT: GPUTextureFormat = 'rg16float';

async function groundTexture(d: GPUDevice, m: EarthMap, label: string): Promise<GPUTexture> {
  const size: [number, number] = [m.width, m.height];
  const levels = 1 + Math.floor(Math.log2(Math.max(...size)));
  const module = d.createShaderModule({ code: assemble('render/earth_mips.wgsl'), label: 'earth mips' });
  const pipe = (entryPoint: string) => d.createRenderPipelineAsync({ layout: 'auto', vertex: { module, entryPoint: 'vs' }, fragment: { module, entryPoint, targets: [{ format: FORMAT }] } });
  const [first, half] = await Promise.all([pipe('first'), pipe('half')]);
  const code = d.createTexture({ label: `${label} (codes)`, size, format: 'r16sint', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  d.queue.writeTexture({ texture: code }, m.code as Int16Array<ArrayBuffer>, { bytesPerRow: 2 * m.width }, size);
  const out = d.createTexture({ label, size, format: FORMAT, mipLevelCount: levels, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT });
  const sampler = d.createSampler({ minFilter: 'linear', magFilter: 'linear' });
  const view = (l: number) => out.createView({ baseMipLevel: l, mipLevelCount: 1 });
  const enc = d.createCommandEncoder();
  for (let l = 0; l < levels; l++) {
    const pass = enc.beginRenderPass({ colorAttachments: [{ view: view(l), loadOp: 'clear', storeOp: 'store' }] });
    const p = l ? half : first;
    pass.setPipeline(p);
    pass.setBindGroup(0, d.createBindGroup({ layout: p.getBindGroupLayout(0), entries: l ? [{ binding: 1, resource: view(l - 1) }, { binding: 2, resource: sampler }] : [{ binding: 0, resource: code.createView() }] }));
    pass.draw(3);
    pass.end();
  }
  d.queue.submit([enc.finish()]);
  code.destroy();
  return out;
}

/** The side of the noise's cube, and how many of its lattice's cells lie along it. */
const NOISE = 64;
const LATTICE = 16;
/** Smooth noise (Perlin's) that repeats along every axis, its standard deviation some 1/8 of the range. */
export function noiseCube(): Uint8Array<ArrayBuffer> {
  const N = LATTICE;
  // (A gradient for each corner, from a fixed sequence, so that every page draws the same clouds.)
  const G = new Float32Array(3 * N ** 3);
  let s = 12345;
  const next = () => ((s = (Math.imul(s, 1103515245) + 12345) & 0x7fffffff) / 0x7fffffff);
  for (let i = 0; i < N ** 3; i++) {
    const [z, a] = [2 * next() - 1, 2 * Math.PI * next()];
    const r = Math.sqrt(1 - z * z);
    G.set([r * Math.cos(a), r * Math.sin(a), z], 3 * i);
  }
  const out = new Uint8Array(NOISE ** 3);
  const fade = (t: number) => t * t * t * (t * (6 * t - 15) + 10);
  const k = N / NOISE;
  for (let z = 0, q = 0; z < NOISE; z++)
    for (let y = 0; y < NOISE; y++)
      for (let x = 0; x < NOISE; x++, q++) {
        const c = [k * x, k * y, k * z];
        const i = c.map(Math.floor);
        const f = c.map((v, a) => v - i[a]);
        const w = f.map(fade);
        let v = 0;
        for (let o = 0; o < 8; o++) {
          const b = [o & 1, (o >> 1) & 1, o >> 2];
          const at = 3 * (((i[0] + b[0]) % N) + N * (((i[1] + b[1]) % N) + N * ((i[2] + b[2]) % N)));
          v += b.reduce((m, e, a) => m * (e ? w[a] : 1 - w[a]), 1) * b.reduce((m, e, a) => m + G[at + a] * (f[a] - e), 0);
        }
        out[q] = Math.max(0, Math.min(255, Math.round(127.5 + 127.5 * v)));
      }
  return out;
}

export class EarthGround {
  /** The whole globe, and the finer map of the western Atlantic, once each has come; until then (and on a planet that is all sea) a texel of sea. */
  readonly maps: Record<EarthMapName, GPUTexture | null> = { globe: null, atlantic: null };
  readonly sea: GPUTexture;
  readonly noise: GPUTexture;
  /** Moves on with each map that comes. */
  version = 0;
  private asked = false;
  constructor(private readonly device: GPUDevice) {
    const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST;
    this.sea = device.createTexture({ label: 'sea', size: [1, 1], format: FORMAT, usage });
    // (-4096 m and no land, in half precision.)
    device.queue.writeTexture({ texture: this.sea }, new Uint16Array([0xec00, 0]), { bytesPerRow: 4 }, [1, 1]);
    this.noise = device.createTexture({ label: 'cloud noise', size: [NOISE, NOISE, NOISE], dimension: '3d', format: 'r8unorm', usage });
    device.queue.writeTexture({ texture: this.noise }, noiseCube(), { bytesPerRow: NOISE, rowsPerImage: NOISE }, [NOISE, NOISE, NOISE]);
  }
  /** Fetch the maps, once: the whole globe's first. `failed` is told what went wrong. */
  fetch(failed: (e: unknown) => void) {
    if (this.asked) return;
    this.asked = true;
    const load = async (name: EarthMapName) => {
      this.maps[name] = await groundTexture(this.device, await earthMap(name), `the Earth: ${name}`);
      this.version++;
    };
    load('globe').then(() => load('atlantic')).catch((e) => {
      // (Asked for again after a while, if the view is still shown.)
      setTimeout(() => (this.asked = false), 20000);
      failed(e);
    });
  }
}
