// `pack`: the live stream's frame from the running state (stream/gpu_pack.ts,
// plans/live-stream.md section 2.1), for blocks (amr/field.wgsl) and a uniform grid
// (render/field.wgsl) alike. Each target block of the frame, at its own level, is the cells
// under it merged as io/view.ts merges a file: density, pressure and the magnetic field by
// volume, velocity, the passive scalar and the mass fractions by mass. Each target cell samples
// the cells under it at the finest level beneath the block, a sample the cell there, so a
// coarser leaf counts by its volume: all 2^depth of them an axis up to PACK_MAX_K, evenly
// spaced PACK_MAX_K of them beyond. (All of them, a 4096^3 white dwarf run's frame of its root
// blocks, depth 7, was 2 million samples a cell: the pass ran on until the GPU was reset, and
// the run was lost.)
//
// The including shader declares U1, U2 (and S with species) and gives:
//   pack_texel(cell, level, k): the texel of the state holding cell `cell` of the grid `k` times
//     finer than level `level` along each axis
//   pack_bcc(c): the cell-centered magnetic field at texel c (zero without one)
//   pack_flat(): true in 2D and 1D; pack_line(): true in 1D
//
// PACK_IN: [0] targets, [1] variables, [2] species stride along z (species_group), [3] species
// groups, then each variable's code (0 rho, 1 press, 2-4 vel1-3, 5 r0, 6-8 Bcc1-3, 16 + s the
// mass fraction of species s), then per target its level, block position (3) and depth.
// PACK_OUT: per target, per variable, the block's cells as [z][y][x].
// (Blocks of 16 cells a side, as amr/tree.ts BS: a uniform grid's shader has no BS of its own.)
const PBS = 16;
/** The most samples a target cell takes along an axis: merges of up to two levels are exact. */
const PACK_MAX_K = 4;
@group(0) @binding(63) var<storage, read> PACK_IN: array<u32>;
@group(0) @binding(64) var<storage, read_write> PACK_OUT: array<f32>;

// A variable's value at texel c times its weight, and the weight (1 by volume, rho by mass).
fn pack_value(code: u32, c: vec3<i32>) -> vec2<f32> {
  let u1 = textureLoad(U1, c, 0);
  let u2 = textureLoad(U2, c, 0);
  comp_use(comp_tex(c));
  var rho = max(u1.x, P.rho_floor);
  var p = 0.0;
  var v = u1.yzw / rho;
  let s = u2.z / rho;
  if (SR) {
    // (hydro/sr.wgsl: the proper density, v = u / W; the scalar is per unit rest mass, D.)
    if (GR) { gr_at(gr_cell_x(c)); }
    g_rel_B = pack_bcc(c);
    let w = view_prim(u1, u2);
    rho = w.rho;
    p = w.p;
    v = w.u / sqrt(1.0 + dot(w.u, w.u));
  } else if (code == 1u) {
    p = eos_pressure(rho, u2.y);
  }
  switch (code) {
    case 0u { return vec2<f32>(rho, 1.0); }
    case 1u { return vec2<f32>(p, 1.0); }
    case 2u { return vec2<f32>(rho * v.x, rho); }
    case 3u { return vec2<f32>(rho * v.y, rho); }
    case 4u { return vec2<f32>(rho * v.z, rho); }
    case 5u { return vec2<f32>(rho * s, rho); }
    case 6u { return vec2<f32>(pack_bcc(c).x, 1.0); }
    case 7u { return vec2<f32>(pack_bcc(c).y, 1.0); }
    case 8u { return vec2<f32>(pack_bcc(c).z, 1.0); }
    default {
      // A mass fraction: its rho X over the sum of all of them (species/species.ts).
      let k = code - 16u;
      var sum = 0.0;
      var mine = 0.0;
      for (var g = 0u; g < PACK_IN[3]; g++) {
        let u = textureLoad(S, c + species_group(i32(g), i32(PACK_IN[2])), 0);
        sum += dot(u, vec4<f32>(1.0));
        if (g == k / 4u) { mine = u[k % 4u]; }
      }
      return vec2<f32>(rho * mine / max(sum, 1.0e-30), rho);
    }
  }
}

@compute @workgroup_size(8, 8, 4)
fn pack(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = PACK_IN[0];
  let nv = PACK_IN[1];
  let t = gid.x / u32(PBS);
  let rows = select(u32(PBS), 1u, pack_line());
  let depthZ = select(u32(PBS), 1u, pack_flat());
  if (t >= n || gid.y >= rows || gid.z >= depthZ) { return; }
  let l = vec3<i32>(i32(gid.x % u32(PBS)), i32(gid.y), i32(gid.z));
  let h = 4u + nv + 5u * t;
  let level = PACK_IN[h];
  let at = vec3<i32>(i32(PACK_IN[h + 1u]), i32(PACK_IN[h + 2u]), i32(PACK_IN[h + 3u]));
  let k = 1 << PACK_IN[h + 4u];
  // Samples an axis (n), each the cell at the middle of its `stride` of them.
  let ns = min(k, PACK_MAX_K);
  let stride = k / ns;
  let half = stride / 2;
  let ny = select(ns, 1, pack_line());
  let nz = select(ns, 1, pack_flat());
  let cells = u32(PBS) * rows * depthZ;
  let i = (gid.z * rows + gid.y) * u32(PBS) + gid.x % u32(PBS);
  for (var v = 0u; v < nv; v++) {
    let code = PACK_IN[4u + v];
    var sum = vec2<f32>(0.0);
    for (var z = 0; z < nz; z++) {
      for (var y = 0; y < ny; y++) {
        for (var x = 0; x < ns; x++) {
          let o = vec3<i32>(x * stride + half, select(y * stride + half, 0, pack_line()), select(z * stride + half, 0, pack_flat()));
          sum += pack_value(code, pack_texel((at * PBS + l) * k + o, level, k));
        }
      }
    }
    PACK_OUT[(t * nv + v) * cells + i] = sum.x / sum.y;
  }
}
