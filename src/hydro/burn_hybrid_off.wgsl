// The <burn_hybrid> slot without the tables (physics.burn.tables off; burn/hybrid.ts): the
// functions of hydro/burn_hybrid.wgsl with the network taking every step, and no tables bound.
const HYB_ON = false;

struct HybPart {
  base: array<f32, 13>,
  wnet: f32,
  wb: f32,
  XB: array<f32, 13>,
  TB: f32,
  hB: f32,
}

fn hyb_tables(lr: f32, T: f32, X: array<f32, 13>, dt: f32) -> HybPart {
  var out: HybPart;
  out.wnet = 1.0;
  return out;
}

fn hyb_handoff(lr: f32, a: HybPart, X0: array<f32, 13>) -> HybPart { return a; }

fn hyb_combine(X: array<f32, 13>, a: HybPart, nA: array<f32, 13>, b: HybPart, nB: array<f32, 13>) -> array<f32, 13> { return nA; }
