// Fuzzy dark matter (fdm/fdm_run.ts): the wavefunction psi and the auxiliary field (the
// Poisson source, then the potential, in its real part) live in storage buffers of complex
// numbers, one per cell of the n^3 grid, x fastest. Layout must match packFdm() there.

struct Fdm {
  n: u32,          // cells per side (a power of two, at most 512)
  log2n: u32,
  pad0: u32,
  pad1: u32,
  dk: f32,         // wavenumber step 2 pi / box
  m_hbar: f32,     // m / hbar
  dt: f32,         // the drift's time
  kick: f32,       // the time a kick lets the potential act
  src: f32,        // 4 pi G
  rho_mean: f32,
  dx: f32,
  pad2: f32,
}

@group(0) @binding(0) var<uniform> F: Fdm;

fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// exp(i phi)
fn cis(phi: f32) -> vec2<f32> {
  return vec2<f32>(cos(phi), sin(phi));
}

// Signed wavenumber index of position s along an axis: 0, 1, ..., n/2 - 1, -n/2, ..., -1.
fn kindex(s: u32) -> f32 {
  return select(f32(s), f32(s) - f32(F.n), s >= F.n / 2u);
}
