// The light particles' pull on each point mass (particles/heavy.wgsl), for gravity/bh_kick.wgsl.
@group(0) @binding(81) var<storage, read> LP: array<vec4<f32>, 32>;

fn light_pull(i: u32) -> vec3<f32> {
  return LP[i].xyz;
}
