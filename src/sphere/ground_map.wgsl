// The height of the ground on the map of longitude and latitude, once a run (globe_run.ts mapGround): for the relief that the views draw.
override FIRST: u32 = 0u;   // where the cells' heights start in HEIGHT
@group(0) @binding(0) var<storage, read> INDEX: array<u32>;
@group(0) @binding(1) var<storage, read> HEIGHT: array<f32>;
@group(0) @binding(2) var OUT: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let side = textureDimensions(OUT);
  if (any(gid.xy >= side)) { return; }
  textureStore(OUT, vec2<i32>(gid.xy), vec4<f32>(HEIGHT[FIRST + INDEX[gid.x + gid.y * side.x]], 0.0, 0.0, 0.0));
}
