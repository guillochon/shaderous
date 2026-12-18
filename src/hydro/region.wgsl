// A stencil pass on a uniform grid runs as one pipeline over the whole grid
// (hydro/region_pass.ts). Its loads skip the boundary mapping at run time for a cell whose whole
// stencil lies inside the grid (g_inner, hydro/common.wgsl).
// Workgroup size: 8 x 8 x 4 normally (hydro/region_pass.ts passWorkgroup).
override WGX: u32 = 8u;
override WGY: u32 = 8u;
override WGZ: u32 = 4u;

// The cell of this invocation, and whether it is one of the grid's (the workgroups are rounded up).
struct RegionCell { c: vec3<i32>, mine: bool }

fn region_cell(gid: vec3<u32>) -> RegionCell {
  return RegionCell(vec3<i32>(gid), all(gid < P.dims.xyz));
}
