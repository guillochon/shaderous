// What self-gravity's field takes off (amr/gravity.ts AmrGravity.fix, FIX_BYTES): a uniform
// acceleration a, and alpha x (x - c), a rigid turn's about the center of mass c.
struct Fix { a: vec4<f32>, alpha: vec4<f32>, c: vec4<f32> }
