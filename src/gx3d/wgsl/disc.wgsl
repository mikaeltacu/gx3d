// Flat disc on a polar grid: the loops of kernels.py. A star is (x, y, vx, vy).

fn cell(x: f32, y: f32) -> vec2f {  // fractional ring and spoke
  return vec2f(log_(1.0 + sqrt(x * x + y * y) * PER_UNIT) * PER_ALPHA, turn(y, x) * f32(NPHI));
}

fn at(ring: u32, spoke: u32) -> vec2f { return field[ring * NPHI + spoke % NPHI].xy; }

@compute @workgroup_size(64)
fn advance(@builtin(global_invocation_id) id: vec3u) {
  let n = thread(id);
  if (n >= N) { return; }
  var s = stars[n];
  var c = cell(s.x, s.y);
  let f = c.x * TABLE;
  let q = min(u32(f), RIGID - 2u);
  var pull = rigid[q] + min(f - f32(q), 1.0) * (rigid[q + 1u] - rigid[q]);
  var a = vec2f(0.0);
  if (c.x < f32(NR - 1u)) {
    let i = u32(c.x);
    let j = min(u32(c.y), NPHI - 1u);
    let d = c - vec2f(f32(i), f32(j));
    a = mix(mix(at(i, j), at(i, j + 1u), d.y), mix(at(i + 1u, j), at(i + 1u, j + 1u), d.y), d.x);
  } else {
    let r2 = dot(s.xy, s.xy) + SOFT * SOFT;
    pull -= far[0] / (r2 * sqrt(r2));
  }
  let v = s.zw + DT * (a + pull * s.xy);
  s = vec4f(s.xy + DT * v, v);
  stars[n] = s;
  c = cell(s.x, s.y);
  if (c.x < f32(NR - 1u)) {
    let i = u32(c.x);
    let j = u32(c.y);
    let d = c - vec2f(f32(i), f32(j));
    let j0 = j % NS;
    let j1 = (j0 + 1u) % NS;
    add(i * NS + j0, (1.0 - d.x) * (1.0 - d.y));
    add(i * NS + j1, (1.0 - d.x) * d.y);
    add((i + 1u) * NS + j0, d.x * (1.0 - d.y));
    add((i + 1u) * NS + j1, d.x * d.y);
  }
}

@compute @workgroup_size(64)
fn collect(@builtin(global_invocation_id) id: vec3u) {
  if (id.x < NR * NS) { mass[id.x] = MASS * take(id.x); }
}

@compute @workgroup_size(1)
fn weigh() {  // mass that attracts the stars outside the grid
  var sum = 0.0;
  for (var i = 0u; i < NR; i++) { sum += rings[i].x; }
  far[0] = select(0.0, sum, harmonics[0] == 0u);
}
