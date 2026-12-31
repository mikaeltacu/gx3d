// Discs, halos and clusters in 3D: the loops of kernels3d.py for one component.
// Stars are kept sorted by shell. Neighbours in memory then add to the same few
// shells, and each thread sums RUN of them before it touches the shared sums.

struct Star { p: vec3f, id: u32 }

const TERMS = (LMAX + 1u) * (LMAX + 1u);
const LAST = NSHELL - 1u;
const RUN = 32u;
const FAR = NSHELL * TERMS;    // `coef` holds what is felt in the cylinder, then elsewhere
const GRID = NR * NPHI * NZ;   // `tally` holds the grid, the two kinds of shells, the centre
const CENTRE = GRID + 4u * TERMS * NSHELL;

fn cell(p: vec3f) -> vec3f {  // fractional ring, spoke and plane
  return vec3f(log_(1.0 + sqrt(p.x * p.x + p.y * p.y) * PER_UNIT) * PER_ALPHA,
               turn(p.y, p.x) * f32(NPHI), p.z * PER_DZ + 0.5 * f32(NZ - 1u));
}

fn within(c: vec3f) -> bool {
  return c.x < f32(NR - 1u) && c.z >= 0.0 && c.z < f32(NZ - 1u);
}

fn at(i: u32, j: u32, k: u32) -> vec3f { return field[(i * NPHI + j % NPHI) * NZ + k].xyz; }

fn shell_of(r: f32) -> u32 {
  return min(u32(log_(1.0 + r * PER_SHELL_UNIT) * PER_BETA), LAST - 1u);
}

// Attraction of the shells whose coefficients start at `base`.
fn shells(p: vec3f, base: u32) -> vec3f {
  let r = sqrt(dot(p, p) + 1e-20);
  let n = p / r;
  let k = shell_of(r);
  let low = radii[k];
  let high = radii[k + 1u];
  let f = clamp((r - low) / (high - low), 0.0, 1.0);
  let below = base + k * TERMS;
  let above = below + TERMS;
  // radial factors: (r_k / r)^(l+1) for the mass inside, (r / r_k)^l for the mass outside
  var q: array<vec4f, LMAX + 1u>;
  var ratio = vec4f(low / r, high / r, select(0.0, r / max(low, 1e-30), k > 0u), r / high);
  q[0] = vec4f((1.0 - f) * ratio.x, f * ratio.y, 1.0 - f, f);
  if (k == 0u) {  // the mass inside the first shell fades towards the centre as r^(l+2)
    ratio.y = ratio.w;
    q[0].y = ratio.w * ratio.w;
  }
  for (var l = 1u; l <= LMAX; l++) { q[l] = q[l - 1u] * ratio; }
  var radial = 0.0;
  var g = vec3f(0.0);
  var wave = vec2f(1.0, 0.0);  // cos and sin of m phi, times sin(theta)^m
  var previous = vec2f(0.0);
  var first = 1.0;
  var term = 0u;
  for (var m = 0u; m <= LMAX; m++) {
    var c = vec3f(0.0);
    var s = vec3f(0.0);
    var a0 = 0.0;
    var a1 = first;
    var d0 = 0.0;
    var d1 = 0.0;
    for (var l = m; l <= LMAX; l++) {
      if (l > m) {
        let f1 = f32(2u * l - 1u) / f32(l - m);
        let f2 = f32(l + m - 1u) / f32(l - m);
        let d = f1 * (a1 + n.z * d1) - f2 * d0;
        let a = f1 * n.z * a1 - f2 * a0;
        d0 = d1;
        d1 = d;
        a0 = a1;
        a1 = a;
      }
      let up = f32(l);
      for (var part = 0u; part < 1u + min(m, 1u); part++) {
        let one = coef[below + term];
        let two = coef[above + term];
        term++;
        let inward = q[l].x * one.x + q[l].y * two.x;
        let outward = q[l].z * one.y + q[l].w * two.y;
        let sums = vec3f(a1 * (inward + outward), d1 * (inward + outward),
                         a1 * (up * outward - (up + 1.0) * inward));
        if (part == 0u) { c += sums; } else { s += sums; }
      }
    }
    radial += wave.x * c.z + wave.y * s.z;
    g += vec3f(f32(m) * (previous.x * c.x + previous.y * s.x),
               f32(m) * (previous.x * s.x - previous.y * c.x),
               wave.x * c.y + wave.y * s.y);
    previous = wave;
    wave = vec2f(wave.x * n.x - wave.y * n.y, wave.y * n.x + wave.x * n.y);
    first *= f32(2u * m + 1u);
  }
  return ((radial - dot(n, g)) * n + g) / r;
}

fn nearest(r: f32) -> u32 {
  let k = shell_of(r);
  return select(k, k + 1u, r - radii[k] > radii[k + 1u] - r);
}

fn bin_of(p: vec3f) -> u32 {
  let k = nearest(sqrt(dot(p, p) + 1e-20));
  return k * SECTORS + min(u32(turn(p.y, p.x) * f32(SECTORS)), SECTORS - 1u);
}

@compute @workgroup_size(64)
fn advance(@builtin(global_invocation_id) id: vec3u) {
  let n = thread(id);
  if (n >= N) { return; }
  let p = stars[n].p - centre[0].xyz;
  var a = vec3f(0.0);
  var base = FAR;
  if (FLAT) {
    let c = cell(p);
    if (within(c)) {
      base = 0u;
      let i = u32(c.x);
      let j = min(u32(c.y), NPHI - 1u);
      let k = u32(c.z);
      let d = c - vec3f(f32(i), f32(j), f32(k));
      a = mix(mix(mix(at(i, j, k), at(i, j, k + 1u), d.z),
                  mix(at(i, j + 1u, k), at(i, j + 1u, k + 1u), d.z), d.y),
              mix(mix(at(i + 1u, j, k), at(i + 1u, j, k + 1u), d.z),
                  mix(at(i + 1u, j + 1u, k), at(i + 1u, j + 1u, k + 1u), d.z), d.y), d.x);
    }
  }
  if (SHELLS) { a += shells(p, base); }
  let v = speeds[n].xyz + DT * a;
  speeds[n] = vec4f(v, 0.0);
  let moved = stars[n].p + DT * v;
  stars[n].p = moved;
  if (SHELLS) { atomicAdd(&bins[bin_of(moved - centre[1].xyz)], 1u); }
}

// Counting sort: start of each sector in its shell, start of each shell, then move.
@compute @workgroup_size(64)
fn count(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= NSHELL) { return; }
  var sum = 0u;
  for (var s = 0u; s < SECTORS; s++) {
    sum += atomicExchange(&bins[id.x * SECTORS + s], sum);
  }
  starts[id.x] = sum;
}

@compute @workgroup_size(1)
fn stack() {
  var sum = 0u;
  for (var k = 0u; k < NSHELL; k++) {
    let held = starts[k];
    starts[k] = sum;
    sum += held;
  }
}

@compute @workgroup_size(64)
fn move_(@builtin(global_invocation_id) id: vec3u) {
  let n = thread(id);
  if (n >= N) { return; }
  let bin = bin_of(stars[n].p - centre[1].xyz);
  let to = starts[bin / SECTORS] + atomicAdd(&bins[bin], 1u);
  sorted[to] = stars[n];
  sorted_speeds[to] = speeds[n];
}

@compute @workgroup_size(64)
fn deposit(@builtin(global_invocation_id) id: vec3u) {  // on the cylindrical grid
  let n = thread(id);
  if (n >= N) { return; }
  let c = cell(stars[n].p - centre[1].xyz);
  if (!within(c)) { return; }
  let i = u32(c.x);
  let j = min(u32(c.y), NPHI - 1u);
  let k = u32(c.z);
  let d = c - vec3f(f32(i), f32(j), f32(k));
  for (var q = 0u; q < 4u; q++) {
    let wide = (q & 1u) == 1u;
    let next = q > 1u;
    let w = select(1.0 - d.x, d.x, next) * select(1.0 - d.y, d.y, wide);
    let slot = ((i + (q >> 1u)) * NPHI + (j + (q & 1u)) % NPHI) * NZ + k;
    add(slot, w * (1.0 - d.z));
    add(slot + 1u, w * d.z);
  }
}

// inside at k, inside at k + 1, outside at k - 1, outside at k
var<private> sums: array<vec4f, TERMS>;

// Values are stored times the radius of their shell, to stay of order one.
fn scale(k: u32) -> f32 { return radii[max(k, 1u)]; }

fn flush(k: u32, kind: u32) {
  for (var t = 0u; t < TERMS; t++) {
    let s = sums[t];
    let slot = GRID + 2u * (kind * NSHELL * TERMS + k * TERMS + t);
    add(slot, s.x);
    add(slot + 1u, s.w);
    if (k < LAST) { add(slot + 2u * TERMS, s.y); }
    if (k > 0u) { add(slot - 2u * TERMS + 1u, s.z); }
    sums[t] = vec4f(0.0);
  }
}

fn gather(p: vec3f, r: f32, k: u32) {
  let n = p / r;
  var b = vec4f(0.0);
  var w = vec4f(0.0);
  if (k == 0u) {
    b.y = r / radii[1];
    w.y = 1.0;
    w.w = radii[1] / r;
  } else if (k == LAST) {
    b.x = r / radii[k];
    w.x = 1.0;
    b.z = radii[k - 1u] / r;
    w.z = scale(k - 1u) / r;
  } else {
    let f = (r - radii[k]) / (radii[k + 1u] - radii[k - 1u]);
    let low = 0.5 - 2.0 * f;
    let high = 0.5 + 2.0 * f;
    b = vec4f(r / radii[k], r / radii[k + 1u], radii[k - 1u] / r, radii[k] / r);
    w = vec4f(low, high, low * scale(k - 1u) / r, high * scale(k) / r);
  }
  if (r > radii[LAST]) { return; }
  var q: array<vec4f, LMAX + 1u>;
  q[0] = w;
  for (var l = 1u; l <= LMAX; l++) { q[l] = q[l - 1u] * b; }
  var wave = vec2f(1.0, 0.0);
  var first = 1.0;
  var term = 0u;
  for (var m = 0u; m <= LMAX; m++) {
    var a0 = 0.0;
    var a1 = first;
    for (var l = m; l <= LMAX; l++) {
      if (l > m) {
        let a = (f32(2u * l - 1u) * n.z * a1 - f32(l + m - 1u) * a0) / f32(l - m);
        a0 = a1;
        a1 = a;
      }
      sums[term] += a1 * wave.x * q[l];
      term++;
      if (m > 0u) {
        sums[term] += a1 * wave.y * q[l];
        term++;
      }
    }
    wave = vec2f(wave.x * n.x - wave.y * n.y, wave.y * n.x + wave.x * n.y);
    first *= f32(2u * m + 1u);
  }
}

@compute @workgroup_size(64)
fn deposit_shells(@builtin(global_invocation_id) id: vec3u) {
  let start = thread(id) * RUN;
  if (start >= N) { return; }
  var held = 0xFFFFFFFFu;
  var shell = 0u;
  var kind = 0u;
  for (var n = start; n < min(start + RUN, N); n++) {
    let p = sorted[n].p - centre[1].xyz;
    let r = sqrt(dot(p, p) + 1e-20);
    let k = nearest(r);
    var other = 1u;
    if (FLAT) { other = select(1u, 0u, within(cell(p))); }
    if (held != 0xFFFFFFFFu && (k != shell || other != kind)) { flush(shell, kind); }
    held = n;
    shell = k;
    kind = other;
    gather(p, r, k);
  }
  flush(shell, kind);
}

@compute @workgroup_size(64)
fn collect(@builtin(global_invocation_id) id: vec3u) {
  let n = thread(id);
  if (n < GRID) { mass[n] += MASS * take(n); }
}

@compute @workgroup_size(64)
fn collect_shells(@builtin(global_invocation_id) id: vec3u) {
  let n = thread(id);
  if (n >= 4u * NSHELL * TERMS) { return; }
  let k = (n / (2u * TERMS)) % NSHELL;
  moments[n] += MASS * take(GRID + n) / scale(k);
}

@compute @workgroup_size(64)
fn weigh(@builtin(global_invocation_id) id: vec3u) {  // for the density centre
  let start = thread(id) * 256u;
  if (start >= N) { return; }
  var sum = vec4f(0.0);
  for (var n = start; n < min(start + 256u, N); n++) {
    let p = (stars[n].p - centre[1].xyz) / CENTRE_SCALE;
    let f = 1.0 / (1.0 + dot(p, p));
    sum += f * f * vec4f(p, 1.0);
  }
  for (var c = 0u; c < 4u; c++) { add(CENTRE + c, sum[c]); }
}

@compute @workgroup_size(1)
fn collect_centre() {
  for (var c = 0u; c < 4u; c++) { centre[2][c] += MASS * take(CENTRE + c); }
}
