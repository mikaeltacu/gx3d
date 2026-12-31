// Field of a polar grid, flat or repeated on planes: the method of grid.py and
// cylinder.py. The transforms are plain sums, since few harmonics are kept.
// Arrays: mass (ring, spoke, plane), waves (m, wavenumber, ring).

fn times(a: vec2f, b: vec2f) -> vec2f { return vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
fn conj(a: vec2f) -> vec2f { return vec2f(a.x, -a.y); }

@compute @workgroup_size(64)
fn around(@builtin(global_invocation_id) id: vec3u) {  // to azimuthal harmonics
  let out = thread(id);
  if (out >= NM * NR * NZ) { return; }
  let z = out % NZ;
  let r = (out / NZ) % NR;
  let m = harmonics[out / (NZ * NR)];
  var sum = vec2f(0.0);
  for (var j = 0u; j < NS; j++) {
    sum += mass[(r * NS + j) * NZ + z] * conj(spokes[(m * j) % NPHI]);
  }
  rings[out] = sum;
}

@compute @workgroup_size(64)
fn upward(@builtin(global_invocation_id) id: vec3u) {  // to vertical wavenumbers
  let out = thread(id);
  if (out >= NM * NK * NR) { return; }
  let r = out % NR;
  let k = (out / NR) % NK;
  let m = out / (NR * NK);
  var sum = vec2f(0.0);
  for (var z = 0u; z < NZ; z++) {
    sum += times(rings[(m * NR + r) * NZ + z], conj(planes[(k * z) % NK]));
  }
  waves[out] = sum;
}

@compute @workgroup_size(64)
fn attract(@builtin(global_invocation_id) id: vec3u) {  // product with the Green functions
  let out = thread(id);
  if (out >= NC * NM * NK * NR) { return; }
  let r = out % NR;
  let k = (out / NR) % NK;
  let m = (out / (NR * NK)) % NM;
  let c = out / (NR * NK * NM);
  let below = k > NZ;  // negative wavenumber
  let row = (((c * NM + m) * NG + select(k, NK - k, below)) * NR + r) * NR;
  let column = (m * NK + k) * NR;
  var sum = vec2f(0.0);
  for (var s = 0u; s < NR; s++) { sum += green[row + s] * waves[column + s]; }
  if (c > 0u) { sum = vec2f(-sum.y, sum.x); }
  if (c == 2u && below) { sum = -sum; }
  pulls[out] = sum;
}

@compute @workgroup_size(64)
fn downward(@builtin(global_invocation_id) id: vec3u) {  // back to planes
  let out = thread(id);
  if (out >= NC * NM * NR * NZ) { return; }
  let z = out % NZ;
  let r = (out / NZ) % NR;
  let cm = out / (NZ * NR);
  var sum = vec2f(0.0);
  for (var k = 0u; k < NK; k++) {
    sum += times(pulls[(cm * NK + k) * NR + r], planes[(k * z) % NK]);
  }
  layers[out] = sum / f32(NK);
}

@compute @workgroup_size(64)
fn outward(@builtin(global_invocation_id) id: vec3u) {  // back to spokes, in x, y, z
  let out = thread(id);
  if (out >= NR * NPHI * NZ) { return; }
  let z = out % NZ;
  let j = (out / NZ) % NPHI;
  let r = out / (NZ * NPHI);
  var a = vec3f(0.0);
  for (var i = 0u; i < NM; i++) {
    let m = harmonics[i];
    let wave = spokes[(m * j) % NPHI] * select(2.0, 1.0, m == 0u);
    for (var c = 0u; c < NC; c++) {
      let f = layers[((c * NM + i) * NR + r) * NZ + z];
      a[c] += f.x * wave.x - f.y * wave.y;
    }
  }
  a /= f32(NPHI);
  let e = spokes[j];
  field[out] = vec4f(a.x * e.x - a.y * e.y, a.x * e.y + a.y * e.x, a.z, 0.0);
}
