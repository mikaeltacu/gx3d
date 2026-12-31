// Pull of all stars on some of them: _pull of cluster.py. Positions come as two
// numbers, a rounded value and the rest, so that close pairs keep their distance.
// Thread (i, part) sums the pull of CHUNK stars; `reduce` adds the parts up.

fn fixed(x: vec3f) -> vec3f { return bitcast<vec3f>(bitcast<vec3u>(x)); }  // forbids reordering

@compute @workgroup_size(64)
fn pull(@builtin(global_invocation_id) id: vec3u) {
  let n = thread(id);
  let i = job[1u + n / PARTS];
  let part = n % PARTS;
  if (n >= job[0] * PARTS) { return; }
  let here = places[i].xyz;
  let rest = rests[i].xyz;
  let speed = speeds[i].xyz;
  var a = vec4f(0.0);
  var j = vec3f(0.0);
  for (var k = part * CHUNK; k < min((part + 1u) * CHUNK, N); k++) {
    let d = fixed(places[k].xyz - here) + (rests[k].xyz - rest);
    let v = speeds[k].xyz - speed;
    let inverse = select(1.0 / (dot(d, d) + SOFT2), 0.0, k == i);
    let phi = places[k].w * sqrt(inverse);
    let q = phi * inverse;
    a += vec4f(q * d, -phi);
    j += q * (v - 3.0 * dot(d, v) * inverse * d);
  }
  parts[2u * n] = a;
  parts[2u * n + 1u] = vec4f(j, 0.0);
}

@compute @workgroup_size(64)
fn reduce(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= job[0]) { return; }
  var a = vec4f(0.0);
  var j = vec4f(0.0);
  for (var part = 0u; part < PARTS; part++) {
    a += parts[2u * (id.x * PARTS + part)];
    j += parts[2u * (id.x * PARTS + part) + 1u];
  }
  totals[2u * id.x] = a;
  totals[2u * id.x + 1u] = j;
}
