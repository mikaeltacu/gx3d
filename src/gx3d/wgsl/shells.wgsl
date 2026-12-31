// Mass inside and outside every shell: SphereGrid.sweep, on the GPU.
// moments (kind, shell, term, inside or outside) -> coef (felt where, shell, term).

const TERMS = (LMAX + 1u) * (LMAX + 1u);

@compute @workgroup_size(1)
fn recentre() {
  centre[1] += vec4f(CENTRE_SCALE * centre[2].xyz / centre[2].w, 0.0);
  centre[2] = vec4f(0.0);
}

@compute @workgroup_size(1)
fn settle() { centre[0] = centre[1]; }

@compute @workgroup_size(1)
fn sweep(@builtin(global_invocation_id) id: vec3u) {
  let t = id.x;
  let degree = degrees_[t];
  let weight = weights[t];
  let spill = NSHELL * TERMS;
  var own_sum = 0.0;
  var spill_sum = 0.0;
  for (var k = 0u; k < NSHELL; k++) {
    if (k > 0u) {
      let ratio = radii[k - 1u] / radii[k];
      var shrink = ratio;
      for (var l = 0u; l < degree; l++) { shrink *= ratio; }
      own_sum *= shrink;
      spill_sum *= shrink;
    }
    own_sum += weight * moments[2u * (k * TERMS + t)];
    spill_sum += weight * moments[2u * (spill + k * TERMS + t)];
    let near = spill_sum + rigid[k * TERMS + t].x;
    coef[k * TERMS + t].x = near;
    coef[spill + k * TERMS + t].x = near + own_sum;
  }
  own_sum = 0.0;
  spill_sum = 0.0;
  for (var up = 0u; up < NSHELL; up++) {
    let k = NSHELL - 1u - up;
    if (up > 0u) {
      let ratio = radii[k] / radii[k + 1u];
      var shrink = 1.0;
      for (var l = 0u; l < degree; l++) { shrink *= ratio; }
      own_sum *= shrink;
      spill_sum *= shrink;
    }
    own_sum += weight * moments[2u * (k * TERMS + t) + 1u];
    spill_sum += weight * moments[2u * (spill + k * TERMS + t) + 1u];
    let near = spill_sum + rigid[k * TERMS + t].y;
    coef[k * TERMS + t].y = near;
    coef[spill + k * TERMS + t].y = near + own_sum;
  }
}
