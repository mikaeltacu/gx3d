// Shared by all programs. WGSL has neither 64-bit numbers nor atomic floats in its
// portable core, so sums over particles use 64-bit integers made of two 32-bit words.
// They cannot overflow in practice and do not depend on the order of the particles.

const ROW = 2097152u;  // threads per row of a large dispatch, see gpu.py

fn thread(id: vec3u) -> u32 { return id.x + id.y * ROW; }

// The polynomials of kernels.py: the built-in log and atan2 may be too coarse.
fn log_(x: f32) -> f32 {
  let bits = bitcast<i32>(x);
  let exponent = (bits - 0x3F3504F3) >> 23u;
  let mantissa = bitcast<f32>(bits - (exponent << 23u));
  let s = (mantissa - 1.0) / (mantissa + 1.0);
  let z = s * s;
  return s * (2.0 + z * (0.6666667 + z * (0.4 + z * (0.28571429 + z * 0.22222222))))
    + f32(exponent) * 0.6931471805599453;
}

// Angle of (x, y) as a fraction of a turn in [0, 1].
fn turn(y: f32, x: f32) -> f32 {
  let ax = abs(x);
  let ay = abs(y);
  let t = min(ax, ay) / (max(ax, ay) + 1e-30);
  let z = t * t;
  var p = 0.0028662257;
  p = p * z - 0.0161657367;
  p = p * z + 0.0429096138;
  p = p * z - 0.0752896400;
  p = p * z + 0.1065626393;
  p = p * z - 0.1420889944;
  p = p * z + 0.1999355085;
  p = p * z - 0.3333314528;
  var a = (t + t * z * p) * 0.15915494309189535;
  a = select(a, 0.25 - a, ay > ax);
  a = select(a, 0.5 - a, x < 0.0);
  return select(a, 1.0 - a, y < 0.0);
}
