const UNIT = 1048576.0;  // 2^20 steps in one

fn add_words(slot: u32, low: u32, high: u32) {
  let before = atomicAdd(&tally[2u * slot], low);
  let carry = select(0u, 1u, before + low < before);
  if (high + carry != 0u) { atomicAdd(&tally[2u * slot + 1u], high + carry); }
}

fn add(slot: u32, value: f32) {
  let size = abs(value) * UNIT;
  let top = floor(size / 4294967296.0);
  var low = u32(size - top * 4294967296.0 + 0.5);
  var high = u32(top);
  if (value < 0.0) {
    low = ~low + 1u;
    high = ~high + select(0u, 1u, low == 0u);
  }
  add_words(slot, low, high);
}

// Read a sum and set it to zero.
fn take(slot: u32) -> f32 {
  var low = atomicExchange(&tally[2u * slot], 0u);
  var high = atomicExchange(&tally[2u * slot + 1u], 0u);
  let negative = high >= 0x80000000u;
  if (negative) {
    low = ~low + 1u;
    high = ~high + select(0u, 1u, low == 0u);
  }
  let value = (f32(high) * 4294967296.0 + f32(low)) / UNIT;
  return select(value, -value, negative);
}
