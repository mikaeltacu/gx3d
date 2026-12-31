# Method

At each time step:

1. **Mass.** Each particle shares its mass between the four neighbouring grid points (linear
   interpolation in angle and in ring number).
2. **Field.** Fourier transform in azimuth, then, for each harmonic m, a matrix product over
   the rings: a_m(R_i) = Σ_u G_m(R_i, R_u) M_m(R_u). The matrices G_m are computed once at the
   start. The radial and azimuthal accelerations are computed directly, without
   differentiating the potential, then converted to x and y at the grid points.
3. **Motion.** The acceleration is interpolated with the same weights as the mass, then
   leapfrog: v(t + dt/2) = v(t − dt/2) + a(t) dt, x(t + dt) = x(t) + v(t + dt/2) dt.

Using the same weights both ways ensures that a particle exerts no force on itself, to the
accuracy of the softening and of the harmonics kept.

**Grid.** Rings R_u = h (exp(2πu/N_φ) − 1): fine cells at the centre, no hole. Choose `unit`
and `spokes` so that the cells are not much larger than the softening in the region studied.

**Softening.** Plummer: potential −1/√(d² + ε²). In a 2D disc it mimics the thickness of the
disc and weakens instabilities.

**Harmonics.** Only the requested m act. Cutting the large ones removes shot noise. To study a
single mode, keep that harmonic and replace the m = 0 force by that of the model
(`rigid=disc`).

**Symmetry.** `symmetry=2` imposes a twofold symmetry and follows only half a disc.

**Edge of the grid.** A particle that has left the grid is attracted by the total mass, placed
at the centre, but no longer acts on the others. Energy is then no longer conserved exactly: if
many particles leave, add rings (`rings`). This is cheap, because their radius grows
exponentially.

**Precision.** Particles in single precision, grid and field in double.
`Simulation(..., double=True)` puts everything in double, as a check.

## In 3D

**Disc.** The same polar grid, repeated on evenly spaced planes. The Fourier transform is also
taken in z, over twice as many planes to avoid periodic images. The default softening is the
cubic spline: the force is exactly Newtonian beyond two softening lengths.

**Halo.** Expansion in spherical harmonics up to degree `l_max`, around the centre. Only the
radius is discretised, into shells. No softening.

Below the first shell (radius r₁), the terms of the mass inside equal their value at r₁ times
(r/r₁)^(l+2), as for a density that is regular at the centre. Without this they diverge there.

**Together.** The disc feels its cylindrical grid and the shells of the halo. The halo feels
the shells of the halo and those of the disc. A disc star that leaves the cylindrical grid
moves to the shells, then comes back.

**Centre.** A live halo drifts a little. `recentre` puts the grids back on the densest point at
regular intervals.

**Initial conditions.** Spheres: Eddington's formula in the total potential, hence an exact
equilibrium if everything is spherical. The disc enters it as a mass spread over spheres.
Disc: Jeans equations in the field of the grid.

**Clusters.** Every star attracts all the others. Fourth-order Hermite scheme, with an
individual time step for each star, in powers of two.

First step: the power of two below 0.1 √η min(A/|ȧ|, √|φ|/A), where A is the larger of |a| and
φ²/M, and M the total mass. The second time is that of the fall, which matters for stars
released at rest. φ²/M is a floor for a star whose attractions cancel. Later steps: Aarseth's
criterion; if |a| < 10⁻¹² φ²/M, it is only rounding noise and φ²/M replaces it.

## On the graphics card

The programs are written once, in the language of WebGPU (WGSL), which the `wgpu` library
translates for Metal or Vulkan. Particles, grids and field stay on the card; the processor
reads the state back only for pictures and diagnostics.

- **Mass sums.** Thousands of threads add to the same cell. The sums are therefore made in
  64-bit integers: no loss, and independent of the order.
- **Field.** Few harmonics: the Fourier transforms are plain products.
- **Shells.** The stars are sorted by shell at every step. Each thread adds up 32 neighbours
  before touching the shared sum.
- **Clusters.** A position is held in two 32-bit numbers, to keep the exact distance between
  close stars. The integrator stays in 64 bits on the processor.

`double=True` exists only on the processor.

## Differences from GALAXY

| | GALAXY | GX3D |
|---|---|---|
| Geometries | 2D, 3D, spherical, tree… | 2D polar, cylindrical, spherical, direct sum |
| Time step | by blocks | single (individual for clusters) |
| Outside the grid | by option; no force in the cases compared | attraction of the total mass |
| Parallelism | MPI | graphics card or threads |
