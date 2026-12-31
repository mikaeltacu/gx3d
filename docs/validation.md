# Validation

## 1. Published mode: cold Kuzmin-Toomre disc

Circular orbits, softening 0.367879, 15,000 particles in a quiet start. This is GALAXY's
standard test (`EXAMPLES/p2d`). For m = 2, linear theory predicts ω = 0.540 + 0.158i. Two modes
are fitted between t = 10.4 and 62.4.

| | ω | difference |
|---|---|---|
| linear theory | 0.540 + 0.158i | |
| GALAXY 16.11, compiled here | 0.5387 + 0.1598i | −0.2 %, +1.1 % |
| GX3D, same particles | 0.5387 + 0.1598i | −0.2 %, +1.1 % |

`gx3d validate` repeats this test with GX3D's own initial conditions: 0.5387 + 0.158i.

GALAXY's `modefit` program, applied to the same run, also gives 0.5387 + 0.1598i, so GX3D's
fitting is checked too.

## 2. Particle by particle

Same particles, same grid, same time step in both codes:

| t | median distance between the two codes | median radial displacement due to the mode |
|---|---|---|
| 40 | 6.0 × 10⁻⁵ | 1.2 × 10⁻³ |
| 60 | 1.1 × 10⁻³ | 2.3 × 10⁻² |

The difference stays twenty times smaller than the effect measured. It grows with the
instability, which amplifies any rounding difference.

## 3. Warm disc: Kalnajs isochrone (index 12)

120,000 particles drawn from the distribution function by GALAXY, one mode fitted between
t = 15 and 45.

| softening | GALAXY | GX3D |
|---|---|---|
| 0.05 | 0.4703 + 0.1498i | 0.4703 + 0.1499i |
| 0.1 | 0.3558 + 0.0362i | 0.3557 + 0.0360i |
| 0.2 | 0.2806 + 0.0944i | 0.2803 + 0.0944i |

These numbers compare two codes on one draw, nothing more. GALAXY places the particles on
their rings at random, and ω changes a lot from one draw to another. Over five draws, two of
them on a Mac (Apple M5 Pro, gfortran 16.1):

| softening | frequency | growth |
|---|---|---|
| 0.05 | 0.282 to 0.473 | 0.137 to 0.164 |
| 0.1 | 0.282 to 0.455 | 0.036 to 0.090 |
| 0.2 | 0.279 to 0.297 | 0.076 to 0.094 |

In each of them the two codes agree to better than 0.002. But a single run of this kind does
not measure ω reliably. In the fifth draw, at 0.05, the mode rises above the noise only after
t ≈ 35: fitted between 15 and 45, it comes out at 0.282 + 0.138i; fitted between 35 and 60 with
two modes, GALAXY gives 0.4618 + 0.1328i, close to the theory of section 4 (0.4669 + 0.1330i).
At 0.1 and 0.2, changing the window is not enough.

## 4. Warm disc: comparison with linear theory

The value published for this disc, 0.59 + 0.21i (Kalnajs 1978), holds without softening. A grid
always has some, which slows the mode down. `LinearModes` therefore computes the exact mode at
any softening, by Kalnajs' matrix method, with neither particles nor grid. Without softening it
gives 0.5825 + 0.2153i, the published value to 1.3 % in frequency and 2.5 % in growth. The
result changes by only 0.0004 when the calculation is refined or the disc is cut at R = 4.

GX3D, 1,048,576 particles (524,288 orbits), mean of three draws:

| softening | theory | GX3D | frequency difference | growth difference (range of the draws) |
|---|---|---|---|---|
| 0.1 | 0.3925 + 0.0997i | 0.3902 + 0.1010i | −0.6 % | +1.3 % (−1 to +5 %) |
| 0.05 | 0.4669 + 0.1330i | 0.4668 + 0.1352i | 0.0 % | +1.7 % (−1 to +6 %) |
| 0.02 | 0.5306 + 0.1730i | 0.5412 + 0.1774i | +2.0 % | +2.5 % (+1 to +4 %) |
| 0.01 | 0.5555 + 0.1922i | 0.5713 + 0.2115i | +2.8 % | +10 % (+6 to +13 %) |

![Warm disc](../validation/warm.png)

**Why growth used to come out 25 to 40 % too high.** Too few particles. At softening 0.02,
three draws per line:

| particles | growth, difference from theory |
|---|---|
| 65,536 | +34 % |
| 262,144 | +15 % |
| 1,048,576 | +2.5 % |

The earlier extrapolation started from 40,000 orbits and amplified this bias. Doubling the
resolution of the grid changed nothing.

**What remains limited.** At 0.01 even more particles would be needed. GX3D does not reach zero
softening itself: the theory makes the link with the published value.

The mode is started by a very weak impulse (`LinearModes.excite`) and fitted with two modes.
GALAXY, with its method without softening (SFP) and 120,000 particles, gives here 0.58 to 0.60
+ 0.21 to 0.22i for windows from t = 10 or later to 40 or later.

## 5. In 3D, against GALAXY

Same particles, 500 steps of 0.02, degree 4 for the shells, m ≤ 8 for the disc. Distances
between the two codes at t = 10:

| | particles | median displacement | median difference | 99 % below |
|---|---|---|---|---|
| distorted Plummer sphere (`s3d`) | 100,000 | 1.8 | 2.1 × 10⁻⁴ | 8.3 × 10⁻⁴ |
| disc in a live halo (`hybrid`), disc | 60,000 | 2.3 | 3.6 × 10⁻⁴ | 1.5 × 10⁻² |
| … halo | 100,000 | 5.1 | 5.7 × 10⁻⁵ | 3.1 × 10⁻³ |

Running GX3D in double precision does not change these differences.

## 5 bis. On the graphics card

The same comparisons, repeated with the graphics engine (`python validation/compare.py gpu` and
`compare3d.py gpu`), give the same differences from GALAXY: cold disc 0.5387 + 0.1598i,
isochrone to 3 × 10⁻⁴, sphere 2.1 × 10⁻⁴, 3D disc 3.6 × 10⁻⁴, halo 5.7 × 10⁻⁵. Cards compute in
32 bits: against a double-precision run, the median difference after 25 steps is 1 to
7 × 10⁻⁷, the same as that of the processor in single precision. For clusters the force is
accurate to 10⁻⁶, even for a pair 10⁻⁶ apart. These measurements were made on an emulated card
(Mesa llvmpipe).

On an M5 Pro Mac (Metal), the 3D cases and the cold disc give the same differences again, and
`gx3d validate` the same modes on the card and on the processor.

## 6. 3D equilibria

Eddington's formula recovers Plummer's exact distribution function to better than 10⁻⁴. Over
20 time units, the radii containing 5 to 90 % of the mass move by 1 % at most (Plummer,
Hernquist, King). A stable disc (m = 0 only) in a live halo keeps its radii containing 5 to
90 % of the mass to 5 % (2.5 % from half the mass outwards) and its energy to 10⁻⁴, with
100,000 and 200,000 particles. It thickens by 12 to 17 % beyond R = 2.

## 7. Clusters: core collapse

Plummer clusters of 500 equal stars, N-body units. Giersz and Heggie (1994, MNRAS 270, 298,
table 2) give, over 56 clusters, the median date of the first pair with a binding energy above
a threshold (3/2 kT is the mean kinetic energy of a star). GX3D, 168 clusters, counting only the
pairs that last:

| threshold | published (56 clusters) | GX3D (168 clusters) |
|---|---|---|
| 3 kT | 135 | 120 ± 4 |
| 10 kT | 151 | 145 ± 4 |

The paper gives no error; resampling our runs, a median over 56 clusters is uncertain by 7.
At 10 kT the two dates are compatible (0.8 times the combined error). At 3 kT, GX3D is 11 %
earlier, twice the combined error: chance alone is unlikely. The cause is not established; the
paper may not count pairs exactly as we do. A code written independently from the GX3D manual
finds the same dates as GX3D (124 and 152). At 1 kT (119 published, 67 ± 4 here) the comparison
is meaningless: the paper counts only the pairs that its code treats apart, we count all pairs,
even loose ones.

The paper puts the end of the collapse at 164: this is the minimum of the central potential
averaged over all the clusters, published without an error and judged very uncertain by its
authors for 500 stars. Earlier versions of GX3D compared it with the formation of the first
very tight pair (166 ± 6 over 12 clusters, 155 ± 4 over 48): that is not the same quantity.

## 8. Automatic tests

`pytest` runs 211 tests in about three minutes, without a real graphics card (the one that Mesa
emulates is enough; with no card at all, those tests are skipped). Each compares the code with
a result obtained in another way:

| File | Content |
|---|---|
| `test_models.py`, `test_particles.py` | mass models, random draws, GALAXY 2D files |
| `test_flat.py` | polar grid, 2D integration, modes, linear theory |
| `test_grids3d.py` | cylindrical grid and shells against direct sums and Legendre polynomials |
| `test_galaxy3d.py` | equilibria, 3D integration, each mass felt exactly once |
| `test_cluster.py` | direct force, Kepler, figure-eight orbit, fourth order of the Hermite scheme |
| `test_gpu.py` | graphics card against processor |
| `test_program.py`, `test_validation_tools.py` | files, commands, pictures, movies, exchange with GALAXY |
| `test_reference.py` | small double-precision runs against `reference.json` |

For anyone rewriting GX3D, `reference.json` is the judge: the same method with the same
conventions must give these numbers to 10⁻⁶. `reference.py` produces them.

`python tests/mutants.py` puts errors one by one into a copy of the code (sign, coefficient,
index) and checks that the tests notice them all.

## Repeat the comparison

```sh
validation/run_galaxy.sh galaxy.tar        # compile GALAXY and run its calculations
python validation/compare.py               # run gx3d, compare, draw the figure
python validation/compare3d.py prepare     # before run_galaxy.sh, for the 3D cases
python validation/compare3d.py             # section 5
python validation/collapse.py              # section 7, 20 minutes
python validation/warm.py                  # section 4; delete warm.json to recompute everything (5 min)
```

gfortran, gcc and make are needed. PGPLOT is not.
