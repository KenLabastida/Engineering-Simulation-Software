# How far to trust each result

"Tests pass" is not the same as "matches reality". This page lists what has been compared with
theory or published values, and what has not. **Nothing here has been compared with your own
measurements yet.** Do that before using numbers in a thesis, proposal, patent or design.

## Checked against known answers

| Case | Expected | Draft | Standard | Fine |
| --- | --- | --- | --- | --- |
| Venturi, pressure drop to the throat (Pa) | 8,899 (Bernoulli) | 8,964 | 9,169 | 10,102 |
| Venturi, throat speed (m/s) | 4.34 (continuity) | 4.36 | 4.40 | 4.62 |
| Cube on the ground, drag coefficient | about 1.05 to 1.3 (published) | 1.15 | 1.23 | 1.28 |
| 2 m tank feeding a square duct (m/s) | 5.79 (friction factor 0.02) | 6.25 | 5.81 | – |
| Filter with K = 20 at 1 m/s (Pa) | 9,964 | 10,066 | – | – |
| Fan curve in a room with a window (m³/s) | 1.74 (hand balance) | 1.74 | 1.59 | – |
| Flat metal roof, absorbed sunlight (W) | 12,480 | 12,695 | – | – |

Mass balance error is below 0.01% in these cases. Heat in and heat out agree within 2%.
The tests in `tests/test_validation.py` keep these results from drifting.

## Known limits

**Built-in 3D solver**
- Steady results only. No moving parts, free water surfaces, boiling or water hammer.
- Turbulence is handled by the grid itself plus wall friction, not by a turbulence model.
  Pressure recovery after a sudden widening (such as the venturi outlet) is uncertain: the total
  venturi loss rose from 5.6 to 7.9 kPa between Draft and Fine.
- Parts under about 4 cells wide are approximate. The app warns about ports and fans.
- Straight-pipe friction is approximate (151 Pa against 85 Pa by Darcy in a short duct).
  Use the Darcy equation for long pipes.
- Surface temperatures are steady-state: thick concrete would lag behind the sun in reality.
  Hot-spot temperatures move with the grid (74 °C and 84 °C for the sample house roof on Draft and
  Standard). Part averages are steadier. Every surface radiates to surroundings at air temperature.
- Sunlight is the direct beam only, in solar time. Diffuse sky light is not included.
- Pressures leave out the static weight of the fluid.

**Fan by power**: without a maker's curve the stall point is unknown, so pressure is capped at three
times the free-air velocity pressure. Use "Fan or pump by curve" when a curve is available.

**OpenFOAM**: external flow only, first-order schemes, no boundary-layer mesh, pressure drag only.

**Ram pump**: one-dimensional. Valve motion uses assumed weights and travel, not your valve's
data. Vapour pockets are modelled; air drawn in through the waste valve is not.

**Standalone HTML studios**: these still use the first version's simplified 3D solver and tuned heat
constants, so treat their 3D numbers as illustrations. Only the ram pump time limit was fixed there.
