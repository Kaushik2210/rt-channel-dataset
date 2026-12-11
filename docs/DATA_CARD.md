---
license: odbl
pretty_name: Ray-traced radio channels, Munich
tags:
  - wireless
  - channel-estimation
  - localization
  - ray-tracing
  - sionna
size_categories:
  - 10K<n<100K
---

# Ray-traced radio channels, Munich

10,000 simulated downlink channels from one base station to street-level
receivers around the Frauenkirche in Munich, with position and propagation
labels. Made with [Sionna RT](https://github.com/NVlabs/sionna-rt).

Code to generate and load it:
https://github.com/Kaushik2210/rt-channel-dataset

## What is in it

| Field | Shape per sample | Meaning |
|---|---|---|
| `h` | (8, 256), complex64 | channel frequency response: antennas × subcarriers |
| `position` | (3,) | receiver x, y, z in metres, scene coordinates |
| `los` | scalar | 1 if a direct path exists |
| `path_gain_db` | scalar | total path gain, averaged over antennas |
| `delay_spread_ns` | scalar | RMS delay spread |
| `first_delay_ns` | scalar | arrival time of the first path |
| `n_paths` | scalar | number of paths found |
| `split` | scalar | 0 train, 1 validation, 2 test |

Splits: 6,987 train, 1,488 validation, 1,525 test. Whole 20 m map blocks go into
one split.

| | Line of sight (55.2%) | Blocked (44.8%) |
|---|---|---|
| Median path gain | -75.6 dB | -93.4 dB |
| Median delay spread | 94 ns | 25 ns |
| Median number of paths | 16 | 3 |

## How it was made

| Setting | Value |
|---|---|
| Carrier | 3.5 GHz |
| Subcarriers | 256, spaced 30 kHz |
| Base station | 8-element horizontal array, TR 38.901 pattern, at (8.5, 21, 27) m, facing (45, 90, 1.5) |
| Receiver | one isotropic antenna, 1.5 m high |
| Area | x and y from -150 to 150 m, outdoor points only |
| Propagation | line of sight, reflection, refraction; up to 4 bounces |
| Rays | 1,000,000 per transmitter, 100 receivers per run |
| Seed | 0 |

## Baseline

A small CNN on the delay-domain channel, tested on unseen blocks (one run):

| Task | Result | Guess ignoring the channel |
|---|---|---|
| Line-of-sight accuracy | 98.5% | 62.4% |
| Median position error | 6.7 m | 91.9 m |
| Median position error, time of flight hidden | 13.7 m | 91.9 m |

## Good for

Learning and trying out ideas in ML for wireless: line-of-sight detection,
positioning from channel state, channel compression.

## Not good for

- **Claims about real networks.** Nothing here was compared with measurements.
- **Coverage studies.** Points no ray reached (7,193 of those tried) were dropped.
- **Shadowed areas in detail.** Diffraction and diffuse scattering were off,
  which is the likely reason blocked points have so few paths.
- **Generalising across places.** One city square, one base station, nothing moving.

Note that `h` keeps the true time of flight, which assumes a receiver perfectly
synchronised with the base station.

## Licence and attribution

The scene geometry comes from [OpenStreetMap](https://www.openstreetmap.org/copyright),
© OpenStreetMap contributors, licensed under the Open Data Commons Open Database
License (ODbL). This dataset is computed from that geometry and is released under
the same licence.
