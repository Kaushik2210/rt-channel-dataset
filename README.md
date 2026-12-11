# rt-channel-dataset

Generate a labelled radio channel dataset by ray tracing a 3D city with
[Sionna RT](https://github.com/NVlabs/sionna-rt), and load it in PyTorch.

![The Munich dataset on a map: signal strength, line of sight, and train/val/test blocks](results/munich.png)

One base station with 8 antennas (red star), 10,000 receivers at street level,
3.5 GHz, 256 subcarriers spaced 30 kHz apart.

## Is the data any use?

A small CNN, trained on the channel alone and tested on map blocks it never saw:

| Task | CNN | Guess that ignores the channel |
|---|---|---|
| Line of sight or blocked (accuracy) | **98.5%** | 62.4% |
| Where is the receiver (median error) | **6.7 m** | 91.9 m |

Two checks on how to read those numbers:

| Variant | LOS accuracy | Median position error |
|---|---|---|
| As above | 98.5% | 6.7 m |
| Time of flight hidden (`--no-timing`) | 96.7% | 13.7 m |
| Random split instead of block split | 99.0% | 5.0 m |

- **Half of the positioning accuracy comes from timing.** The stored channel
  keeps the true time of flight, which a real receiver only has if its clock is
  synchronised with the base station.
- **A random split flatters the model.** Neighbours a couple of metres apart see
  nearly the same channel, so this dataset splits by 20 m block.

Single training run each, one seed.

## Load it

```python
from torch.utils.data import DataLoader
from chandata.torch_data import ChannelDataset

train = ChannelDataset("data/munich", split="train")   # or "val", "test"
x, labels = next(iter(DataLoader(train, batch_size=32)))
x.shape                    # (32, 2, 8, 256): real/imag, antennas, subcarriers
labels["position"].shape   # (32, 3), metres
```

`x` is scaled to unit power per sample. The signal strength that scaling removes
is in `labels["path_gain_db"]`.

| Label | Meaning |
|---|---|
| `position` | receiver x, y, z in metres, scene coordinates |
| `los` | 1 if a direct path exists |
| `path_gain_db` | total gain over all paths, averaged over antennas |
| `delay_spread_ns` | RMS delay spread |
| `first_delay_ns` | arrival time of the first path |
| `n_paths` | number of paths found |

On disk it is compressed `.npz` shards plus a `manifest.json` holding every
generation setting and a SHA-256 per shard.

## Download it

The data (145 MB) is on Hugging Face:
[svkaushik/rt-channels-munich](https://huggingface.co/datasets/svkaushik/rt-channels-munich).
After `pip install huggingface_hub`:

```python
from huggingface_hub import snapshot_download
from chandata.torch_data import ChannelDataset

root = snapshot_download("svkaushik/rt-channels-munich", repo_type="dataset")
train = ChannelDataset(root, split="train")
```

## Generate it

Or make it yourself, which took about 19 minutes on a laptop CPU.

```
pip install -r requirements.txt
python generate.py --samples 10000 --out data/munich
python preview.py data/munich results/munich.png
python baseline.py data/munich --epochs 15
```

**Without an NVIDIA GPU**, Sionna RT also needs the LLVM library. On Windows,
get `LLVM-C.dll` from an [LLVM release](https://github.com/llvm/llvm-project/releases)
(it is in `bin/`) and point to it:

```
$env:DRJIT_LIBLLVM_PATH = "C:\path\to\LLVM-C.dll"
```

I used LLVM 23.1.7 with sionna-rt 2.2.1.

## How I checked it

On 100 random receivers (63 of them covered):

- The line-of-sight label matched a separate ray test against the buildings on all 63.
- For line-of-sight receivers, the first delay equalled distance / speed of light
  to within a fraction of a millimetre.
- My frequency response matched Sionna's own `paths.cfr` (relative error 3e-7),
  checked on one receiver.

`pytest` runs the tests for the maths, file format, split and loader. They do
not need Sionna.

## Limits

- One scene, one base station, nothing moving.
- Reflection and refraction up to 4 bounces. **No diffraction or diffuse
  scattering**, so shadowed spots have fewer paths than in reality.
- Points that no ray reached (about 4 in 10 of those tried) are left out, so the
  dataset says nothing about coverage holes.
- Simulated only. It has not been compared with measurements.
- Receivers have a single antenna.

## Licence of the data

The Munich scene ships with Sionna RT and is built from OpenStreetMap data
(© OpenStreetMap contributors, [ODbL](https://www.openstreetmap.org/copyright)).
If you share generated data, credit OpenStreetMap and use the same licence. See
the [data card](docs/DATA_CARD.md). A longer write-up is in
[docs/blog.md](docs/blog.md).
