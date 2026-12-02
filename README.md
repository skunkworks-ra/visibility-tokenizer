# visibility-tokenizer

`vistok` finds RFI in radio interferometer data by looking at the data
itself. It works on every visibility at the resolution it was recorded
at. No averaging, no blocking, and no amplitude threshold for you to pick.

## What it looks like

**Clustering.** Every point below is one pixel of data, squashed down to
two dimensions. Pixels that behave alike end up in the same cluster, and
each cluster gets a name from how bright it is and how coherent its phase
is. The RFI clusters (red and orange) sit well above the clean continuum.
Nobody set a threshold to make that happen.

![Cluster diagnostics](figures/cluster_diagnostics.png)

**Flagging.** One baseline of VLA L-band data, before and after. The
bright vertical bands in the top waterfall are RFI. After vistok they are
flagged (the white gaps), and the spikes in the median spectrum at the
top are gone.

![Waterfall before and after flagging](figures/flagging_waterfall.png)

**Does flagging cost you anything?** `vistok rescue-image` makes four
images: what both flaggers keep, what only vistok keeps, vistok on the
full band, and tfcrop + rflag on the full band. On this calibrator the
tfcrop + rflag image is striped (RMS 16.25 mJy/beam, dynamic range 513)
and the vistok image is clean (RMS 1.30 mJy/beam, dynamic range 6,423).
The data only vistok keeps is 15.17% of the pixels, and on its own it
still images to a dynamic range of 4,022.

![Calibrator, vistok against tfcrop + rflag](figures/rescue_calibrator.png)

Same comparison on a science target, calibrated from its calibrators.
Vistok gets an RMS of 0.0655 mJy/beam (dynamic range 170.8). tfcrop +
rflag gets 0.1087 mJy/beam (98.8).

![Target, vistok against tfcrop + rflag](figures/rescue_target.png)

## Install

You need [pixi](https://pixi.sh). The lock file is committed. Pick the
environment that matches what you want to do:

| Environment | What it adds | Use it for |
|:--|:--|:--|
| `dev` | pytest, GPU torch | tests and plots |
| `ms` | casatools, casatasks | reading and writing a Measurement Set |
| `flag` | `ms` plus GPU | `vistok flag` |
| `bench` | `flag` plus AOFlagger | `benchmark`, `rescue-image`, `target-image` |

```bash
pixi run -e dev test
pixi run -e bench vistok --help
```

## Flagging a Measurement Set

vistok works on your MS in place. You do not need to copy it first.

**1. Compute the masks.** This does not touch your MS. It writes the
masks and a report to the run directory. Calibrators and targets are
separate runs. You tell vistok which one each field is with `--role
calibrator` or `--role target` (`listobs` tells you which is which), and
you give it one field ID and its own `<run_dir>` per run. vistok does not
guess the role, and `target-image` below needs one finished run per role.

```bash
pixi run -e flag vistok flag <ms> --model model --out <run_dir> \
    --field <field_id> --role <calibrator|target> --action calculate
```

Always pass `--action calculate` the first time. Without it vistok
applies the flags straight away.

**2. Look at what it found.** `<run_dir>/report.json` has the flag
fractions for each field, and `<run_dir>/plots/` has a waterfall of one
baseline before and after. To see the clusters:

```bash
pixi run -e dev python scripts/cluster_plot.py <run_dir>
```

That plot needs the `_work/` folder in the run directory, so don't use
`--clean-work` if you want it.

**3. Apply.** When you like what you see, run step 1 again with
`--action apply`. vistok saves a `.flagversions` backup first and adds
its masks to the flags already in the MS. Add `--clear-first` if you
want to throw the old flags away instead.

By default vistok will write to whichever MS you hand it. If you want it
to refuse any MS outside a particular folder, pass `--allow-prefix <dir>`.

**4. Check it by calibrating.** Run bandpass, gain and applycal, then
look at the corrected spectrum of a calibrator. Flat is a pass. A spike
is RFI that the mask missed.

`examples/flag_ms.sh <ms> <field_id> <calibrator|target> <out_dir> [calculate|apply] [device]`
wraps step 1 if you would rather not type the whole command.

## Comparing against tfcrop and rflag

Each of these needs `--out <dir>`, and `vistok <command> --help` lists
the rest.

`benchmark` flags a calibrator with tfcrop, rflag, AOFlagger and vistok
(and with nothing, for reference), calibrates each one, and compares the
corrected spectra:

```bash
pixi run -e bench vistok benchmark <cal.ms> --model model --out <dir>
```

`rescue-image` makes the four images shown above: vistok, the comparator
(rflag unless you say otherwise), the data both keep, and the data only
vistok keeps:

```bash
pixi run -e bench vistok rescue-image <cal.ms> --model model --out <dir>
```

`target-image` calibrates a target from its calibrators, once after
tfcrop + rflag and once after vistok, and images the target both ways.
It takes one single-field MS for each role, each with its finished
`vistok flag` run directory, so run step 1 on all three first:

```bash
pixi run -e bench vistok target-image \
    --flux-cal <ms> <run> --phase-cal <ms> <run> --target <ms> <run> \
    --out <dir> --concat <concat.ms> --refant <ant>
```

## How it works

Everything below happens one field at a time: clustering, the reference
antenna and the head are redone for each field. The head is trained on
one antenna and then applied to all the others.

1. **Features.** Each visibility becomes a compressed amplitude, taken
   relative to the field's continuum level, plus the phase step to the
   next channel written as a unit phasor. That way the amplitude does not
   depend on how bright the source is, and a delay only shows up as a
   constant phase step.
2. **Encoder.** A frozen transformer turns each pixel into a latent
   vector. It was trained once as a masked autoencoder and is never
   retrained when you flag. It ships in `model/`. If you want to train
   your own, see `scripts/train_encoder.py`.
3. **Clustering.** A sample of the latent vectors is joined into a
   nearest-neighbour graph and split into clusters with Leiden.
4. **Naming.** vistok fits a clean continuum from the data itself: a
   robust straight line in log frequency, with the clean range set by the
   densest half of the residuals. Then every cluster gets a name:
   - *RFI* if its median amplitude is above the clean range.
   - *Incoherent* if its channel-to-channel phase steps do not line up.
   - *Faint* if it is incoherent and below the clean range.
   - *Zeros* and *shadowed*, which are what they sound like.
   - *RFI (graph closure)* if it looks good but most of its graph edges
     lead into RFI clusters. This repeats until nothing changes.
   - Any bad cluster dominated by one antenna also gets that antenna's
     name.
   - Everything else is *good*.
5. **Calibrator or target?** You say, with `--role`. On a target
   dominated by noise, incoherent clusters count as sky, not as bad data.
   vistok still measures the phase-step coherence and writes it to the
   report, but it does not use it to decide.
6. **Head.** vistok picks one healthy reference antenna and trains a
   small classifier on that antenna's pixels to tell good from bad. The
   labels are the cluster names. On a calibrator, pixels whose phase step
   is not coherent are also labelled bad.
7. **Masks.** The encoder and the head run over every pixel of the
   field. Any antenna and polarization pair the head marks as faulty is
   flagged in full. So is any channel that is mostly flagged within its
   SPW. One mask is written per SPW.

No labels, no hand-set amplitude thresholds and no RFI frequency lists
go in. The tunable defaults live in `FlaggerConfig` in
`src/visibility_tokenizer/contracts.py`. A few fixed constants, such as
the phase coherence floor, are in
`src/visibility_tokenizer/flagger/cluster.py`.
