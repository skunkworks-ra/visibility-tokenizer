# visibility-tokenizer

`vistok` flags RFI in radio interferometric visibilities by clustering,
at the data's native resolution. No blocking, no averaging, no hand-set
amplitude threshold.

## Install

Environments are managed with [pixi](https://pixi.sh); `pixi.lock` is
committed.

| Environment | Adds | Used for |
|:--|:--|:--|
| `dev` | pytest, GPU torch | tests, plots |
| `ms` | casatools, casatasks | reading and writing a Measurement Set |
| `flag` | `ms` + GPU | `vistok flag` |
| `bench` | `flag` + AOFlagger | `benchmark`, `rescue-image`, `target-image` |

```bash
pixi run -e dev test
pixi run -e bench vistok --help
```

## Procedure

1. Copy your MS to a scratch directory. Every command that writes to an
   MS needs `--allow-prefix <scratch_dir>` and refuses any MS outside it.
   There is no default.
2. Compute masks without touching FLAG. `--action` defaults to `apply`,
   so always pass it:

   ```bash
   pixi run -e flag vistok flag <scratch.ms> --model model --out <run_dir> \
       --field <field_id> --action calculate --allow-prefix <scratch_dir>
   ```

3. Look at the result: `<run_dir>/report.json` (flag accounting per
   field), the `plots/` directory (one baseline's waterfall, raw and after
   vistok; with several fields, one `plots/` per field), and the clusters:

   ```bash
   pixi run -e dev python scripts/cluster_plot.py <run_dir>
   ```

   This needs `<run_dir>/_work/`, so do not pass `--clean-work`.
4. Write the masks to FLAG by rerunning step 2 with `--action apply`. A
   `.flagversions` backup is made first. The masks are added to the flags
   already in the MS; `--clear-first` replaces them instead.
5. Calibrate (bandpass, gain, applycal) and look at the corrected
   spectrum. Flat is a pass. A spike is RFI the mask left behind.
6. Compare against conventional flagging on the same data. Each command
   needs `--out`; `vistok <command> --help` lists the rest.

   | Command | What it does |
   |:--|:--|
   | `vistok benchmark <cal.ms> --model model --out <dir> --allow-prefix <scratch_dir>` | flags a calibrator with tfcrop, rflag, AOFlagger and vistok (and none), calibrates each, compares the corrected spectra |
   | `vistok rescue-image <cal.ms> --model model --out <dir> --allow-prefix <scratch_dir>` | images four sets: vistok, the comparator (rflag by default), the data both keep, and the data only vistok keeps |
   | `vistok target-image --flux-cal <ms> <run> --phase-cal <ms> <run> --target <ms> <run> --out <dir> --concat <scratch.ms> --refant <ant> --allow-prefix <scratch_dir>` | calibrates a target from its calibrators after tfcrop + rflag and after vistok, and images it |

   `target-image` takes one single-field MS per role, each with its
   finished `vistok flag` run directory, so run step 2 on all three first.

`examples/flag_ms.sh` wraps step 2 for one or more fields. It sets
`--allow-prefix` to the MS's own directory.

## Method

For each field:

1. **Features.** Each visibility sample becomes a compressed amplitude,
   relative to the field's continuum level, and the phase step to the
   next channel as a unit phasor. The amplitude does not depend on the
   source's flux scale, and a delay shows up only as a constant phase
   step.
2. **Encoder.** A frozen transformer, trained once as a masked
   autoencoder, turns each pixel into a latent vector. It is never
   retrained. It ships in `model/`.
3. **Clustering.** A sample of pixel latents is joined into a
   nearest-neighbour graph and split into clusters with Leiden.
4. **Naming.** A clean continuum is fit from the data: a robust straight
   line in log frequency, with a clean range set by the densest half of
   the residuals. Each cluster is then named:
   - *RFI*: its median amplitude sits above the clean range.
   - *Incoherent*: its channel-to-channel phase steps do not line up.
   - *Faint*: incoherent and below the clean range.
   - *Zeros* and *shadowed*.
   - *RFI (graph closure)*: a good cluster whose graph edges mostly lead
     into RFI clusters, repeated until nothing changes.
   - Any bad cluster dominated by one antenna also gets that antenna's
     name.
   - Everything else is *good*.
5. **Calibrator or target.** Phase-step coherence of the good and
   incoherent clusters decides it. On a noise-dominated target,
   incoherent clusters count as sky, not as bad data.
6. **Head.** One healthy reference antenna is picked. A small classifier
   learns good against bad from that antenna's pixels. The labels are the
   cluster names; on a calibrator, pixels whose phase step is not coherent
   are also labelled bad.
7. **Masks.** Encoder and head run over every pixel of the field.
   Antenna and polarization pairs the head marks as faulty are flagged in
   full. A channel that is mostly flagged within an SPW is flagged in
   full. One mask is written per SPW.

No labels, hand-set amplitude thresholds or RFI frequency lists go in.
The tunable defaults are in `FlaggerConfig` in
`src/visibility_tokenizer/contracts.py`; a few fixed constants (for
example the phase coherence floor) are in
`src/visibility_tokenizer/flagger/cluster.py`.
