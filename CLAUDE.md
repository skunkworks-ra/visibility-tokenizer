# visibility-tokenizer, working rules

## The goal

Find the RFI in a calibration observation using clustering, at the data's
native resolution. No blocking, no averaging, no thresholds.

The clustering sorts pixels by kind. Two narrowband transmitters at
different frequencies are the same kind of thing and belong in the same
bin. That is correct, not a failure. What must not happen is a bin that
holds interference and good data together, because that is the bin you
cannot discard without paying for it.

Flagging is then discarding the bins that are interference, written into
the FLAG column.

Then bandpass, gain, and applycal, and look at the corrected spectrum.

## How it is judged

Two numbers, both reported every time, neither assumed.

How much good data was discarded. This is a straight count of the flag
fraction. No truth set is needed to know how many pixels were thrown away.

How much RFI was left behind. This is the corrected spectrum. Interference
that survived the mask is still sitting in the calibrated data as a spike.
A flat corrected spectrum is the pass condition. A spike means it failed,
and that gets said plainly rather than described as partial progress.

There is no injection of fake signals into the data, and no scoring
against a labelled truth set. The measurement is the calibrated data.

## Generalize

The same procedure has to work on data it was not fit on. The work so far
is L-band. A method that only works on the measurement set it was tuned on
has not solved anything.

## No ad hoc scripts

Every script that produces a number or a figure lives in `scripts/` and is
committed before its output is quoted or shown. No heredocs into
`python -`, no one-off analysis in a shell, no quick check that then gets
cited. If a result is worth mentioning, the code that produced it is worth
committing.

Every figure in `figures/` must name its generating script. Every script
must be runnable from a committed entry point with its inputs stated at
the top.

## Comparisons must be real

Claims that this beats or misses what conventional flagging does need an
actual run, not an assertion.

tfcrop is the meaningful comparison. Run it and put its flag fraction and
its corrected spectrum next to ours, on the same field, from the same
starting point.

rflag on bandpass calibrated data is largely moot, since it is looking for
outliers in data whose structure has already been divided out. If it is
quoted, it gets run.

The FLAG column in the measurement set is not truth. It is a previous
flagger's output. Scoring against it measures agreement with that flagger.

Never write flags to a science measurement set to run a comparison. Split
the field to a scratch copy, or use `action='calculate'`.

## What does not get committed

Measurement sets, and the intermediates regenerable from them: `*.npz`,
`*.pt`, CASA logs, and everything under `out/`. All of that is in
`.gitignore`.

Everything else goes in: scripts, figures, parameter files.

## Evidence

Numbers get quoted only if measured in this repo, with the script named.
Not measured is an acceptable answer, and a better one than an estimate.

Read the code before making a claim about what it does. Do not build on
what a status file says without checking it against the source. That
mistake has already cost this repo two days of work built on a pipeline
that was not the one being developed.

`STATUS.md` is the running record. It gets corrected when something in it
turns out to be wrong.
