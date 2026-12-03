# MomentRaster

MomentRaster is a local workbench for magnetic particle imaging of an inert tagged sheet. The instrument's moving field-free point causes a localized magnetic response. The workbench takes native coil voltages and their independent two-axis Hall position recordings, then reconstructs which surveyed regions contain the observed materials. The supplied teaching acquisitions, including blank and material reference recordings, are program-generated.

## Start locally

Run `./start.sh` and open [MomentRaster](http://127.0.0.1:20665/). The Compose service binds to loopback. Its named volume `momentraster-265_originals` keeps both originals and saved findings across container replacement. Use `./start.sh stop` to stop it. Set `MOMENTRASTER_HOST_PORT` for a second local port.

When fitting in the frozen Python 3.11 environment, place the matching Linux x86-64 wheels from the separate runtime archive in `.wheelhouse/`.

```sh
docker build --network none -t momentraster:265 .
docker compose up --no-build --pull never --wait
```

The pinned Docker base is in `Dockerfile`. A formal Python 3.11 environment can run a local measurement check with `python3 scripts/offline_env.py /path/to/local-check.py` using only those wheels.

## Normal measurement

Open the tagged sheet, or choose **Acquisitions** and import an exact native induction ZIP. Use **Run measurement** after setting an actual drive frequency, sweep, survey row, coil, or material when the operation calls for it.

| Command | Physical output |
| --- | --- |
| **Native induction** | Signed raw ADC raster, original coil samples and physical time, saturation and separate user capture support. |
| **Field-free track** | Physical x/y from the separate Hall clock, usable receiver brackets and actually held trajectory residuals. |
| **Coil harmonics** | Complex measured harmonics, signed phase corrected for independently declared receiver delay, and held raw waveform error. |
| **Blank subtraction** | Independent empty fixture feedthrough at the same physical drive. The workbench compares untouched blank periods and calibrated receiver noise. |
| **Material calibration** | Separate physically weighed standards fit the material response width, relaxation and gain. Real held directions are used to qualify the result. |
| **Direct moment image** | Maps native induction divided by signed measured local x velocity and coil response to physical millimetres. Low-speed samples stay withheld. |
| **Relaxation recovery** | Applies bounded causal recovery using the independent material standard and supported harmonics, then maps the restored induction to the measured plane. |
| **Quantitative mass** | Two-material nonnegative spatial inversion using actual native time responses and untouched receiver sweeps. Physical area and section settings measure the same image. |
| **Frequency separation** | Reconstructs a common material image using actual training frequencies, then forecasts the genuine held 6750 Hz specimen sweep in the teaching file. |
| **Independent return** | Compare the tagged sheet to **Second visit · separately measured tagged sheet** or to the moved-material drawer. Both visits refit their own measured geometry and standards. The other visit's unused raw pickup waveforms and the common spatially resolved image inform the result. |

Supporting checks examine true coil overlap, native clock and alias support, the independent camera survey, local point-spread response, local coefficient uncertainty, measured receiver stopband information, material-standard transfer and diagnostic specimen translation. The main report and numerical image carry the actual independent witness fields and conditions.

Select **Save result**, name it, then open it in **Saved findings**. **Recalculate** runs the exact recipe from retained original bytes. Evidence ZIPs preserve those originals and the numerical measurement. Mapped results include the physical annotated PNG, coordinate CSV, exact value and support arrays and coordinate axes. The saved library can verify an evidence ZIP and independently reproduce its result.

## Native format

Use ZIP format `momentraster-induction/1` with `induction.json` and each declared C-order `original/*.npy` member. The manifest records the independent identities, provenance and SHA-256 of the original files. Teaching acquisitions show the exact required structure.

- Receiver data use actual frequency × sweep × surveyed row × sample-in-period × simultaneous coil. Samples are native signed int16 ADC words, with original binary support and separate strictly ordered time. Each calibrated coil carries an independently characterized gain, delay, noise, location and effective radial sensitivity.
- Hall probe records use the same frequency, sweep and survey row identities and their own sample count and independent original clock. Two simultaneous physical probe readings convert to the x/y field with measured cross coupling and a surveyed gradient. Field-free motion uses the measured path and withheld probe observations.
- Blank ADC repetitions have their own actual times and original mask per coil. Weighed material reference scans likewise have separate repeats and native clocks, with independent training and held directions. Optional camera survey originals retain individual uint16 pixels, support, independent clocks, physical marks and calibration.
- Native archives can be up to 34 MiB before decompression and 115 MiB expanded, with up to 9 measured frequencies, 6 sweeps, 106 rows and 4,000 samples per period. Most inversions cap the combination of material and image cells at 900 and the actual waveform design at 39 million entries.

The physical model covers planar, periodic, quasistatic inert references and causal single-pole magnetic relaxation around a calibrated field. The image is conditional on actual travel, measured receiver support, qualified material references and frequency range. The example material labels describe hypothetical teaching targets. [Gleich and Weizenecker's nonlinear magnetic particle imaging](https://doi.org/10.1038/nature03808), [Goodwill and Conolly's X-space formulation](https://pubmed.ncbi.nlm.nih.gov/20529726/), [multidimensional X-space imaging](https://pmc.ncbi.nlm.nih.gov/articles/PMC3990467/).
