# 3D deconvolution for FRAME: DeconvOptim.jl, where to run it, what to build around it

Status 2026-11-23. Sections 2–4 are the exploration: what the `new_methods` branch of
[DeconvOptim.jl](https://github.com/beniroquai/DeconvOptim.jl/tree/new_methods) can do, how fast it
is, whether to keep it in Julia or port it. Sections 5–6 say where it runs and what the button does,
and DEC-1 to DEC-3 of section 8 are built: the numpy recipe, the "Deconvolve" panel with
a preview in the OME-Zarr viewer, and a processing worker container. Since 2026-11-23 the recipe and
the worker are their own package, [uc2-deconvolution](https://github.com/openUC2/uc2-deconvolution)
(MIT), with DeconvOptim.jl's MAP, L-BFGS, ADMM and TV ported and checked against Julia; os-rpi runs
its worker beside ImSwitch. DEC-6 is built up to its test on
a real bead slide: four PSF models, a PSF distilled from a bead stack, a PSF view, and every image
ImSwitch writes now records its objective. None of it uses Julia; Julia
stays the reference the tests compare with. Laptop timings are from one Apple M1 Pro; one stack
size was also run on a Raspberry Pi. **Everything ran on synthetic stacks and the virtual
microscope; nothing on real FRAME data.**

## 1. In short

- **The package is a full deconvolution toolbox**, and the branch adds a lot: three conjugate-gradient
  MAP solvers, ADMM, Chambolle–Pock, TGV and L1 regularisers, a per-pixel noise model and padding per axis.
- **It works and it is fast enough.** A 32 × 512 × 512 stack takes 14 s with the new `map_cj_lean`
  solver (4 CPU threads); a 64 × 1024 × 1024 stack takes 3 min and 4 GB.
- **Port one solver to Python, keep Julia as the reference.** A numpy port of `map_cj_lean`
  (now the package [uc2-deconvolution](https://github.com/openUC2/uc2-deconvolution), with the PSF models)
  gives the same result (correlation 0.99–0.9995 with the Julia output) and is 1.3–2.1 times
  slower. Rust would not be faster: the time goes into FFTs, which are native code already.
- **Raspberry Pi: light version only.** Measured: 18 s for the MAP solver on 32 × 256 × 256, 3.7
  times the laptop's time, the same result. Preview on a crop and small stacks (up to about
  32 × 512 × 512) fit. Larger stacks belong on a worker: a Docker container on a laptop, GPU box or NAS.
- **Arkitekt + mikro is the second way to reach the same worker**, for labs that run an Arkitekt
  server. The worker should not depend on it.
- **The button** is built: "Deconvolve" in the OME-Zarr viewer. It reads the optics from the
  dataset and the objective, shows a before/after preview on a crop (on the Pi), then runs the whole
  stack as a job on the worker (or the Pi) and stores the result next to the original.
- **The PSF**: scalar, vectorial (Richards–Wolf) or Gaussian from the optics, or measured from a
  bead stack in the same panel, which shows the PSF and its FWHM (section 6).
- **Cheapest next wins**: flat-field correction, haze removal, full focus from a z-stack. Section 7
  lists these and the advanced ones.

## 2. What DeconvOptim.jl does

DeconvOptim.jl (F. Wechsler, R. Heintzmann, [JuliaCon Proceedings 2023](https://doi.org/10.21105/jcon.00099),
MIT licence) treats deconvolution as an optimisation problem: find the non-negative object whose
blurred version explains the data best, under a noise model and a smoothness prior.

```mermaid
flowchart LR
    M["Measured stack"] --> N["Normalise and pad<br/>border left free"]
    P["PSF<br/>model or measured"] --> O["OTF = FFT of the PSF"]
    N --> F
    O --> F
    subgraph LOOP["Solver loop"]
        F["Forward model<br/>object * PSF + background"] --> L["Loss<br/>Poisson, Gauss, Anscombe"]
        L --> U["Update step"]
        R["Regulariser<br/>Good, TV, Hessian, TGV, L1"] --> U
        C["Positivity<br/>mapping, projection or penalty"] --> U
        U --> F
    end
    U --> X["Crop and rescale"] --> D["Deconvolved stack"]
```

### Building blocks

| Block | Choices (**bold** = new on `new_methods`) |
|---|---|
| Noise model | `Poisson`, `Gauss`, `ScaledGauss`, `Anscombe`, **`WeightedGauss`** (one weight per pixel, e.g. an sCMOS noise map) |
| Regulariser | `Tikhonov` (three modes), `GR` (Good's roughness), `TV`, `TH` (total Hessian), `HS` (Hessian–Schatten), **`L1`** (sparsity), **`TGV`** (no staircasing) |
| Positivity | mappings `Non_negative` (x²), `Map_0_1`, `Piecewise_positive`, **`Pow4_positive`**, **`Abs_positive`**, **`Continuously_positive`**; **`Positivity`** penalty; exact projection in ADMM / Chambolle–Pock |
| Borders | **padding per axis**, e.g. `(0.05, 0.05, 0.25)`: the border is not constrained by the data, which removes FFT wrap-around. A wide-field stack needs it along z |
| Forward model | convolution over chosen dimensions; `invert` accepts any differentiable forward model |
| Hardware | CPU (FFTW, threads); NVIDIA GPU through CUDA.jl; the new solvers use KernelAbstractions kernels on the array's backend |
| Not included | a 3D PSF model (`generate_psf` is a 2D approximation), file I/O, tiling for stacks larger than memory, deskew, blind (PSF-estimating) deconvolution |

### Solvers

The branch (20 commits, 13 October to 17 November 2026, +4,700 lines) adds five solvers that need
no automatic differentiation.

| Solver | Call | Idea | Per iteration | Notes |
|---|---|---|---|---|
| L-BFGS | `deconvolution(...)` | automatic differentiation (Zygote) + Optim.jl | several convolutions, history arrays | most flexible: every loss, regulariser and custom forward model; most memory |
| Richardson–Lucy | `richardson_lucy_iterative` | multiplicative update | 2 convolutions | simple, slow to converge |
| **MAP-CG** | `map_cj` | object = x², conjugate gradients, analytic Newton line search | 3 convolutions | Poisson or Anscombe; Good or Hessian penalty; saddle escape for voxels stuck at zero |
| **MAP-CG lean** | `map_cj_lean` | same, one Newton step + backtracking, stencils computed on the fly | 3 convolutions, **5 arrays** | adds Gauss loss, per-pixel noise weights, a strictly positive mapping. The one ported: its Poisson, Anscombe and Gauss data terms and its Good and Hessian (Frobenius) penalties are in the recipe; the noise weights and the strictly positive mapping are not |
| **MAP-CG exact** | `map_cj_exact` | exact line search after Verveer and Jovin (MAPGR / MAPPR); closed form for Gauss + Good | 3 convolutions, 6 arrays | fewest iterations per result |
| **ADMM** | `opt=ADMM()` | splitting; every sub-step solved exactly, linear step is one division in Fourier space | about 2 convolutions + proximal steps | exact TV / TH / HS / L1, exact positivity, result depends on λ rather than on the iteration count |
| **Chambolle–Pock** | `opt=ChambollePock()` | primal–dual, no linear solve | same | everything ADMM has, plus `TGV` |

### Wide field and light sheet

The solver is the same; only the PSF changes.

| Modality | PSF | What to watch |
|---|---|---|
| Wide field | detection PSF from NA, wavelength, immersion, pixel size and z step | out-of-focus light leaves the stack: pad along z. The missing cone limits how much axial resolution comes back |
| Light sheet | detection PSF × sheet profile (thickness along z) | much better conditioned, converges in few iterations. The sheet thickens away from its waist; a single PSF ignores that |
| Oblique plane (OPM) | as light sheet, in the deskewed frame | deskew first (`OPMController` has it), or shear the PSF and deconvolve the raw stack |

## 3. What it does on a laptop

Test object: beads, filaments, a hollow shell and line pairs; simulated as a 20x / 0.75 wide-field
stack (0.12 µm pixels, 0.5 µm planes, peak 300 photons, background 5), Poisson noise.
"Correlation" is the normalised cross-correlation with the object (measured stack: 0.22).

![Object, measured stack and four deconvolutions, xy and xz](images/deconvolution_result.png)

The same numpy solver on a light-sheet stack (10x / 0.3 detection, 4 µm sheet): correlation 0.40
before, 0.97 after, 4 s.

![Light-sheet example](images/deconvolution_lightsheet.png)

### Run time and memory

Warm run, 4 threads, float32, padding 25 % along z. Iterations: Richardson–Lucy and MAP-CG 30,
ADMM 50, L-BFGS 20. Each cell: seconds · peak memory of the process.

| Stack (z × y × x) | Mvoxel | Richardson–Lucy, numpy | Richardson–Lucy, Julia ¹ | `map_lean`, numpy port | `map_cj_lean`, Julia | ADMM + TV, Julia | L-BFGS + TV, Julia |
|---|---|---|---|---|---|---|---|
| 32 × 256 × 256 | 2.1 | 1.3 s · 0.2 GB | 0.6 s | 4.9 s · 0.5 GB | 3.9 s · 1.0 GB | 3.5 s · 1.5 GB | 6.8 s · 1.6 GB |
| 32 × 512 × 512 | 8.4 | 3.2 s · 0.6 GB | 1.7 s | 23.4 s · 1.1 GB | 13.9 s · 1.3 GB | 9.2 s · 2.4 GB | 22.1 s · 3.2 GB |
| 64 × 512 × 512 | 16.8 | 6.2 s · 1.0 GB | 3.6 s | 54.9 s · 1.9 GB | 33.2 s · 1.8 GB | 21.8 s · 3.7 GB | 42.6 s · 4.9 GB |
| 32 × 1024 × 1024 | 33.6 | 17.1 s · 1.7 GB | 8.0 s | 149 s · 3.0 GB | 106 s · 3.0 GB | 91.3 s · 5.8 GB | not run |
| 64 × 1024 × 1024 | 67.1 | 42.7 s · 3.2 GB | 18.0 s | 366 s · 5.2 GB | 174 s · 4.0 GB | not run | not run |

¹ Julia's Richardson–Lucy has no padding and no background, so its grid is a third smaller. Julia
memory is the peak of one process that ran `map_cj_lean`, Richardson–Lucy, ADMM and L-BFGS in that
order, so Richardson–Lucy has no number of its own.

![Run time and memory against stack size](images/deconvolution_benchmark.png)

### Quality at equal effort (32 × 256 × 256)

| Solver | Iterations | Correlation | Time |
|---|---|---|---|
| Richardson–Lucy (numpy) | 30 / 100 / 300 | 0.54 / 0.81 / 0.94 | 1.3 s / ≈ 4 s / ≈ 13 s ² |
| `map_cj_lean` (Julia) | 30 | 0.93 | 3.9 s |
| `map_lean` (numpy port) | 30 / 100 | 0.90 / 0.97 | 4.9 s / ≈ 16 s ² |
| `map_cj_exact`, `map_cj` (Julia) | 30 | 0.95 | not timed warm |
| L-BFGS + TV, λ = 10⁻⁴ (Julia) | 20 / 60 | 0.87 / 0.98 | 6.7 s / 17 s |
| ADMM + TV (Julia) | 50 / 200 / 1000 | 0.27 / 0.34 / 0.49 | 3.5 s / ≈ 9 s / not timed |
| Chambolle–Pock + TV (Julia) | 300 | 0.28 | not timed |

² Scaled from the time for 30 iterations; the correlation was measured.

![Convergence of the two numpy solvers](images/deconvolution_convergence.png)

What the numbers say:

- **Conjugate gradients beat Richardson–Lucy by about ten times in iterations.** 30 MAP-CG
  iterations do what 300 Richardson–Lucy iterations do.
- **The numpy port matches Julia.** Its output correlates 0.990–0.9995 with Julia's `map_cj_lean`
  on all five stacks. It is 1.3–2.1 times slower and uses about the same memory. It is not optimised.
- **`map_cj_lean` needs the least memory** of the regularised solvers: about 40 % of L-BFGS and half of ADMM.
- **ADMM and Chambolle–Pock were slow on this object** (sparse, high dynamic range), with and
  without regulariser, background or padding. A smaller fixed penalty helped (ρ = 0.01: 0.46 after
  200 iterations). Their documentation reports fast convergence on its own test, so this is worth
  reporting upstream; the benchmark files reproduce it. Timings above are per iteration count, not
  per quality.
- **Regularisation weights are data dependent.** The test object wanted almost none (Good's
  roughness γ = 10⁻⁴, TV λ = 10⁻⁴). Real, dense samples will want more. The UI needs a preview.

### What Julia costs to deploy

| Step | Measured (M1 Pro) |
|---|---|
| Install and precompile the 185 dependencies | 140 s, 1.4 GB peak memory, 633 MB on disk |
| Load the package in a fresh process | 2.2 s |
| First call of a solver (compilation) on top of the warm time | about 5 s (`map_cj_lean`), 7–22 s (ADMM), 1–20 s (L-BFGS) |

So Julia wants a long-lived warm process. A fresh process per job pays the compile time each
time. GitHub issue #125 reports the same need ("a button to warm up the Julia core"), and that an
earlier Julia GUI ran on a Raspberry Pi 4B; it also gives 2–3 min on a laptop CPU and 10–20 s on an
RTX 3060 for a 128 × 512 × 512 stack with the older solver.

## 4. Julia, Python or Rust

| Option | Work | Speed | Deployment | Verdict |
|---|---|---|---|---|
| **Julia as it is**, in a container, called from Python (`juliacall`) or over HTTP | none on the algorithms | fastest on CPU; NVIDIA GPU through CUDA.jl | 0.6 GB of packages plus the runtime, compile time on first use, a warm process to keep alive | on the worker: yes, as the full-feature backend. In the ImSwitch process on the Pi: no |
| **numpy / scipy port of one solver** (`map_cj_lean` + Richardson–Lucy) | prototype exists, 200 lines | 1.3–2.1 times slower than Julia | nothing new: numpy and scipy are ImSwitch dependencies | default on Pi and worker |
| Same code on CuPy or PyTorch | swap the array module | GPU on the worker | one optional dependency on the worker | later, when a GPU worker exists |
| **Rust** | weeks: FFT, stencils, line search, Python bindings | no gain: FFT-bound, and FFTW / pocketfft are native already | one static binary; could compile to WebAssembly / WebGPU | not now. Only if the browser runner of the facility roadmap needs it |

Keep the Julia package as the reference: the port is tested against its output on the benchmark
stacks. New solvers land in Julia first and get ported only when they prove useful.

## 5. Where it should run

A Raspberry Pi 5 has four Cortex-A76 cores, up to 8 GB of RAM shared with ImSwitch and the camera
buffers, and no GPU that runs FFTs. Measured on a Raspberry Pi (2026-11-22, `benchmark.py run`,
4 threads, 32 × 256 × 256): Richardson–Lucy 5.5 s, MAP 18.2 s, with the laptop's correlations to
four digits. That is 3.7–4.3 times the laptop's time, better than the 5–10 times estimated before.
The larger rows are the laptop times scaled by 3.7 (≈) until they are run on the Pi. ImSwitch runs a
volume on the Pi up to 10 M voxels (`PI_MAX_VOXELS`), never while the microscope acquires, and
only when the run needs at most 75 % of the memory free at its start (`memory_bytes`: the stack,
its float32 copy and result, plus 40 / 75 / 125 bytes per voxel of a padded tile for
Richardson–Lucy, MAP and MAP with the Hessian penalty; measured peaks times 1.25).

| Stack | numpy port on the laptop | Raspberry Pi | Verdict for the Pi |
|---|---|---|---|
| crop 32 × 256 × 256 | 5 s · 0.5 GB | 18 s, measured | yes: this is the preview |
| 32 × 512 × 512 | 23 s · 1.1 GB | ≈ 1.5 min | yes, when no scan is running |
| 64 × 512 × 512 | 55 s · 1.9 GB | ≈ 3.5 min | no: above 10 M voxels |
| 32 × 1024 × 1024 | 2.5 min · 3.0 GB | ≈ 9 min | no |
| 64 × 1024 × 1024 | 6 min · 5.2 GB | ≈ 23 min | no |
| full sensor, 32 × 2048 × 3072 | not run; about 15 GB in one piece, about 2 GB in 512-pixel tiles | – | no; the worker, in tiles |

```mermaid
flowchart LR
    subgraph FR["FRAME, Raspberry Pi"]
        UI["OME-Zarr viewer<br/>Deconvolve panel"]
        API["ProcessingController<br/>defaults, preview, jobs"]
        LIGHT["Recipe on the Pi<br/>preview, volumes up to 10 M voxels"]
        ZARR[("OME-Zarr and OME-TIFF<br/>in the data folder")]
        UI --> API --> LIGHT
        ZARR -- "planes" --> API
        API -- "result planes, storage.py" --> ZARR
    end
    subgraph WK["Processing worker: Docker on a laptop, GPU box or NAS"]
        CORE["The same recipe file<br/>numpy, one job at a time"]
    end
    subgraph AK["Arkitekt server, optional, not built"]
        RK["rekuest<br/>action: deconvolve"]
        MK[("mikro<br/>images and provenance")]
    end
    API -- "planes over HTTP" --> CORE
    CORE -- "result planes" --> API
    API -. "assign action" .-> RK
    RK -.-> CORE
    CORE -. "image in, image out" .-> MK
```

```mermaid
flowchart TD
    Q0{"Worker registered?"} -- yes --> W["Send to the worker"]
    Q0 -- no --> Q1{"One volume above<br/>10 million voxels?"}
    Q1 -- no --> PI["Run on the Pi<br/>refused while the microscope acquires"]
    Q1 -- yes --> T["Refused: register a worker,<br/>or crop or bin the stack"]
```

- **One recipe, several runners.** This is the "one recipe, three runners" plan of
  `FRAME_FACILITY_ROADMAP.md` part B with deconvolution as its first heavy recipe: a pure function
  from a stack and typed parameters to a stack, no ImSwitch imports. In newswitch the recipe becomes
  an action and the worker a sidecar or a remote Arkitekt app (`NEWSWITCH_PLUGIN_ARCHITECTURE.md`).
- **Plain HTTP worker, and the Pi pushes.** A stand-alone FRAME plus a laptop needs no server. The
  Pi reads the planes (OME-Zarr or OME-TIFF), sends them as it reads them, and writes the result
  planes as they come back. The worker never connects to the microscope: no route back to the Pi,
  no certificates, no zarr or codecs in the container, and `storage.py` stays the only writer. The
  Pi never holds more than one plane of a worker job. (Planned first: the worker reads the chunks
  from `/data` itself; dropped for these reasons.)
- **Arkitekt as a second door.** ImSwitch already uploads images to mikro and declares actions
  (`ArkitektController`). The same worker registers a `deconvolve` action; the result is a new mikro
  image linked to the original. An earlier Arkitekt integration called a remote deconvolution after
  a snap; the call is still in `RecordingController.snapImageToPath`, commented out.
- **No Julia in it.** A Julia backend on the worker, behind the same recipe signature
  (`run(stack, spec, progress)`), stays possible for the solvers that are not ported (TGV,
  Hessian–Schatten, weighted noise). It was left out on purpose.

## 6. The button

```mermaid
sequenceDiagram
    actor U as User
    participant V as OME-Zarr viewer
    participant A as ProcessingController on the Pi
    participant W as Worker
    U->>V: open a stack, press Deconvolve
    V->>A: getProcessingDefaults
    A-->>V: parameters, optics from the dataset and the objective
    U->>V: move the dashed box, press Preview
    V->>A: previewProcessing(crop, optics, parameters)
    A-->>V: before and after, xy and xz, computed on the Pi
    U->>V: deconvolve the whole stack
    V->>A: startProcessingJob
    loop every volume, time point x channel
        A->>W: planes over HTTP
        W-->>A: result planes
    end
    A->>A: write the result next to the source, with recipe.json
    V->>A: getProcessingStatus, every second
    A-->>V: done, path of the result
    U->>V: Open result
```

| Piece | Proposal |
|---|---|
| Where | Built: "Deconvolve" in the header of the OME-Zarr viewer (`VizarrViewer`), panel `omezarr/DeconvolutionPanel.jsx`. Not in Live View: deconvolution works on stored stacks. The light-sheet app is not wired yet |
| Presets | Built: NA and immersion from the objective the dataset records (else the current objective), pixel size and z step from the dataset, emission wavelength from the channel name, modality (wide field, light sheet + sheet thickness), PSF model. All editable; the panel says where each came from |
| Parameters shown | method (Regularised MAP, L-BFGS, ADMM, Richardson–Lucy), iterations, noise model (Poisson, Anscombe, Gauss for MAP; Poisson for L-BFGS and ADMM) and penalty (Good's roughness, Hessian, total variation, as each method takes them), regularisation (one log slider; for the Gauss loss the recipe multiplies it by twice the mean signal, so one value means about the same with every noise model), background (empty: estimated; the preview shows the estimate). Padding is fixed (25 % along z), tiles default to 512 px. The Hessian penalty matches DeconvOptim.jl exactly and takes about 2.6 times as long as Good's (Julia: 1.9 times) |
| Preview | the dashed box in the middle of the view: 128, 256 or 512 px and up to 64 planes (at most 4.2 M voxels), on the Pi. Before/after toggle, xy plane and xz section at the true aspect. 5.6 s for 256 × 256 × 32 on the laptop |
| Job | one at a time, cancellable (the unfinished result is removed), refused on the Pi while the microscope acquires (`controller/busy.py`; acquisitions are refused while the Pi deconvolves); progress per volume, no current-iterate preview |
| Result | `<source>_deconvolved.ome.zarr` next to the source through `model/aufgaben/storage.py`: float32, the source's pixel size, z step and channel names, a display window from the data, and `recipe.json` inside it (recipe, version, the request, runner, time). The request is the body of `startProcessingJob`, so it reruns the job |
| API | `getProcessingDefaults`, `previewProcessing` (POST), `previewProcessingPSF` (POST), `distillProcessingPSF` (POST), `startProcessingJob` (POST), `getProcessingStatus`, `cancelProcessingJob`, `getProcessingWorker`, `setProcessingWorker` (`ProcessingController`, AGENTS.md §4.10). The panel is written for this one recipe; one built from the recipe's schema is DEC-5 |

### The PSF

| Model | What it is | When |
|---|---|---|
| Scalar | the pupil propagated plane by plane, \|ifft2(pupil · defocus)\|² | the default |
| Vectorial | Richards–Wolf for an isotropic emitter, \|I0\|² + 2\|I1\|² + \|I2\|² with the aplanatic √cos θ apodisation: the integrals [cgohlke/psf](https://github.com/cgohlke/psf) evaluates in C, here Gauss–Legendre in numpy on a radial profile per plane | high NA; at NA 0.75 it is 5 % wider than the scalar one and its Airy zeros are filled |
| Gaussian | 3D Gaussian; FWHM 0.51 λ/NA and 0.88 λ/(n − √(n² − NA²)) unless typed in | only the widths are known, e.g. from beads. No missing cone, so wide-field haze stays |
| Measured | a bead stack averaged into a PSF, resampled to the stack's voxels | the real optics: cover glass, tube lens, aberrations |

The panel shows the PSF of the chosen model (xy at focus, xz through the centre, log or linear) with
its FWHM next to the FWHM the optics lead one to expect. "Distill from this image" on a bead stack
(`distill_psf`, the approach of [PSFDistiller.jl](https://github.com/bionanoimaging/PSFDistiller.jl)
in numpy): beads are the local maxima of the smoothed maximum projection above 10 % of the
brightest; a bead is left out when another one lies within the window, it is at the edge or within
2 planes of the top or bottom, or it is brighter than 1.6 times the median (a clump). Each bead's
window loses its border median, is shifted sub-pixel onto its centroid (Fourier shift), is scaled
to the light around focus and averaged; along z the beads are aligned to whole planes only. The PSF
is saved as `<stack>_psf.ome.zarr` next to the bead stack, with the stack's voxels and objective,
and the panel offers the last one when the model is switched to Measured. On a synthetic bead stack
(49 beads, NA 0.75): FWHM 0.359 / 1.382 µm against 0.36 / 1.392 µm of the PSF that made it. A
measured PSF travels to the worker inside the job's spec, so the worker never reads files.

cgohlke/psf (BSD-3) publishes a Linux aarch64 wheel (abi3, Python ≥ 3.12, numpy ≥ 2.1), so it would
install in the Pi image; it is not used because the vectorial model above is 30 lines of numpy and
scipy. Its confocal and two-photon PSFs are what it would be worth adding for.

**The objective in every image.** `storage.py` writes the current objective (name, NA,
magnification, immersion) into every OME-TIFF (Instrument / Objective, linked from the Image by
InstrumentRef and ObjectiveSettings) and every OME-Zarr (`acquisition`: `objective_name`,
`objective_na`, `objective_magnification`, `objective_immersion`); `ObjectiveController` provides
it, and a writer can pass the objective of earlier data instead (deconvolved results and distilled
PSFs keep their source's). Immersion comes from the setup's objective `immersions` list (OME names:
Air, Water, WaterDipping, Oil, Glycerol) or is guessed from the NA. The panel reads NA and immersion
from there, which removes the NA mix-up of the first worker test (0.5 from the virtual objective for
data taken at 0.75). The DPC FPM stack and the FLIM intensity image, the last TIFFs written
around `storage.py`, now go through it. Not covered: PNG, JPG and MP4, which have no place for it.

### The processing worker

The worker lives in its own repo, [uc2-deconvolution](https://github.com/openUC2/uc2-deconvolution)
(recipe, worker and image for amd64 and arm64); `worker.py` here is the client ImSwitch uses and the
in-process server the tests run.

```bash
docker run --rm -p 8090:8090 ghcr.io/openuc2/uc2-deconvolution
```

Without Docker, on any computer with Python: `pip install
"uc2-deconvolution @ git+https://github.com/openUC2/uc2-deconvolution@v0.2.0"`, then
`uc2-deconvolution-worker --port 8090`. Then in the viewer's Deconvolve panel, Worker URL
`http://<that computer>:8090`, Save (stored in the setup as `processing.workerUrl`). The image is
365 MB: Python, numpy, scipy and the package. The protocol is in the docstring of
`uc2deconvolution/worker.py`: POST a volume, poll the job, GET the result, DELETE it. The worker
refuses (409) a job that would not fit in its free memory.

**On the Raspberry Pi** os-rpi's imswitch deployment runs the same image beside ImSwitch (feature
`processing-worker`, on by default): a sidecar container on a private network, reached at
`http://processing-worker:8090`, which ImSwitch uses without any setting
(`IMSWITCH_PROCESSING_WORKER_URL`). It computes on the same CPU as ImSwitch, so the gain is not
speed but safety: the kernel kills the worker rather than ImSwitch if memory runs out
(`oom_score_adj` 1000), ImSwitch keeps the CPU while both are busy (`cpu_shares` 256), and the
whole-stack jobs are no longer limited to 10 M voxels. A faster computer is still one Worker URL
away.

**Why HTTP and not a shared folder.** The planes cross the network once either way: through a
share the worker would read the zarr chunks itself, which needs the share, the codecs and path
mapping on the worker, and a second writer into the Pi's data folder. Sending raw C-order bytes
costs no encoding (numpy `tobytes` and `readinto`); a 64 × 1024 × 1024 uint16 stack is 128 MB,
about a second on Gigabit Ethernet against minutes of deconvolution.

Tried on the laptop (2026-11-22): the worker in Docker Desktop (a Linux VM with 4 CPUs and 8 GB),
ImSwitch on the virtual microscope, the job started from the Deconvolve panel. A 64 × 1024 × 1024
uint16 stack, MAP with 30 iterations, 2 × 2 tiles of 512 px: 638 s from start to the written
result, 3.6 GB peak in the worker. ImSwitch used 0.57 of a CPU core during the job and 0.58
before it (the virtual camera's live stream), so reading the planes and writing the result do not
show. The first attempt without tiles needed about 6 GB, swapped in the 8 GB VM and took 218 s
per iteration instead of 12 s; hence the 512 px default. Cancel takes effect at the end of the
current iteration.

The optics matter more than the runner. The panel took NA 0.5 from the virtual objective while the
stack was simulated at NA 0.75: correlation with the object 0.21 → 0.54. With NA 0.75 the same
crop reaches 0.76. ImSwitch's writers do not store the objective NA with a dataset yet, so the
default comes from the objective in use now; the panel says so.

### DeepBlur: blind deconvolution without optics

Method **DeepBlur** in the panel (`parameters.method = "deepblur"`, `uc2deconvolution.deepblur`) is
the pipeline of Nguyen, Sarron, Escande, Cantaloube, Mangeat and Weiss, *Blind spatially varying
PSF estimation for fluorescence microscopy* (arXiv:2611.34607, Toulouse), as their napari plugin
[deepblur-napari](https://github.com/pierre-weiss/deepblur-napari) (BSD-3) runs it:

1. A network (`z3_z36`, 98 M parameters) estimates a 71 × 71 px PSF from each 320 × 320 px tile
   of a plane (stride 128), from the image alone. It was trained on simulated optical PSFs with
   Zernike aberrations Z3 to Z36 and Poisson–Gauss noise.
2. A second network estimates the noise (Gaussian σ and Poisson gain).
3. RAM, the "reconstruct anything model" of deepinv fine-tuned by the authors, deconvolves the
   plane with that blur and noise: either one PSF for the plane (the medoid of the tiles', the
   default, robust when tiles hold only background) or one per tile blended between tiles
   (product convolution, the paper's space-varying model).

It needs no NA, pixel size or measured PSF, which is the point: the optics fields are ignored.
Limits: 2D lateral blur only (a stack is processed plane by plane, nothing moves light between
planes), fluorescence only, and the training covered sampling between Nyquist and 2× oversampling:
NA × pixel / λ (the pupil radius in cycles per pixel; the MTF ends at twice that) from 0.125 to
0.25, a pixel of λ/(8 NA) to λ/(4 NA) in the sample. The FRAME's 20x/0.75 with 0.12 µm pixels is
0.17 at 520 nm; a 40x/0.65 on the same camera is 0.075 and should be binned 2× first. The panel
warns outside that range.

"Fluorescence only" means bright objects on a dark background. On the dark-on-bright demo image
of the authors' examples the estimated PSF came out far too narrow (peak 0.019 against the true
0.007, correlation 0.70 with the true PSF) and the deconvolved image was no closer to the ground
truth than the blurred one; the same image inverted gave the PSF almost right (correlation 0.92).
Brightfield, phase and holography images are therefore not for DeepBlur. Keep **Blur: constant**
unless the blur visibly changes across the field: on a uniformly blurred test plane the per-tile
PSFs only added noise (correlation with the truth 0.54 → 0.62 tiled, more with constant).

Cost on the laptop's CPU (M1 Pro, 2026-12-07): PyTorch and the three networks take 1.3 GB; the
PSF network needs 5 s for the 16 tiles of a 640 px plane; RAM 24 s and 1 GB for a 512 px block. RAM
runs on blocks of 512 px with 64 px of context, so the peak stays about 3.5 GB plus the stack
whatever the plane size, and a 2048 × 2048 plane takes about 10 minutes (measured with the
laptop's memory under pressure). deepinv's `Blur` defaults to direct convolution; with the 71 px
PSF that took 29 s for a 128 px block and over 5 GB for a 512 px plane, hence `use_fft=True` (the
plugin uses the default). On an NVIDIA GPU the paper reports 8 ms per tile
for the PSF network.

It needs PyTorch, which the Pi image does not have and should not get (1 GB more, 560 MB of
weights, minutes per plane on the Pi's CPU). It runs on a worker:

```bash
pip install "uc2-deconvolution[deepblur] @ git+https://github.com/openUC2/uc2-deconvolution@v0.2.0"
uc2-deconvolution-worker --port 8090
```

or the image built with `--build-arg EXTRAS=deepblur`. The worker lists the recipe `deepblur` in
`GET /` when PyTorch is there; a GPU is used when CUDA is. The first run downloads the weights from
the authors' server (`DEEPBLUR_WEIGHTS_URL`, default `https://mambo-utoulouse.fr/weights`) into
torch's cache and refuses files whose sha256 differs from the one pinned in `deepblur.py`.
Results go to `<source>_deepblur.ome.zarr`, with recipe `deepblur` in `recipe.json`. Their
web demo (deepblur.mambo-utoulouse.fr) is a Gradio app on their server, not code that runs in the
browser, so there is nothing to embed in the viewer.

## 7. Beyond deconvolution

What commercial systems offer (names as marketed) and the open route with UC2 hardware.

| Users get elsewhere | Sold as | Open route | Effort | Runs on |
|---|---|---|---|---|
| Flat-field / shading correction | every vendor | calibration flat field (board row QCAL-flatfield) or a BaSiC-type estimate from the scan | low | Pi |
| Haze removal for wide field | Leica THUNDER (Computational Clearing), Keyence Haze Reduction | subtract a background estimated at a feature scale; live and 2D. The rigorous version is 3D deconvolution | low | Pi, live |
| Full focus / extended depth of field | Keyence Full Focus, Nikon EDF, Zeiss | sharpest plane per pixel from a z-stack (`focus_value` exists) | low | Pi, while the stack is taken |
| 3D deconvolution | Zeiss ZEN, Nikon NIS-Elements, Evident TruSight, Andor ClearView-GPU, Huygens, Microvolution | this document | medium | worker; preview on the Pi |
| Measured PSF | Huygens PSF Distiller | average bead images from a bead slide (QCAL-psf) | medium | worker |
| Resolution and quality number | few | image decorrelation or FRC: a stop criterion for the iterations and a QC value per run | low | Pi or worker |
| Denoising | Nikon Denoise.ai, camera-side filters | Noise2Void / CARE models exported to ONNX; non-local means as the classical fallback | medium | worker or browser |
| AI deblurring and restoration | Nikon Clarify.ai and Enhance.ai, Zeiss, Leica Aivia, Evident TruAI | CARE with training pairs the FRAME can record itself (short and long exposure, 4x and 20x of the same field) | advanced | worker with GPU |
| Optical sectioning by structured light | Zeiss Apotome, Keyence Sectioning | DMD / SLM patterns with three-phase or HiLo reconstruction (`SLMController`, PR #179) | medium | Pi or worker |
| Fluctuation super-resolution | Andor SRRF-Stream+ | eSRRF or MSSR on a fast series (NanoPyx is Python) | medium | worker |
| Pixel reassignment, joint deconvolution | Zeiss Airyscan Joint Deconvolution | image-scanning microscopy with the galvo and a camera, multi-view deconvolution | advanced | worker |
| Light sheet: deskew, deconvolve, fuse | Zeiss Lattice Lightsheet 7, Leica | deskew (`OPMController`), deconvolve with the sheet PSF, fuse with multiview-stitcher | medium | worker |
| Label-free contrast | specialised vendors | DPC is in ImSwitch; Fourier ptychography with the LED matrix resolves beyond the objective NA and is the UC2-specific one | advanced | worker |
| Processing during acquisition | Zeiss Direct Processing | an Aufgaben step hands each finished stack to the runner | medium | worker |

Existing open implementations to compare against or reuse instead of writing: scikit-image
`richardson_lucy` (already installed), RedLionfish (Richardson–Lucy on OpenCL, block-wise),
pycudadecon (CUDA, with deskew), `psfmodels` (Gibson–Lanni and vectorial PSFs), PointSpreadFunctions.jl.

## 8. Work packages

Not on the roadmap board yet. Sizes: S up to 2 days, M up to 2 weeks.

| ID | What | Done when | Size · status |
|---|---|---|---|
| DEC-0 | Run uc2-deconvolution's `benchmark/benchmark.py` on a Pi 5, and on one real FRAME stack with beads | the estimate column of section 5 is replaced by numbers | S · **partly**: 32 × 256 × 256 on a Pi; the larger sizes and a bead stack are open |
| DEC-1 | Recipe: move the numpy solvers into a module without ImSwitch imports, PSF from optics metadata, test against stored Julia outputs | `deconvolve(stack, optics, parameters)` passes the comparison test | S · **done**: the recipe of uc2-deconvolution, its `tests/test_recipe.py` (0.995 / 0.996 with Julia's projections; L-BFGS, ADMM, TV 1.000), tiles |
| DEC-2 | Preview endpoint on the Pi and the crop + before/after view | a user finds the regularisation weight on a crop without leaving the viewer | M · **done**: `previewProcessing`, Deconvolve panel; laptop and virtual microscope only |
| DEC-3 | Worker container: recipe core, job API; the Pi sends the planes and writes the result; optional Julia backend with a warm process | a 64 × 1024 × 1024 stack is deconvolved from the UI with the Pi idle | M · **done** without the Julia backend: uc2-deconvolution's worker and image, `startProcessingJob`; tried with Docker on the laptop; os-rpi feature `processing-worker` runs it beside ImSwitch |
| DEC-4 | Arkitekt app around the worker: `deconvolve` action on mikro images | the action shows in the Arkitekt UI and returns a linked image | S |
| DEC-5 | Process panel built from the recipe schema; job list; `recipe.json` | a second recipe (flat field) appears without UI work | M |
| DEC-6 | PSF: theoretical per objective and channel; measured from beads | deconvolution with the measured PSF beats the theoretical one on a bead slide | M · **built, test open**: scalar, vectorial, Gaussian and measured models, `distillProcessingPSF`, PSF view, the objective in every image, the "Bead PSF stack" macro template that takes the bead stack (the panel suggests its step and range); synthetic beads only |
| DEC-7 | Light sheet: sheet thickness in the PSF, deskew for OPM stacks | the virtual light-sheet volume deconvolves end to end | M |
| DEC-8 | GPU on the worker (CuPy / PyTorch backend, or CUDA.jl) | the full-sensor stack runs in minutes | S |

Order: DEC-0 → DEC-1 → DEC-2 → DEC-3 → DEC-5 → DEC-6, then DEC-4, DEC-7, DEC-8 as needed.

## 9. Risks and open points

- **The PSF decides the result.** FRAME's tube lens is unknown in detail, objectives corrected for
  0.17 mm cover glass are used through 1 mm plastic, and the field is not fully lit in the corners.
  A theoretical PSF will be optimistic; a measured one (DEC-6, built) is the fix, still to be shown
  on a real bead slide. The distilled PSF is only as wide as its window: light further out is
  treated as background.
- **Wide-field stacks have a missing cone.** Deconvolution removes haze and sharpens laterally; it
  does not turn a wide-field stack into a confocal one. Say so in the UI.
- **Quantitative use.** A regularised result is not linear in the object. Keep the raw data, store
  the parameters, and label deconvolved images as such.
- **Memory on the worker.** A full-sensor stack does not fit a laptop in one piece. The recipe tiles
  planes wider than 512 px, with an overlap from the PSF's reach over the stack depth; the tiled
  result correlates 0.995 with the whole-plane one. A tile still holds every plane, so a very deep
  stack needs a smaller tile or a GPU.
- **Pi numbers**: one size measured, the rest scaled from it (DEC-0).
- **Untested** on hardware, on real FRAME data, on float64 or int64 stacks, and with a worker
  on another computer: the worker ran in Docker on the same laptop as ImSwitch.
- **ADMM convergence** on sparse objects: ported faithfully (matches DeconvOptim.jl, correlation
  1.000) and offered, but it reaches only 0.37 / 0.45 / 0.50 after 50 / 100 / 200 iterations at the
  best rho (1e-3), against 0.98 for L-BFGS + TV after 60; one rho serves every split. Worth
  reporting upstream. Chambolle–Pock is not ported.

## 10. How the numbers were made

| File | Purpose |
|---|---|
| `src/uc2deconvolution/recipe.py` in [uc2-deconvolution](https://github.com/openUC2/uc2-deconvolution) | the recipe: PSF models, Richardson–Lucy, the ports of `map_cj_lean`, L-BFGS, ADMM and TV, tiles, the synthetic test object (until 2026-11-23 `imswitch/imcontrol/model/aufgaben/deconvolution.py`) |
| `tests/test_recipe.py` there | the comparison with DeconvOptim.jl (stored projections in `deconvolution_julia_reference.npz`), tiles, PSF, refusals |
| `benchmark/benchmark.py` there | test stacks (`data`), numpy timings (`run`), table (`table`), figures (`figures`). On a Pi: install the package, then `data` and `run` per size; `run` reports peak memory on Linux too |
| `benchmark/benchmark.jl` there | DeconvOptim.jl on the same stacks; every solver twice (first call, warm) |

Machine: Apple M1 Pro, 16 GB, macOS; Julia 1.13.3; DeconvOptim.jl `new_methods` at `c72a2c8`;
numpy 2.1, scipy 1.16; 4 threads for FFTs and Julia.
