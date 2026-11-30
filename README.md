# FOGGIE Background Structures

Testing alternativebgas-density initial conditions for idealized galaxy simulations.
Focus on created three-dimensional density grid which can be read in by ENZO (a personal edit)
The scripts currently target halo `005036` at output `RD0042`. 
Inital conditions currently only in density. 


## Current workflows

### Radial profile and FFT-based density field

1. `gas_halo6_profile.py` builds a smooth radial gas-density profile for a
   model halo. It uses an NFW mass profile and an entropy-based pressure model,
   integrating inward from the virial radius and extending the profile outward.
   It writes `gas_halo6_profile.csv`.
2. `rework_FFT.py` reads that profile and samples density from the selected
   FOGGIE output on a uniform grid. It normalizes the sampled density by the
   smooth radial profile, calculates a 3D power spectrum, and averages the
   spectrum by spatial scale.
3. The measured spectrum is used to make a perturbed 3D density grid. The
   script writes `density_TYPE_ICs_grid.h5` and a density-slice image.

### Angular density reconstruction

`angular_profile.py` extracts gas density in a box around the selected FOGGIE
halo, bins the data by radius and angle, and smooths and interpolates those
bins onto a Cartesian grid. It writes `density_angular_grid.h5`, along with
images of the source slice and reconstructed density slice.

These are separate approaches for constructing a 3D density field: the FFT
workflow adds fluctuations based on the measured power spectrum, while the
angular workflow reconstructs the spatial variation from angular bins.

## Running

Run commands from the repository directory in an environment configured for
the FOGGIE data and helper libraries:

```bash
python gas_halo6_profile.py
python rework_FFT.py
python angular_profile.py
```

Run the first two commands in order because `rework_FFT.py` reads the CSV
created by `gas_halo6_profile.py`. The angular reconstruction is independent
of that CSV. The halo and output identifiers are currently set inside the
scripts rather than passed as command-line options.

The FOGGIE workflows rely on `yt`, `my_cgm_helpers`, and `ndustria`, as well
as scientific Python packages including NumPy, SciPy, h5py, and Matplotlib.
FOGGIE simulation data and the `my_cgm_helpers` configuration are external to
this repository.

## Files and generated data

- `rework_FFT.py` — FFT-based density-fluctuation workflow.
- `angular_profile.py` — angular binning and 3D density reconstruction.
- `gas_halo6_profile.py` — analytic radial-profile generator.
- `archive/` — earlier versions of scripts and related figures, retained for
  reference.