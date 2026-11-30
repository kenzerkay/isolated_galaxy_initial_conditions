import yt
import numpy as np
import h5py

import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.ndimage import gaussian_filter

from ndustria import Pipeline
import my_cgm_helpers as mcgm

pipe = Pipeline(name="radial_profiles", parallel=True)
RERUN = False
NUM_BINS = 200

def density_cutoff(r_kpc):
    """
    Radial density cutoff in g/cm**3.
    Tune these numbers for your halo.
    """
    r0 = 50.0  # kpc
    rho0 = 1e-25
    alpha = -4
    return rho0 * (r_kpc / r0)**alpha

@pipe.AddFunction(rerun = RERUN)
def extract_sim_data(halo_n, z_dir, weight_field=None):

    # Load in data 
    ds = mcgm.load_foggie_data(halo_n, z_dir)
    center = mcgm.get_center(halo_n, z_dir)
    sphere = ds.sphere(center=center, radius=(500, 'kpc'))
    
    # Radius and density data for the profile plot.
    radius_dat = sphere['index','radius'].in_units('kpc').v
    density_dat = sphere['gas','density'].in_units('g/cm**3').v
    # pressure_dat = sphere['gas','pressure'].in_units('g/cm/s**2').v

    # Evautate density cutoff for every cell 
    rho_cutoff = density_cutoff(radius_dat)
    keep = density_dat < rho_cutoff

    # Define which data points to keep (below the cutoff) and which to cut (above the cutoff).
    # This is so we can keep out large satellite galaxies and focus on the diffuse CGM (our galaxies will be isolated).
    radius_data = radius_dat[keep]
    density_data = density_dat[keep]

    cut_radius_data = radius_dat[~keep]
    cut_data = density_dat[~keep]

    # Decide if we want to weight the histogram by a field (e.g. mass) or not (i.e. all cells count equally).
    if weight_field is None:
        weight_data = np.ones_like(radius_data)
    else:
        weight_data = sphere[weight_field][keep]
        
    return {'Radius': radius_data, 
            'Density': density_data, 
            'Cut_Radius': cut_radius_data, 
            'Cut_Density': cut_data,
            'Weight': weight_data}

@pipe.AddFunction(rerun = RERUN)
def calculate_profiles(dic):
    """Calculate median and mean density profiles from the histogram data.

    Parameters:
        dic (dict): Dictionary containing the extracted simulation data.
        redshift (str): Redshift identifier for labeling.
        halo_n (str): Halo identifier for labeling.
    Returns:
        dict: A dictionary containing the median profile, mean profile, and radius bin centers.
    """

    # Define radius bins for the profile plot.
    radius_bins = np.linspace(0.0, 500.0, 300)

    # Bin the radius data and calculate the log10 of the density data for the histogram.
    bin_indices = np.digitize(dic['Radius'], radius_bins)
    density_data = np.log10(dic['Density'])

    # Calculate the median and mean density profiles for each radius bin.
    median_density = np.full(len(radius_bins) - 1, np.nan, dtype=float)
    mean_density = np.full(len(radius_bins) - 1, np.nan, dtype=float)

    for i in range(1, len(radius_bins)):
        mask = (bin_indices == i)
        if not np.any(mask):
            continue
        values = 10.0 ** density_data[mask]
        mean_density[i-1] = np.mean(values)
        median_density[i-1] = np.median(values)

    radius_bin_centers = 0.5*np.diff(radius_bins)+radius_bins[1:]

    return dic | {"Radius_bins": radius_bins, 
                  "bin_indices": bin_indices, 
                  "median_density": median_density, 
                  "mean_density": mean_density, 
                  "radius_bin_centers": radius_bin_centers}

@pipe.AddFunction(rerun = RERUN)
def pull_data(halo_n, z_dir, dictionary, fields, gridsize=(10, 10, 10), left_edge_kpc=(10, 10, 10), right_edge_kpc=(20, 20, 20)):

    # Load dataset and get center and virial quantities
    ds = mcgm.load_foggie_data(halo_n, z_dir)
    center = mcgm.get_center(halo_n, z_dir)

    # Create uniform 3D grid
    left_edge = center + yt.YTArray(left_edge_kpc, "kpc")
    right_edge = center + yt.YTArray(right_edge_kpc, "kpc")

    # Cache the physical box size before handing the edges to yt.
    box_size = (right_edge - left_edge).to("kpc")

    # yt may normalize or mutate the edge arrays internally, so pass copies in.
    grid = ds.arbitrary_grid(left_edge.copy(), right_edge.copy(), dims=gridsize)

    # Save the grid as a dataset and generate a projection plot for visualization
    save_grid = grid.save_as_dataset(fields = [("gas", field) for field in fields], filename=f'grid_halo_{halo_n}.h5')
    ds_grid = yt.load(save_grid)
    p = yt.ProjectionPlot(ds_grid, 'y', fields=("gas", "density"))
    p.save(f'projection_plot_grid_{halo_n}.png')

    # Create distance grid - distance from center for each cell
    x = np.linspace(left_edge[0].value, right_edge[0].value, gridsize[0])
    y = np.linspace(left_edge[1].value, right_edge[1].value, gridsize[1])
    z = np.linspace(left_edge[2].value, right_edge[2].value, gridsize[2])
    xx, yy, zz = np.meshgrid(x, y, z, indexing='ij')
    distance_grid = np.sqrt((xx - center[0].value)**2 + (yy - center[1].value)**2 + (zz - center[2].value)**2) *ds.units.kpc

    return dictionary | {
            "grid": {field: grid["gas", field] for field in fields},
            "box_size": {"bx": box_size[0], "by": box_size[1], "bz": box_size[2]},
            "distance_grid": distance_grid.to('kpc'), 
            "cell_depth":{"dx": box_size[0] / gridsize[0], "dy": box_size[1] / gridsize[1], "dz": box_size[2] / gridsize[2]}
            }

@pipe.AddFunction(rerun = RERUN)
def normalize_fields(dictionary):

    # Interpolate the median density profile to the radius values in our data.
    density_values = dictionary['grid']['density'].to_value()
    density_interpolated = np.interp(dictionary['distance_grid'].flatten().to_value(), dictionary['radius_bin_centers'], dictionary['median_density'])
    normalized_density = density_values.flatten() / density_interpolated

    # Normalize the density by the mean density in the CGM to get dimensionless fluctuations.
    mean_density = np.mean(normalized_density)
    normalized_density = (normalized_density - mean_density) / mean_density
    dictionary['grid']['density_normalized'] = normalized_density.reshape(dictionary['grid']['density'].shape)
    print("Data normalization complete.", flush=True)

    return dictionary 

@pipe.AddFunction(rerun = RERUN)
def compute_power_spectrum(dic):

    # Perform 3D Fourier transform (convert to plain numpy array first)
    dic['fft_mag'] = {}

    # Compute the FFT of the normalized density field and calculate the power spectrum
    fft_source = dic["grid"].get("density_normalized", dic["grid"]["density"].to_value())
    fft = np.fft.rfftn(fft_source)
    power = (np.abs(fft)**2).astype(float)
    norm = float(np.prod(fft_source.shape))
    dic['fft_mag']['density'] = power / norm

    # To convert to physical units, divide by box size
    # frequencies in cycles per kpc (units: 1/kpc)
    fx = np.fft.fftfreq(fft_source.shape[0], d=dic["box_size"]["bx"].value/fft_source.shape[0])
    fy = np.fft.fftfreq(fft_source.shape[1], d=dic["box_size"]["by"].value/fft_source.shape[1])
    fz = np.fft.rfftfreq(fft_source.shape[2], d=dic["box_size"]["bz"].value/fft_source.shape[2])
    fx_3d, fy_3d, fz_3d = np.meshgrid(fx, fy, fz, indexing='ij')
    f_mag = np.sqrt(fx_3d**2 + fy_3d**2 + fz_3d**2)
    
    # Compute the magnitude of the wavevector (l_mag) and handle divisions by zero
    with np.errstate(divide='ignore', invalid='ignore'):
        dic['l_mag'] = np.where(f_mag > 0.0, 1.0 / f_mag, np.nan)

    return dic

@pipe.AddFunction(rerun = RERUN)
def radial_average(dic, num_bins=150, min_modes_per_bin=10):
    
    # Flatten arrays and keep only finite mode wavelengths.
    l_mag_flat = np.asarray(dic["l_mag"]).ravel()
    finite_l = np.isfinite(l_mag_flat)
    l_mag_flat = l_mag_flat[finite_l]

    # Use log-spaced bins to compare with the log-spaced centers used to
    # build the target spectrum.
    l_min = dic["cell_depth"]["dz"].to("kpc") * 4
    l_max = dic["box_size"]["bz"].to("kpc")

    print(f"l_min: {l_min}, l_max: {l_max}, num_bins: {num_bins}")

    l_bins = np.logspace(np.log10(l_min), np.log10(l_max), num_bins)
    dic["l_centers"] = 0.5 * (l_bins[:-1] + l_bins[1:])
    dic["fft_mag_binned"] = {}

    # Assign each mode to a radial bin once, then reuse that binning for every field.
    bin_indices = np.digitize(l_mag_flat, l_bins) - 1
    valid_bins = (bin_indices >= 0) & (bin_indices < len(dic["l_centers"]))
    bin_indices = bin_indices[valid_bins]
    counts_per_bin = np.bincount(bin_indices, minlength=len(dic["l_centers"]))

    for key in dic["fft_mag"]:
        fft_mag_flat = np.asarray(dic["fft_mag"][key]).ravel()
        fft_mag_flat = fft_mag_flat[finite_l][valid_bins]
        finite_power = np.isfinite(fft_mag_flat)

        values = np.full(len(dic["l_centers"]), np.nan)
        if np.any(finite_power):
            weighted_sums = np.bincount(bin_indices[finite_power], weights=fft_mag_flat[finite_power], minlength=len(dic["l_centers"]))
            good_bins = counts_per_bin >= min_modes_per_bin
            values[good_bins] = weighted_sums[good_bins] / counts_per_bin[good_bins]

        dic["fft_mag_binned"][key] = values
    return dic

@pipe.AddFunction(rerun = RERUN)
def plot_power_spectrum(dic_list, savefile='radially_averaged_power_spectrum.png'):
    print("Plotting power spectra...")

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.supxlabel('Distance Scale (kpc)', fontsize=16)
    fig.supylabel('Normalized Magnitude', fontsize=16)

    for halo_n in dic_list:
        dic_halo = dic_list[halo_n]
        for redshift in dic_halo:
            dic = dic_halo[redshift]
            data = dic["fft_mag_binned"]["density"]
            finite = np.isfinite(data)
            if not np.any(finite):
                continue

            normalized = np.full_like(data, np.nan, dtype=float)
            normalized[finite] = data[finite] / np.nanmax(data[finite])
            ax.plot(dic["l_centers"][finite], normalized[finite], label=f'{halo_n} {redshift}')

    ax.legend(fontsize=10)
    fig.tight_layout()
    fig.savefig(savefile, dpi=150)

@pipe.AddFunction(rerun = RERUN)
def create_grid(all_halos, halo_n, z_dir):
    
    dic = all_halos[halo_n][z_dir]

    x_grid = np.linspace(-300, 300, 256)  # Example grid from -300 to 300 with 128 points
    y_grid = np.linspace(-300, 300, 256)  # Example grid from -300 to 300 with 128 points
    z_grid = np.linspace(-300, 300, 256)
    X, Y, Z = np.meshgrid(x_grid, y_grid, z_grid)
    r = np.sqrt(X**2 + Y**2 + Z**2)
    rho = np.interp(r, dic['radius_bin_centers'], dic['median_density'])

    fig, ax = plt.subplots()
    imshow = ax.imshow(rho[:, :, len(z_grid)//2], norm=mpl.colors.LogNorm(), extent=(-300, 300, -300, 300), origin='lower')
    ax.set_title("Perturbation Slice at z=0")
    ax.set_xlabel("x (kpc)")
    ax.set_ylabel("y (kpc)")
    fig.colorbar(imshow, ax=ax, label='density (g/cm^3)')
    fig.savefig("rho.png", dpi=300)

    scale_kpc = 2*np.pi/dic['l_centers']
    normalized_power = dic['fft_mag_binned']['density'] / np.nanmax(dic['fft_mag_binned']['density'])

    valid_scales = scale_kpc[~np.isnan(normalized_power)]  # Example threshold for valid scales
    valid_power = normalized_power[~np.isnan(normalized_power)]
    perturbation = np.random.normal(size=rho.shape) * np.interp(r, valid_scales, valid_power)
    perturbation = gaussian_filter(perturbation, sigma=1)  # Smooth the perturbation field

    rho_perturbed = rho * (1 + perturbation)

    fig, ax = plt.subplots()
    imshow = ax.imshow(rho_perturbed[:, :, len(z_grid)//2], norm=mpl.colors.LogNorm(), extent=(-300, 300, -300, 300), origin='lower')
    ax.set_title("Perturbation Slice at z=0")
    ax.set_xlabel("x (kpc)")
    ax.set_ylabel("y (kpc)")
    fig.colorbar(imshow, ax=ax, label='density (g/cm^3)')
    fig.savefig("initial_conditions_slice.png", dpi=300)

    output_file = "galaxy_parameters.h5"
    rho = rho_perturbed * yt.units.g / yt.units.cm**3  # Convert to physical units
    x_range = x_grid
    y_range = y_grid
    z_range = z_grid    

    with h5py.File(output_file, 'w') as f: 
        # Save the main fields
        f.create_dataset('density', data=rho.value, compression='gzip')
        
        # Save coordinate arrays
        f.create_dataset('x_range', data=x_range)
        f.create_dataset('y_range', data=y_range)
        f.create_dataset('z_range', data=z_range)
        
        # Save units as attributes
        f['density'].attrs['units'] = str(rho.units)
        
        # Save coordinate units
        f['x_range'].attrs['units'] = 'kpc'
        f['y_range'].attrs['units'] = 'kpc'
        f['z_range'].attrs['units'] = 'kpc'

    return 

@pipe.AddFunction(rerun = RERUN)
def list_to_dict(dicts, names):
    """Combine parallel lists of dictionaries and names into a single dictionary.

    Parameters:
        dicts (list[dict]): List of dictionaries to be combined. 
        names (list[str]): List of names/keys to assign to each dictionary in the list

    Returns:
        dict: A dictionary mapping each name from ``names`` to the corresponding dictionary from ``dicts``.
    """
    overarching_dict = {}
    for n, d in zip(names, dicts):
        overarching_dict[n] = d
    return overarching_dict

def main():
    """
    Main function to process simulation data, compute power spectra, and generate plots.
    """
    # Define simulation dataset info
    z_dirs = ["RD0042"] # ["RD0016" ,"RD0020", "RD0027", "RD0032", "RD0042"]
    halos = ["005036"] # ["002392", "002878", "004123", "005016", "005036", "008508"]
    fields = ['density']
    
    collect_halos = []
    for halo_n in halos:

        collect_redshifts = []
        for z_dir in z_dirs:
            # Smooth Profile Extraction
            dictionary = extract_sim_data(halo_n, z_dir, weight_field=None)
            dictionary = calculate_profiles(dictionary)

            # FFT and Power Spectrum Calculation
            dictionary = pull_data(halo_n, z_dir, dictionary, fields, gridsize=(512, 512, 224), left_edge_kpc=(-128, -128, 16), right_edge_kpc=(128, 128, 128))
            dictionary = normalize_fields(dictionary)
            dictionary = compute_power_spectrum(dictionary)
            dictionary = radial_average(dictionary, num_bins=NUM_BINS)
            collect_redshifts.append(dictionary)

        redshift_dict = list_to_dict(collect_redshifts, z_dirs)
        collect_halos.append(redshift_dict)

    all_halos = list_to_dict(collect_halos, halos)
    create_grid(all_halos, halo_n="005036", z_dir="RD0042")
 
    pipe.run()

main()


