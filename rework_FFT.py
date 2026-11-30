import yt
import numpy as np
import h5py

import matplotlib.pyplot as plt
import pandas as pd
import matplotlib as mpl
from scipy.ndimage import gaussian_filter

from ndustria import Pipeline
import my_cgm_helpers as mcgm

pipe = Pipeline(name="FFT_ICs", parallel=True)
RERUN = True

@pipe.AddFunction(rerun = RERUN)
def read_in_profile(filename):
    df = pd.read_csv(filename)
    radius = df['radius_kpc'].to_numpy()
    density= df['density_g_cm^-3'].to_numpy()
    return {"radius": radius, "density": density }

@pipe.AddFunction(rerun = RERUN)
def pull_data(halo_n, z_dir, field = "density", gridsize=(10, 10, 10), left_edge_kpc=(10, 10, 10), right_edge_kpc=(20, 20, 20)):

    # Load dataset and get center and virial quantities
    ds = mcgm.load_foggie_data(halo_n, z_dir)
    center = mcgm.get_center(halo_n, z_dir)

    # Create uniform 3D grid
    left_edge = center + yt.YTArray(left_edge_kpc, "kpc")
    right_edge = center + yt.YTArray(right_edge_kpc, "kpc")
    box_size = (right_edge - left_edge).to("kpc") # Cache the physical box size before handing the edges to yt.
    grid = ds.arbitrary_grid(left_edge.copy(), right_edge.copy(), dims=gridsize)

    # # Save the grid as a dataset and generate a projection plot for visualization
    # save_grid = grid.save_as_dataset(fields = field, filename=f'grid_halo_{halo_n}.h5')
    # ds_grid = yt.load(save_grid)
    # p = yt.ProjectionPlot(ds_grid, 'y', fields=("gas", "density"))
    # p.save(f'projection_plot_grid_{halo_n}.png')

    # Create distance grid - distance from center for each cell
    x = np.linspace(left_edge[0].value, right_edge[0].value, gridsize[0])
    y = np.linspace(left_edge[1].value, right_edge[1].value, gridsize[1])
    z = np.linspace(left_edge[2].value, right_edge[2].value, gridsize[2])
    xx, yy, zz = np.meshgrid(x, y, z, indexing='ij')
    distance_grid = np.sqrt((xx - center[0].value)**2 + (yy - center[1].value)**2 + (zz - center[2].value)**2) *ds.units.kpc

    return {
            f"{field}": grid[field].to('g/cm**3'),
            "box_size": {"bx": box_size[0], "by": box_size[1], "bz": box_size[2]},
            "distance_grid": distance_grid.to('kpc'), 
            "cell_depth":{"dx": box_size[0] / gridsize[0], "dy": box_size[1] / gridsize[1], "dz": box_size[2] / gridsize[2]}
            }

@pipe.AddFunction(rerun = RERUN)
def normalize_fields(perturbations, profile, field = "density"):

    # Interpolate the median density profile to the radius values in our data.
    density_values = perturbations[field].to_value()
    density_interpolated = np.interp(perturbations['distance_grid'].flatten().to_value(), profile['radius'], profile['density'])
    normalized_density = density_values.flatten() / density_interpolated

    # Normalize the density by the mean density in the CGM to get dimensionless fluctuations.
    mean_density = np.mean(normalized_density)
    normalized_density = (normalized_density - mean_density) / mean_density
    perturbations[F'{field}_normalized'] = normalized_density.reshape(perturbations[field].shape)

    # print("Old Mean Density:", mean_density)
    # print("New Mean Density:", np.mean(perturbations['{field}_normalized']))

    return perturbations 

@pipe.AddFunction(rerun = RERUN)
def compute_power_spectrum(dic, field = "density"):

    # Compute the FFT of the normalized density field and calculate the power spectrum
    fft_source = dic[f'{field}_normalized']
    fft = np.fft.rfftn(fft_source)
    power = (np.abs(fft)**2).astype(float)
    norm = float(np.prod(fft_source.shape))
    dic[f'fft_{field}'] = power / norm

    # To convert to physical units, divide by box size
    # frequencies in cycles per kpc (units: 1/kpc)
    fx = np.fft.fftfreq(fft_source.shape[0], d=dic["box_size"]["bx"].value/fft_source.shape[0])
    fy = np.fft.fftfreq(fft_source.shape[1], d=dic["box_size"]["by"].value/fft_source.shape[1])
    fz = np.fft.rfftfreq(fft_source.shape[2], d=dic["box_size"]["bz"].value/fft_source.shape[2])
    fx_3d, fy_3d, fz_3d = np.meshgrid(fx, fy, fz, indexing='ij')
    f_mag = np.sqrt(fx_3d**2 + fy_3d**2 + fz_3d**2)
    
    # Compute the magnitude of the wavevector (l_mag) and handle divisions by zero
    with np.errstate(divide='ignore', invalid='ignore'):
        dic[f'l_mag_{field}'] = np.where(f_mag > 0.0, 1.0 / f_mag, np.nan)

    return dic

@pipe.AddFunction(rerun = RERUN)
def radial_average(dic, field="density", num_bins=150, min_modes_per_bin=10):
    
    # Flatten arrays and keep only finite mode wavelengths.
    l_mag_flat = np.asarray(dic[f"l_mag_{field}"]).ravel()
    finite_l = np.isfinite(l_mag_flat)
    l_mag_flat = l_mag_flat[finite_l]

    # Use log-spaced bins to compare with the log-spaced centers used to
    # build the target spectrum.
    l_min = dic["cell_depth"]["dz"].to("kpc") * 4
    l_max = dic["box_size"]["bz"].to("kpc")

    print(f"l_min: {l_min}, l_max: {l_max}, num_bins: {num_bins}")

    l_bins = np.logspace(np.log10(l_min), np.log10(l_max), num_bins)
    dic["l_centers"] = 0.5 * (l_bins[:-1] + l_bins[1:])

    # Assign each mode to a radial bin once, then reuse that binning for every field.
    bin_indices = np.digitize(l_mag_flat, l_bins) - 1
    valid_bins = (bin_indices >= 0) & (bin_indices < len(dic["l_centers"]))
    bin_indices = bin_indices[valid_bins]
    counts_per_bin = np.bincount(bin_indices, minlength=len(dic["l_centers"]))

    fft_mag_flat = np.asarray(dic[f"fft_{field}"]).ravel()
    fft_mag_flat = fft_mag_flat[finite_l][valid_bins]
    finite_power = np.isfinite(fft_mag_flat)

    values = np.full(len(dic["l_centers"]), np.nan)
    if np.any(finite_power):
        weighted_sums = np.bincount(bin_indices[finite_power], weights=fft_mag_flat[finite_power], minlength=len(dic["l_centers"]))
        good_bins = counts_per_bin >= min_modes_per_bin
        values[good_bins] = weighted_sums[good_bins] / counts_per_bin[good_bins]

    dic[f"fft_{field}_binned"] = values

    return dic

@pipe.AddFunction(rerun = RERUN)
def create_grid(radial_perturbation, profile,  field = 'density', output_file='galaxy_parameters.h5'):
    
    x_grid = np.linspace(-1000, 1000, 256)  
    y_grid = np.linspace(-1000, 1000, 256)  
    z_grid = np.linspace(-1000, 1000, 256)
    X, Y, Z = np.meshgrid(x_grid, y_grid, z_grid)
    r = np.sqrt(X**2 + Y**2 + Z**2)
    rho = np.interp(r, profile['radius'], profile['density'])

    scale_kpc = 2*np.pi/radial_perturbation['l_centers']
    normalized_power = radial_perturbation[f'fft_{field}_binned'] / np.nanmax(radial_perturbation[f'fft_{field}_binned'])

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

    return rho

def main():

    z_dir = "RD0042" 
    halo_n = "005036"

    profile        = read_in_profile("gas_halo6_profile.csv")
    perturbations  = pull_data(halo_n=halo_n, z_dir=z_dir, field="density", gridsize=(512, 512, 224), left_edge_kpc=(-128, -128, 16), right_edge_kpc=(128, 128, 128))
    normalized     = normalize_fields(perturbations, profile)
    power_spectrum = compute_power_spectrum(normalized, field="density")
    radial_bins    = radial_average(power_spectrum, field="density")
    create_grid(radial_bins, profile, field="density", output_file='density_FFT_ICs_grid.h5')

    pipe.run()

main()
































    # fig, ax = plt.subplots()
    # imshow = ax.imshow(rho[:, :, len(z_grid)//2], norm=mpl.colors.LogNorm(), extent=(-300, 300, -300, 300), origin='lower')
    # ax.set_title("Perturbation Slice at z=0")
    # ax.set_xlabel("x (kpc)")
    # ax.set_ylabel("y (kpc)")
    # fig.colorbar(imshow, ax=ax, label='density (g/cm^3)')
    # fig.savefig("rho.png", dpi=300)






    # plot_power_spectrum(radial_bins)
    # plot_profile(profile)












# @pipe.AddFunction(rerun = RERUN)
# def plot_power_spectrum(dic_list, savefile='radially_averaged_power_spectrum.png'):
#     print("Plotting power spectra...")

#     fig, ax = plt.subplots(figsize=(12, 6))
#     ax.set_xlabel('Distance Scale (kpc)', fontsize=16)
#     ax.set_ylabel('Normalized Magnitude', fontsize=16)
#     ax.set_xscale('log')
#     ax.set_yscale('log')
#     ax.set_title('Radially Averaged Power Spectrum', fontsize=18)
#     ax.plot(dic_list["l_centers"], dic_list["fft_density_binned"], label='Density', color='blue')
#     ax.legend(fontsize=14)
#     fig.savefig(savefile)



    # # Perform 3D Fourier transform (convert to plain numpy array first)
    # dic[f'fft_{field}'] = {}


# def plot_profile(profile):
#     fig, ax = plt.subplots(figsize=(8, 6))
#     ax.plot(profile["radius"], profile["density"])
#     ax.set_xlabel("Radius [kpc]")
#     ax.set_ylabel("Density [g/cm^3]")
#     ax.set_title("Gas Halo Density Profile")
#     ax.set_yscale('log')
#     ax.set_xscale('log')
#     fig.savefig("gas_halo6_profile.png")