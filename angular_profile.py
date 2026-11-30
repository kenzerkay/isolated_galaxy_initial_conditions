import h5py
import numpy as np
import matplotlib.pyplot as plt
import yt

from scipy.ndimage import gaussian_filter
from scipy.interpolate import interpn
from scipy.stats import binned_statistic_dd

import my_cgm_helpers as mcgm
from ndustria import Pipeline

pipe = Pipeline()
RERUN = False

@pipe.AddFunction(rerun = RERUN)
def open_foggie(halo_n, z_dir):

    # Read in Data 
    ds_cosmo   = mcgm.load_foggie_data(halo_n, z_dir)
    center   = mcgm.get_center(halo_n, z_dir)

    # Define CGM Sphere 
    len = 300 
    left_edge = center + [-len, -len, -len] * ds_cosmo.units.kpc
    right_edge = center + [len, len, len] * ds_cosmo.units.kpc
    box = ds_cosmo.box(left_edge, right_edge)
    # sph = ds_cosmo.sphere(center, 15*ds_cosmo.units.kpc)
    cgm = box #- sph

    # Plot a slice to check the data looks correct (and to show where the CGM is)
    yt.SlicePlot(ds_cosmo, 'z', fields=("gas", "density"), center = center, width=(800, 'kpc'), data_source=cgm).save(f'original_image_slice.png')

    # Pull out the Cartesian coordinates and density 
    x = cgm['index', 'x'].to('kpc') - center[0].to('kpc')
    y = cgm['index', 'y'].to('kpc') - center[1].to('kpc')
    z = cgm['index', 'z'].to('kpc') - center[2].to('kpc')
    density = cgm['gas', 'density'].to('g/cm**3')

    # Convert to spherical coordinates
    r_calc = np.sqrt(x**2 + y**2 + z**2)
    theta_calc = np.arccos(z / r_calc)
    phi_calc = (np.arctan2(y, x) + 2*np.pi) % (2*np.pi)  # Fix arctan2 as it was acting funky around period boundaries

    return {'r': r_calc, 
            'theta': theta_calc, 
            'phi': phi_calc, 
            'density': density}

@pipe.AddFunction(rerun = RERUN)
def compute_angular_profile(data):
    r = data['r']
    theta = data['theta']
    phi = data['phi']
    density = data['density']

    # Define bins for r, theta, and phi
    r_bins = np.linspace(data['r'].min(), data['r'].max(), 250)
    theta_bins = np.linspace(0, np.pi, 32)
    phi_bins = np.linspace(0, 2*np.pi, 64)

    # Make a 3D histogram of the data to get the count in each bin
    mass_hist, edges, _ = binned_statistic_dd((r, theta, phi), density, bins=(r_bins, theta_bins, phi_bins), statistic='median')

    return {'r_bins_calc': r_bins, 
            'theta_bins_calc': theta_bins, 
            'phi_bins_calc': phi_bins, 
            'hist': mass_hist, 'edges': edges}

@pipe.AddFunction(rerun = RERUN)
def restore_3d_profile(data):
    hist = data['hist']
    edges = data['edges']

    # Smooth data with Gaussian filter, but only where data exists (avoid spreading NaNs into empty regions)
    # Mask of where data exists
    weights = (~np.isnan(hist)).astype(float)

    # Replace NaNs temporarily with 0
    hist_filled = np.nan_to_num(hist, nan=0.0)

    # Apply smoothing
    sigma = 1  # <-- tune this (1.0–1.5 is a good start)
    hist_smooth = gaussian_filter(hist_filled, sigma=sigma)
    weights_smooth = gaussian_filter(weights, sigma=sigma)

    # Normalize to compute weighted average
    hist = hist_smooth / np.maximum(weights_smooth, 1e-8)

    # Reconstruct the 3D profile from the histogram data
    r_bins = (edges[0][:-1] + edges[0][1:]) / 2
    theta_bins = (edges[1][:-1] + edges[1][1:]) / 2
    phi_bins = (edges[2][:-1] + edges[2][1:]) / 2

    x_grid = np.linspace(-1000, 1000, 256)
    y_grid = np.linspace(-1000, 1000, 256)
    z_grid = np.linspace(-1000, 1000, 256)
    X, Y, Z = np.meshgrid(x_grid, y_grid, z_grid, indexing='ij')

    R = np.sqrt(X**2 + Y**2 + Z**2)
    THETA = np.arccos(np.divide(Z, R, out=np.zeros_like(R), where=R > 0))
    THETA[R < 1e-6] = 0.0 # stabilize near center
    PHI = (np.arctan2(Y, X) + 2*np.pi) % (2*np.pi)

    # Fill in gap around phi=0 by wrapping around the histogram
    phi_ext      = np.concatenate([phi_bins - 2*np.pi, phi_bins, phi_bins + 2*np.pi])
    hist_ext     = np.concatenate([hist]*3, axis=2)
    density_grid = interpn((r_bins, theta_bins, phi_ext), hist_ext, (R, THETA, PHI), method='linear', bounds_error=False, fill_value=0)

    fig, ax = plt.subplots(figsize=(10,8))
    ax.imshow(np.log10(density_grid[:, :, density_grid.shape[2]//2]).T, extent=(x_grid.min(), x_grid.max(), y_grid.min(), y_grid.max()), aspect='auto', origin='lower') # Transpose to correct orientation
    ax.set_title('Reconstructed 3D Angular Profile of Gas Density (Slice at z=0)')
    ax.set_xlabel('X [kpc]')
    ax.set_ylabel('Y [kpc]')
    fig.colorbar(ax.images[0], label=r'$\log_{10}(\rho)$ [g/cm$^3$]')
    fig.savefig("reconstructed_smoothed_image.png", dpi=300)

    data['density_grid'] = density_grid * yt.units.g / yt.units.cm**3
    data['x_range'] = x_grid
    data['y_range'] = y_grid
    data['z_range'] = z_grid

    return data

@pipe.AddFunction(rerun = RERUN)
def write_h5_file(data, output_file='galaxy_parameters.h5'):
    rho = data['density_grid']
    # temp = np.zeros_like(rho)  # Placeholder for temperature, as it's not computed
    x_range = data['x_range']
    y_range = data['y_range']
    z_range = data['z_range']

    with h5py.File(output_file, 'w') as f:
        # Save the main fields
        f.create_dataset('density', data=rho.value, compression='gzip')
        # f.create_dataset('temperature', data=temp.value, compression='gzip')
        
        # Save coordinate arrays
        f.create_dataset('x_range', data=x_range)
        f.create_dataset('y_range', data=y_range)
        f.create_dataset('z_range', data=z_range)
        
        # Save units as attributes
        f['density'].attrs['units'] = str(rho.units)
        # f['temperature'].attrs['units'] = str(temp.units)
        
        # Save coordinate units
        f['x_range'].attrs['units'] = 'kpc'
        f['y_range'].attrs['units'] = 'kpc'
        f['z_range'].attrs['units'] = 'kpc'

    print(f"Data saved to {output_file}")
    return

def main(): 

    halo_n = "005036"
    z_dir = "RD0042"

    data         = open_foggie(halo_n, z_dir)
    profile_data = compute_angular_profile(data)
    all_data     = restore_3d_profile(profile_data)
    write_h5_file(all_data, output_file='density_angular_grid.h5')

    pipe.run()

main()