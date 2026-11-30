 
import yt 
import h5py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import my_cgm_helpers as mcgm

# Read in Data 
halo_n   = "005036"
z_dir    = "RD0042"
ds_cosmo = mcgm.load_foggie_data(halo_n, z_dir)
center   = mcgm.get_center(halo_n, z_dir)
yt.SlicePlot(ds_cosmo, 'z', ('gas', 'density'), center=center, width=(600, 'kpc')).save(f"projection_halo_{halo_n}.png")

# Create a covering grid around the center of the halo
left_edge  = center - 300.0 * ds_cosmo.units.kpc
right_edge = center + 300.0 * ds_cosmo.units.kpc
resolution = [256, 256, 256]  # Define the resolution of the grid
grid       = ds_cosmo.arbitrary_grid(left_edge, right_edge, dims=resolution)
np_grid    = np.array(grid['gas', 'density'].to('g/cm**3'))  # Convert to numpy array in g/cm³

# Display a slice of the density grid at the middle z-index
fig, ax = plt.subplots(figsize=(8, 6))
z_index = resolution[2] // 2
slice_2d = np_grid[:, :, z_index].T
im = ax.imshow(slice_2d, origin='lower', cmap='viridis', norm=LogNorm(), extent=(-300, 300, -300, 300))
fig.colorbar(im, ax=ax, label='Density (g/cm³)')
ax.set_title(f"Density Slice at z=0 for Halo {halo_n}")
ax.set_xlabel("x (kpc)")
ax.set_ylabel("y (kpc)")
plt.savefig(f"density_slice_halo_{halo_n}.png", dpi=300, bbox_inches='tight')   

output_file = "galaxy_parameters.h5"
rho = np_grid * yt.units.g / yt.units.cm**3  # Convert to physical units
x_range = np.linspace(-300, 300, resolution[0])
y_range = np.linspace(-300, 300, resolution[1])
z_range = np.linspace(-300, 300, resolution[2])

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


