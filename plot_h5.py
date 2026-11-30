import h5py
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm 

#Read in the h5 file and return the data as a dictionary
def read_h5_file(filename):
    data = {}
    with h5py.File(filename, 'r') as f:
        for key in f.keys():
            data[key] = f[key][:]
    return data

# Plot the density data from the h5 file
def plot_data(data, filename):
    density = data.get('density', None)
    x = data.get('x_range', None)
    y = data.get('y_range', None)
    z = data.get('z_range', None)

    # Example: Plotting the first dataset
    fig, ax = plt.subplots()
    im = ax.imshow(density[: , : , len(density[0, 0, :]) // 2 ], norm = LogNorm(), extent=[x[0], x[-1], y[0], y[-1]], cmap='viridis', origin='lower')
    ax.set_title('Density Profile')
    ax.set_xlabel('X-axis')
    ax.set_ylabel('Y-axis')
    fig.colorbar(im, ax=ax, label='Density')
    fig.savefig(filename)

def main():
    filename = "./ICs_FFT/galaxy_parameters.h5"  # Replace with your actual file path
    data = read_h5_file(filename)
    plot_data(data, f'density_check_FFT.png')

    filename = "./ICs_angular/galaxy_parameters.h5"  # Replace with your actual file path
    data = read_h5_file(filename)
    plot_data(data, f'density_check_angular.png')

    filename = "./ICs_FOGGIE/galaxy_parameters.h5"  # Replace with your actual file path
    data = read_h5_file(filename)
    plot_data(data, f'density_check_FOGGIE.png')

main()