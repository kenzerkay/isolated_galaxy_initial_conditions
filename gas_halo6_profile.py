import csv
import numpy as np

# cgs constants
G = 6.67430e-8
K_B = 1.380649e-16
M_H = 1.6735575e-24
M_SUN = 1.9891e33
MPC_CM = 3.0857e24
KEV_PER_ERG = 6.241509074e8
RHO_CRIT = 1.8788e-29 * 0.49

# halo parameters
MASS_MSUN = 1.0e12
CONCENTRATION = 10.0
RATIO = 10.0
MU = 0.59
GAMMA = 5.0 / 3.0
LAMBDA = 2e-23 # Calibrate to larger number to bring down density at large radii 
BINS = 8192
OUTPUT = "gas_halo6_profile.csv"

MASS = MASS_MSUN * M_SUN
R200 = (3.0 * MASS / (4.0 * np.pi * 200.0 * RHO_CRIT)) ** (1.0 / 3.0)
SCALE_RADIUS = R200 / CONCENTRATION
R_MAX = 2.163 * SCALE_RADIUS
RADIAL_MAX = 7.0 * R200

rho_0 = 200.0 * CONCENTRATION**3 / 3.0/ (np.log1p(CONCENTRATION) - CONCENTRATION / (1.0 + CONCENTRATION))* RHO_CRIT
mass_rmax = 4.0 * np.pi * rho_0 * SCALE_RADIUS**3 * (np.log1p(R_MAX / SCALE_RADIUS) - (R_MAX / SCALE_RADIUS) / (1.0 + R_MAX / SCALE_RADIUS))

radius = np.linspace(0.0, RADIAL_MAX, BINS)
dr = radius[1] - radius[0]
pressure = np.empty(BINS)

# Boundary pressure at R200; Enzo extends the profile outward separately.
vcirc2_max = G * mass_rmax / R_MAX
boundary = np.argmin(np.abs(radius - R200))
entropy_boundary = 39.0 * vcirc2_max / 1.0e10 / 4.0e4 * (radius[boundary] / R200) ** 1.1 / KEV_PER_ERG + (2.0 * MU * M_H) ** (1.0 / 3.0) * (radius[boundary] * LAMBDA * RATIO / 3.0) ** (2.0 / 3.0)
pressure[boundary] = (1.1 / MU) * (0.25 * MU * M_H * vcirc2_max / entropy_boundary ** (1.0 / GAMMA)) ** (GAMMA / (GAMMA - 1.0))

# Fixed-step RK4 integration inward from R200.
for index in range(boundary, 0, -1):
    r = radius[index]
    p = pressure[index]
    step = -dr

    mass = np.where(r <= R_MAX, r / R_MAX * mass_rmax, 4.0 * np.pi * rho_0 * SCALE_RADIUS**3 * (np.log1p(r / SCALE_RADIUS) - (r / SCALE_RADIUS) / (1.0 + r / SCALE_RADIUS)))
    entropy = 39.0 * vcirc2_max / 1.0e10 / 4.0e4 * (r / R200) ** 1.1 / KEV_PER_ERG + (2.0 * MU * M_H) ** (1.0 / 3.0) * (r * LAMBDA * RATIO / 3.0) ** (2.0 / 3.0)
    k1 = -G * mass / r**2 * 1.22 * M_H * (p / ((1.1 / MU) * entropy)) ** (1.0 / GAMMA)

    r = r + 0.5 * step
    p = p + 0.5 * step * k1
    mass = np.where(r <= R_MAX, r / R_MAX * mass_rmax, 4.0 * np.pi * rho_0 * SCALE_RADIUS**3 * (np.log1p(r / SCALE_RADIUS) - (r / SCALE_RADIUS) / (1.0 + r / SCALE_RADIUS)))
    entropy = 39.0 * vcirc2_max / 1.0e10 / 4.0e4 * (r / R200) ** 1.1 / KEV_PER_ERG + (2.0 * MU * M_H) ** (1.0 / 3.0) * (r * LAMBDA * RATIO / 3.0) ** (2.0 / 3.0)
    k2 = -G * mass / r**2 * 1.22 * M_H * (p / ((1.1 / MU) * entropy)) ** (1.0 / GAMMA)

    p = pressure[index] + 0.5 * step * k2
    mass = np.where(r <= R_MAX, r / R_MAX * mass_rmax, 4.0 * np.pi * rho_0 * SCALE_RADIUS**3 * (np.log1p(r / SCALE_RADIUS) - (r / SCALE_RADIUS) / (1.0 + r / SCALE_RADIUS)))
    entropy = 39.0 * vcirc2_max / 1.0e10 / 4.0e4 * (r / R200) ** 1.1 / KEV_PER_ERG + (2.0 * MU * M_H) ** (1.0 / 3.0) * (r * LAMBDA * RATIO / 3.0) ** (2.0 / 3.0)
    k3 = -G * mass / r**2 * 1.22 * M_H * (p / ((1.1 / MU) * entropy)) ** (1.0 / GAMMA)

    r = radius[index] + step
    p = pressure[index] + step * k3
    mass = np.where(r <= R_MAX, r / R_MAX * mass_rmax, 4.0 * np.pi * rho_0 * SCALE_RADIUS**3 * (np.log1p(r / SCALE_RADIUS) - (r / SCALE_RADIUS) / (1.0 + r / SCALE_RADIUS)))
    entropy = 39.0 * vcirc2_max / 1.0e10 / 4.0e4 * (r / R200) ** 1.1 / KEV_PER_ERG + (2.0 * MU * M_H) ** (1.0 / 3.0) * (r * LAMBDA * RATIO / 3.0) ** (2.0 / 3.0)
    k4 = -G * mass / r**2 * 1.22 * M_H * (p / ((1.1 / MU) * entropy)) ** (1.0 / GAMMA)

    pressure[index - 1] = pressure[index] + step * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0

pressure_slope = (np.log10(pressure[boundary]) - np.log10(pressure[boundary - 1])) / (
    np.log10(radius[boundary]) - np.log10(radius[boundary - 1])
)
outer = radius > radius[boundary]
pressure[outer] = 10.0 ** (
    pressure_slope * np.log10(radius[outer] / R200) + np.log10(pressure[boundary])
)

density = np.empty(BINS)
for index, r in enumerate(radius):
    mass = np.where(r <= R_MAX, r / R_MAX * mass_rmax, 4.0 * np.pi * rho_0 * SCALE_RADIUS**3 * (np.log1p(r / SCALE_RADIUS) - (r / SCALE_RADIUS) / (1.0 + r / SCALE_RADIUS)))
    entropy = 39.0 * vcirc2_max / 1.0e10 / 4.0e4 * (r / R200) ** 1.1 / KEV_PER_ERG + (2.0 * MU * M_H) ** (1.0 / 3.0) * (r * LAMBDA * RATIO / 3.0) ** (2.0 / 3.0)
    number_density = (2.0 * (pressure[index] / ((1.1 / MU) * entropy)) ** (1.0 / GAMMA)
                      if not outer[index] else
                      -2.0 * pressure[index] / r * pressure_slope / (1.22 * M_H * G * mass / r**2))
    density[index] = number_density * MU * M_H

with open(OUTPUT, "w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["radius_kpc", "density_g_cm^-3"])
    for radius_value, density_value in zip(radius, density):
        writer.writerow([radius_value / (MPC_CM / 1000.0), density_value])

print(f"R200 = {R200 / (MPC_CM / 1000.0):.3f} kpc")
print(f"Radial limit = {RADIAL_MAX / (MPC_CM / 1000.0):.3f} kpc")
print(f"Wrote {BINS} rows to {OUTPUT}")
