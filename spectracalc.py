import seabreeze.spectrometers as sb
import matplotlib.pyplot as plt

# Connect to your USB2000+
devices = sb.list_devices()
if not devices:
    raise Exception("No spectrometer found!")
spec = sb.Spectrometer(devices[0])

# Capture spectrum
wavelengths = spec.wavelengths()
intensities = spec.intensities()

# Plot
plt.figure(figsize=(10, 5))
plt.plot(wavelengths, intensities)
plt.xlabel("Wavelength (nm)")
plt.ylabel("Intensity (counts)")
plt.title("Spectrum Measurement")
plt.grid(True)
plt.show()

# Close connection
spec.close()