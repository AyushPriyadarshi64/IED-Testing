import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy import optimize
import argparse

def fit_least_squares(x, y, omega):
    """
    Fit sinusoidal curve using least squares method.
    Fits: y = A * sin(omega * x + phi) + D
    """
    sinx = np.sin(omega * np.array(x))
    cosx = np.cos(omega * np.array(x))
    ones = np.ones(len(x))  # Add DC component
    X = np.column_stack((sinx, cosx, ones))
    coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    B, C, D = coeffs
    A = np.sqrt(B**2 + C**2)
    phi = np.arctan2(C, B)
    y_fit = A * np.sin(omega * np.array(x) + phi) + D
    ss_res = np.sum((y - y_fit)**2)
    ss_tot = np.sum((y - np.mean(y))**2)
    r2 = 1 - ss_res / ss_tot if ss_tot != 0 else 0
    return A, phi, omega, y_fit, r2, D

def fit_fft(x, y, fs):
    """
    Fit sinusoidal curve using FFT method.
    """
    N = len(y)
    # Remove DC component first
    dc_offset = np.mean(y)
    y_dc_removed = y - dc_offset
    
    y_fft = np.fft.fft(y_dc_removed)
    freqs = np.fft.fftfreq(N, d=1/fs)
    
    # Find the peak frequency (excluding DC)
    idx = np.argmax(np.abs(y_fft[1:N//2])) + 1  # Skip DC component
    freq_peak = freqs[idx]
    omega = 2 * np.pi * freq_peak
    
    # Extract amplitude
    A = 2 * np.abs(y_fft[idx]) / N
    
    # Get the complex coefficient
    coeff = y_fft[idx]
    
    # For a real signal y(t) = A*sin(wt + phi), the FFT gives us:
    # Y[k] = -j * A/2 * e^(j*phi) for positive frequencies
    # So: coeff = -j * A/2 * e^(j*phi)
    # Therefore: j * coeff = A/2 * e^(j*phi)
    # And: phi = angle(j * coeff)
    
    phi = np.angle(1j * coeff)
    
    y_fit = A * np.sin(omega * np.array(x) + phi) + dc_offset
    
    # Calculate proper goodness-of-fit metrics
    ss_res = np.sum((y - y_fit)**2)  # Sum of squares of residuals
    ss_tot = np.sum((y - np.mean(y))**2)  # Total sum of squares
    r2 = 1 - ss_res / ss_tot if ss_tot != 0 else 0  # R-squared
    
    rmse = np.sqrt(np.mean((y - y_fit)**2))  # Root Mean Square Error
    mae = np.mean(np.abs(y - y_fit))  # Mean Absolute Error
    
    return A, phi, omega, y_fit, r2, rmse, mae, dc_offset

def estimate_frequency(x, y):
    """
    Estimate the fundamental frequency from the data using FFT.
    """
    # Calculate sampling frequency
    dt = np.mean(np.diff(x))
    fs = 1.0 / dt
    
    N = len(y)
    y_fft = np.fft.fft(y - np.mean(y))
    freqs = np.fft.fftfreq(N, d=dt)
    
    # Find peak frequency (excluding DC)
    idx = np.argmax(np.abs(y_fft[1:N//2])) + 1
    return freqs[idx]

def fit_sinusoidal_curves(data_input, sampling_freq=None, system_freq=None, max_samples=None):
    """
    Fit sinusoidal curves to columns 3, 4, and 5 of data.
    
    Parameters:
    data_input: either path to CSV file or data string
    sampling_freq: sampling frequency (Hz), if None will be estimated
    system_freq: expected system frequency (Hz), if None will be estimated
    max_samples: maximum number of samples to use, if None uses all data
    """
    
    # Read data - handle both file path and string input
    try:
        if isinstance(data_input, str) and '\n' in data_input:
            # It's a data string, parse it
            from io import StringIO
            df = pd.read_csv(StringIO(data_input.strip()), header=None)
        else:
            # It's a file path
            df = pd.read_csv(data_input, header=None)  # No header expected
    except Exception as e:
        print(f"Error reading data: {e}")
        return
    
    # Check if we have at least 6 columns (index, timestamp, col3, col4, col5, col6)
    if df.shape[1] < 6:
        print(f"Error: Data must have at least 6 columns, found {df.shape[1]}")
        return
    
    print(f"Data shape: {df.shape}")
    print("First few rows:")
    print(df.head())
    
    # Get columns 3, 4, 5 (0-indexed: columns 2, 3, 4)
    # Your data format: index, timestamp, col3, col4, col5, col6
    col_names = ['col3', 'col4', 'col5']
    data_cols = [df.iloc[:, i+2] for i in range(3)]  # columns 2, 3, 4 (col3, col4, col5)
    
    # Limit samples if specified
    if max_samples and max_samples < len(data_cols[0]):
        data_cols = [col[:max_samples] for col in data_cols]
    
    # Create time vector based on column 2 (timestamp)
    time_data = df.iloc[:, 1].values  # column 1 (second column, 0-indexed as 1)
    
    # Limit time data if max_samples is specified
    if max_samples and max_samples < len(time_data):
        time_data = time_data[:max_samples]
    
    print(f"Time data range: {time_data[0]} to {time_data[-1]}")
    print(f"Time data sample: {time_data[:5]}")
    
    # Convert to proper time scale
    if np.all(time_data >= 0) and np.all(time_data <= 1):
        # Already in seconds
        x = time_data
        print("Timestamp data appears to be in seconds")
    elif np.mean(time_data) > 1000:  # Likely milliseconds
        x = time_data / 1000.0  # Convert to seconds
        print("Detected timestamp data in milliseconds, converted to seconds")
    else:
        x = time_data
        print("Using timestamp data as-is")
    
    # Ensure x starts from 0 or close to 0
    x = x - x[0]
    
    print(f"Processed time vector: {x[0]:.6f} to {x[-1]:.6f} seconds")
    
    # Calculate sampling frequency from actual time data
    if len(x) > 1:
        dt = np.mean(np.diff(x))
        sampling_freq = 1.0 / dt
        print(f"Calculated sampling frequency: {sampling_freq:.2f} Hz")
        print(f"Average time step: {dt:.6f} seconds")
    else:
        sampling_freq = 1.0
        print("Warning: Only one data point, using default sampling frequency")
    
    # Estimate system frequency if not provided
    if system_freq is None:
        # Use the first column to estimate frequency
        system_freq = abs(estimate_frequency(x, data_cols[0]))
        print(f"Estimated system frequency: {system_freq:.2f} Hz")
    
    omega = 2 * np.pi * system_freq
    
    # Create figure with subplots
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    fig.suptitle('Sinusoidal Curve Fitting for Columns 3, 4, 5', fontsize=16)
    
    results = {}
    
    for i, (col_data, col_name) in enumerate(zip(data_cols, col_names)):
        y = col_data.values
        
        print(f"\n{col_name} data range: {np.min(y)} to {np.max(y)}")
        
        # Perform least squares fitting
        try:
            A_ls, phi_ls, omega_ls, y_fit_ls, r2_ls, D_ls = fit_least_squares(x, y, omega)
            
            # Perform FFT fitting
            A_fft, phi_fft, omega_fft, y_fit_fft, r2_fft, rmse_fft, mae_fft, dc_fft = fit_fft(x, y, sampling_freq)
            
            # Store results
            results[col_name] = {
                'least_squares': {
                    'amplitude': A_ls,
                    'phase': phi_ls,
                    'frequency': omega_ls / (2 * np.pi),
                    'dc_offset': D_ls,
                    'r_squared': r2_ls,
                    'fitted_curve': y_fit_ls
                },
                'fft': {
                    'amplitude': A_fft,
                    'phase': phi_fft,
                    'frequency': omega_fft / (2 * np.pi),
                    'dc_offset': dc_fft,
                    'r_squared': r2_fft,
                    'rmse': rmse_fft,
                    'mae': mae_fft,
                    'fitted_curve': y_fit_fft
                }
            }
            
            # Plot results with highlighted data points
            ax = axes[i]
            ax.plot(x, y, 'b-', label='Original Data', alpha=0.7, linewidth=1)
            ax.scatter(x, y, c='blue', s=30, alpha=0.8, zorder=5, edgecolors='darkblue', linewidth=0.5)
            ax.plot(x, y_fit_ls, 'r--', label=f'Least Squares (R²={r2_ls:.3f})', linewidth=2)
            ax.plot(x, y_fit_fft, 'g:', label=f'FFT (R²={r2_fft:.3f})', linewidth=2)
            
            # Add text annotations with fitting parameters
            # Create text box with parameters for both methods
            ls_text = f'LS: A={A_ls:.1f}, ω={omega_ls:.2f}, φ={phi_ls:.2f}'
            fft_text = f'FFT: A={A_fft:.1f}, ω={omega_fft:.2f}, φ={phi_fft:.2f}'
            param_text = f'{ls_text}\n{fft_text}'
            
            # Position text box in upper right corner
            ax.text(0.98, 0.98, param_text, transform=ax.transAxes, 
                   verticalalignment='top', horizontalalignment='right',
                   bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8),
                   fontsize=9, fontfamily='monospace')
            
            ax.set_title(f'{col_name} - Sinusoidal Curve Fitting')
            ax.set_xlabel('Time (s)')
            ax.set_ylabel('Amplitude')
            ax.legend(loc='upper left')
            ax.grid(True, alpha=0.3)
            
            # Print results
            print(f"\n{col_name} Results:")
            print("Least Squares Method:")
            print(f"  Amplitude: {A_ls:.3f}")
            print(f"  Phase: {phi_ls:.3f} rad ({np.degrees(phi_ls):.1f}°)")
            print(f"  Frequency: {omega_ls/(2*np.pi):.3f} Hz")
            print(f"  DC Offset: {D_ls:.3f}")
            print(f"  R-squared: {r2_ls:.3f}")
            
            print("FFT Method:")
            print(f"  Amplitude: {A_fft:.3f}")
            print(f"  Phase: {phi_fft:.3f} rad ({np.degrees(phi_fft):.1f}°)")
            print(f"  Frequency: {omega_fft/(2*np.pi):.3f} Hz")
            print(f"  DC Offset: {dc_fft:.3f}")
            print(f"  R-squared: {r2_fft:.3f}")
            print(f"  RMSE: {rmse_fft:.3f}")
            print(f"  MAE: {mae_fft:.3f}")
            
        except Exception as e:
            print(f"Error fitting {col_name}: {e}")
            continue
    
    plt.tight_layout()
    
    # Save the plot
    if isinstance(data_input, str) and '\n' in data_input:
        output_filename = "sinusoidal_fits_data.png"
    else:
        output_filename = f"sinusoidal_fits_{data_input.split('/')[-1].split('.')[0]}.png"
    plt.savefig(output_filename, dpi=150, bbox_inches='tight')
    print(f"\nPlot saved as: {output_filename}")
    
    plt.show()
    
    return results

def main():
    parser = argparse.ArgumentParser(description='Fit sinusoidal curves to CSV data columns 3, 4, 5')
    parser.add_argument('file', help='CSV file path')
    parser.add_argument('--sampling_freq', type=float, help='Sampling frequency (Hz)')
    parser.add_argument('--system_freq', type=float, help='Expected system frequency (Hz)')
    parser.add_argument('--max_samples', type=int, help='Maximum number of samples to use')
    
    args = parser.parse_args()
    
    results = fit_sinusoidal_curves(
        args.file, 
        sampling_freq=args.sampling_freq,
        system_freq=args.system_freq,
        max_samples=args.max_samples
    )
    
    return results

if __name__ == "__main__":
    # Example usage:
    # python sinusoidal_fitting.py data.csv --sampling_freq 4800 --system_freq 50
    
    # Example with corrected data string:
    # Fixed the example data to use proper timestamps from column 2
    base_data = ['0,0.003000,0.470858,0.492705,-0.963563,0', '1,0.006000,0.956966,-0.380393,-0.576573,0', '2,0.009000,0.654123,-0.939884,0.285761,0', '3,0.012000,-0.187998,-0.724507,0.912505,0', '4,0.015000,-0.875128,0.088175,0.786953,0', '5,0.018000,-0.840777,0.828163,0.012614,0', '6,0.021000,-0.113264,0.885389,-0.772125,0', '7,0.024000,0.707627,0.212674,-0.920301,0', '8,0.027000,0.945129,-0.635376,-0.309754,0', '9,0.030000,0.403440,-0.959603,0.556163,0', '10,0.033000,-0.470858,-0.492705,0.963563,0', '11,0.036000,-0.956966,0.380393,0.576573,0', '12,0.039000,-0.654123,0.939884,-0.285761,0', '13,0.042000,0.187998,0.724507,-0.912505,0', '14,0.045000,0.875128,-0.088175,-0.786953,0', '15,0.048000,0.840777,-0.828163,-0.012614,0', '16,0.051000,0.113264,-0.885389,0.772125,0', '17,0.054000,-0.707627,-0.212674,0.920301,0', '18,0.057000,-0.945129,0.635376,0.309754,0', '19,0.060000,-0.403440,0.959603,-0.556163,0', '20,0.063000,0.470858,0.492705,-0.963563,0', '21,0.066000,0.956966,-0.380393,-0.576573,0', '22,0.069000,0.654123,-0.939884,0.285761,0', '23,0.072000,-0.187998,-0.724507,0.912505,0', '24,0.075000,-0.875128,0.088175,0.786953,0', '25,0.078000,-0.840777,0.828163,0.012614,0', '26,0.081000,-0.113264,0.885389,-0.772125,0', '27,0.084000,0.707627,0.212674,-0.920301,0', '28,0.087000,0.945129,-0.635376,-0.309754,0', '29,0.090000,0.403440,-0.959603,0.556163,0', '30,0.093000,-0.470858,-0.492705,0.963563,0', '31,0.096000,-0.956966,0.380393,0.576573,0', '32,0.099000,-0.654123,0.939884,-0.285761,0', '33,0.102000,0.187998,0.724507,-0.912505,0', '34,0.105000,0.875128,-0.088175,-0.786953,0', '35,0.108000,0.840777,-0.828163,-0.012614,0', '36,0.111000,0.113264,-0.885389,0.772125,0', '37,0.114000,-0.707627,-0.212674,0.920301,0', '38,0.117000,-0.945129,0.635376,0.309754,0', '39,0.120000,-0.403440,0.959603,-0.556163,0', '40,0.123000,0.470858,0.492705,-0.963563,0', '41,0.126000,0.956966,-0.380393,-0.576573,0', '42,0.129000,0.654123,-0.939884,0.285761,0', '43,0.132000,-0.187998,-0.724507,0.912505,0', '44,0.135000,-0.875128,0.088175,0.786953,0', '45,0.138000,-0.840777,0.828163,0.012614,0', '46,0.141000,-0.113264,0.885389,-0.772125,0', '47,0.144000,0.707627,0.212674,-0.920301,0', '48,0.147000,0.945129,-0.635376,-0.309754,0', '49,0.150000,0.403440,-0.959603,0.556163,0', '50,0.153000,-0.470858,-0.492705,0.963563,0', '51,0.156000,-0.956966,0.380393,0.576573,0', '52,0.159000,-0.654123,0.939884,-0.285761,0', '53,0.162000,0.187998,0.724507,-0.912505,0', '54,0.165000,0.875128,-0.088175,-0.786953,0', '55,0.168000,0.840777,-0.828163,-0.012614,0', '56,0.171000,0.113264,-0.885389,0.772125,0', '57,0.174000,-0.707627,-0.212674,0.920301,0', '58,0.177000,-0.945129,0.635376,0.309754,0', '59,0.180000,-0.403440,0.959603,-0.556163,0', '60,0.183000,0.470858,0.492705,-0.963563,0', '61,0.186000,0.956966,-0.380393,-0.576573,0', '62,0.189000,0.654123,-0.939884,0.285761,0', '63,0.192000,-0.187998,-0.724507,0.912505,0', '64,0.195000,-0.875128,0.088175,0.786953,0', '65,0.198000,-0.840777,0.828163,0.012614,0', '66,0.201000,-0.113264,0.885389,-0.772125,0', '67,0.204000,0.707627,0.212674,-0.920301,0', '68,0.207000,0.945129,-0.635376,-0.309754,0', '69,0.210000,0.403440,-0.959603,0.556163,0', '70,0.213000,-0.470858,-0.492705,0.963563,0', '71,0.216000,-0.956966,0.380393,0.576573,0', '72,0.219000,-0.654123,0.939884,-0.285761,0', '73,0.222000,0.187998,0.724507,-0.912505,0', '74,0.225000,0.875128,-0.088175,-0.786953,0', '75,0.228000,0.840777,-0.828163,-0.012614,0', '76,0.231000,0.113264,-0.885389,0.772125,0', '77,0.234000,-0.707627,-0.212674,0.920301,0', '78,0.237000,-0.945129,0.635376,0.309754,0', '79,0.240000,-0.403440,0.959603,-0.556163,0', '80,0.243000,0.470858,0.492705,-0.963563,0', '81,0.246000,0.956966,-0.380393,-0.576573,0', '82,0.249000,0.654123,-0.939884,0.285761,0', '83,0.252000,-0.187998,-0.724507,0.912505,0', '84,0.255000,-0.875128,0.088175,0.786953,0', '85,0.258000,-0.840777,0.828163,0.012614,0', '86,0.261000,-0.113264,0.885389,-0.772125,0', '87,0.264000,0.707627,0.212674,-0.920301,0', '88,0.267000,0.945129,-0.635376,-0.309754,0', '89,0.270000,0.403440,-0.959603,0.556163,0', '90,0.273000,-0.470858,-0.492705,0.963563,0', '91,0.276000,-0.956966,0.380393,0.576573,0', '92,0.279000,-0.654123,0.939884,-0.285761,0', '93,0.282000,0.187998,0.724507,-0.912505,0', '94,0.285000,0.875128,-0.088175,-0.786953,0', '95,0.288000,0.840777,-0.828163,-0.012614,0', '96,0.291000,0.113264,-0.885389,0.772125,0', '97,0.294000,-0.707627,-0.212674,0.920301,0', '98,0.297000,-0.945129,0.635376,0.309754,0', '99,0.300000,-0.403440,0.959603,-0.556163,0']
    
    # Create extended dataset for better fitting
    data_lines = []
    base_timestamp = 0.0
    for repeat in range(1):  # Repeat 3 times for better frequency resolution
        for i, line in enumerate(base_data):
            parts = line.split(",")
            srno = int(parts[0]) + repeat * len(base_data)
            # Use the original timestamp pattern but continue the sequence
            timestamp = base_timestamp + float(parts[1])
            new_line = f"{srno},{timestamp:.6f},{','.join(parts[2:])}"
            data_lines.append(new_line)
        base_timestamp += 0.033333  # Continue timestamp sequence
    
    data = "\n".join(data_lines)
    
    # Test with the example data:
    print("Testing with example data...")
    results = fit_sinusoidal_curves(data)
    
    # Or use command line arguments for file input:
    # main()