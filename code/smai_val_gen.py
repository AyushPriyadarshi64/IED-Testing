import numpy as np
import datafitter

def generate_and_average_three_phase_signals(iterations=100):
    """
    Generates three sinusoidal signals (I_A, I_B, I_C) with same frequency,
    averages each in blocks of 12 samples, and stores results in specified format.
    
    Parameters:
    iterations (int): Number of averaging blocks to process
    
    Returns:
    list: Formatted strings with iteration, timestamp, and averaged values
    """
    w = 100 * np.pi  # Angular frequency (50 Hz)
    sampling_rate = 4000  # Samples per second
    samples_per_block = 12
    
    # Parameters for each phase (amplitude and phase offset in radians)
    params = {
        'I_A': {'amp': 1.0, 'phase': 0},          # Example values
        'I_B': {'amp': 1.0, 'phase': 2*np.pi/3},  # 120° phase difference
        'I_C': {'amp': 1.0, 'phase': 4*np.pi/3}   # 120° phase difference
    }
    
    output_data = []
    
    for i in range(iterations):
        # Calculate start and end sample numbers (1-based index)
        start_sample = i * samples_per_block + 1
        end_sample = (i + 1) * samples_per_block
        
        # Generate time points
        times = np.array([t/sampling_rate for t in range(start_sample, end_sample + 1)])
        
        # Calculate each phase signal and its average
        ia_avg = params['I_A']['amp'] * np.mean(np.sin(w * times + params['I_A']['phase']))
        ib_avg = params['I_B']['amp'] * np.mean(np.sin(w * times + params['I_B']['phase']))
        ic_avg = params['I_C']['amp'] * np.mean(np.sin(w * times + params['I_C']['phase']))
        
        # Format timestamp and values to 6 decimal places
        timestamp = f"{times[-1]:.6f}"
        ia_str = f"{ia_avg:.6f}"
        ib_str = f"{ib_avg:.6f}"
        ic_str = f"{ic_avg:.6f}"
        
        # Format the output string
        row = f"{i},{timestamp},{ia_str},{ib_str},{ic_str},0"
        output_data.append(row)
    
    return output_data

# Generate the data
data = generate_and_average_three_phase_signals(iterations=100)

# Print the first 30 rows as example
# print("data = [")
# for i, row in enumerate(data[:30]):
#     print(f'    "{row}"' + (',' if i < 29 else ''))
# print("]")

print(data)
