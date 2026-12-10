import numpy as np
import math

def test_generator_interactive(val1, val2, il_vectors, iunre, base_current, error_threshold=1e-2):
    """
    Interactive bisection search for trip testing with user input at each step
    
    Args:
        val1: Lower current amplitude value
        val2: Higher current amplitude value  
        il_vectors: Dictionary with current vectors (already in final form)
        iunre: IUNRE system parameter
        base_current: Base current value
        error_threshold: Convergence threshold (default 1e-2)
    
    Returns:
        Tuple: (final_low, final_high, iterations_performed)
    """
    
    trip_current = iunre * base_current
    
    print(f"=== Interactive Trip Testing ===")
    print(f"Trip current threshold: {trip_current}")
    print(f"Initial testing range: {val1} to {val2}")
    print(f"Error threshold: {error_threshold}")
    
    # Calculate expected number of iterations
    range_size = val2 - val1
    expected_iterations = math.ceil(math.log2(range_size / error_threshold))
    print(f"Expected iterations: ~{expected_iterations}")
    print(f"Range size: {range_size}")
    print()
    
    low = val1
    high = val2
    iteration = 0
    
    while (high - low) > error_threshold:
        iteration += 1
        mid = (low + high) / 2
        
        print(f"--- Iteration {iteration} ---")
        print(f"Current range: [{low:.6f}, {high:.6f}]")
        print(f"Range size: {high - low:.6f}")
        print(f"Testing midpoint: {mid:.6f}")
        
        # Calculate theoretical IDL currents and show analysis
        idl_currents = calculate_idl_currents(mid, il_vectors)
        idl_magnitudes = np.abs(idl_currents)
        
        print(f"\nTheoretical Analysis at {mid:.6f}:")
        print(f"  IDL1 magnitude: {idl_magnitudes[0]:.6f}")
        print(f"  IDL2 magnitude: {idl_magnitudes[1]:.6f}")
        print(f"  IDL3 magnitude: {idl_magnitudes[2]:.6f}")
        print(f"  Trip threshold: {trip_current:.6f}")
        
        # Check theoretical trip condition
        theoretical_trip = np.any(idl_magnitudes >= trip_current)
        max_idl = np.max(idl_magnitudes)
        
        print(f"  Maximum IDL: {max_idl:.6f}")
        print(f"  Theoretical prediction: {'TRIP' if theoretical_trip else 'NO TRIP'}")
        
        # Ask user for actual test result
        while True:
            user_input = input(f"\nDoes the system trip at {mid:.6f}? (Y/N): ").strip().upper()
            if user_input in ['Y', 'N']:
                break
            print("Please enter Y or N")
        
        trips = (user_input == 'Y')
        
        if trips:
            high = mid
            print(f"Trip confirmed - searching lower half: [{low:.6f}, {mid:.6f}]")
        else:
            low = mid  
            print(f"No trip - searching upper half: [{mid:.6f}, {high:.6f}]")
        
        print()
    
    print(f"=== Convergence Achieved ===")
    print(f"Total iterations performed: {iteration}")
    print(f"Final range: [{low:.6f}, {high:.6f}]")
    print(f"Final range size: {high - low:.6f} (< {error_threshold})")
    print(f"Estimated trip current: {(low + high) / 2:.6f}")
    
    return low, high, iteration

def calculate_idl_currents(current_amplitude, il_vectors):
    """
    Calculate IDL currents using the matrix equation
    
    Args:
        current_amplitude: Scaling factor for current amplitude
        il_vectors: Dictionary containing current vectors with their amplitudes, frequencies, phases
    
    Returns:
        numpy array of IDL currents [IDL1, IDL2, IDL3]
    """
    
    # Matrix coefficients
    c1 = 1/3
    c2 = 1/math.sqrt(3)
    
    # Matrix M1
    m1 = np.array([
        [2, -1, -1],
        [-1, 2, -1], 
        [-1, -1, 2]
    ])
    
    # Matrix M2
    m2 = np.array([
        [-1, 0, 1],
        [1, -1, 0],
        [0, 1, -1]
    ])
    
    # Convert polar to complex (amplitude scaled by current_amplitude)
    def polar_to_complex(amplitude, phase_deg):
        phase_rad = math.radians(phase_deg)
        scaled_amp = amplitude * current_amplitude
        return scaled_amp * (math.cos(phase_rad) + 1j * math.sin(phase_rad))
    
    # IL_W1 vector (scale the given amplitudes by current_amplitude)
    il_w1 = np.array([
        polar_to_complex(il_vectors['il1_w1'][0], il_vectors['il1_w1'][1]),
        polar_to_complex(il_vectors['il2_w1'][0], il_vectors['il2_w1'][1]),
        polar_to_complex(il_vectors['il3_w1'][0], il_vectors['il3_w1'][1])
    ])
    
    # IL_W2 vector (scale the given amplitudes by current_amplitude) 
    il_w2 = np.array([
        polar_to_complex(il_vectors['il1_w2'][0], il_vectors['il1_w2'][1]),
        polar_to_complex(il_vectors['il2_w2'][0], il_vectors['il2_w2'][1]),
        polar_to_complex(il_vectors['il3_w2'][0], il_vectors['il3_w2'][1])
    ])
    
    # Calculate first term: c1 * M1 * IL_W1
    term1 = c1 * np.dot(m1, il_w1)
    
    # Calculate second term: (URW2/URW1) * c2 * M2 * IL_W2
    ur_ratio = il_vectors['urw2'] / il_vectors['urw1']
    term2 = ur_ratio * c2 * np.dot(m2, il_w2)
    
    # Final IDL currents
    idl_currents = term1 + term2
    
    return idl_currents

def run_interactive_bisection():
    """Run interactive bisection with user inputs"""
    
    print("=== Interactive Bisection Trip Generator ===")
    
    # Get basic parameters
    val1 = float(input("Enter val1 (lower current amplitude): "))
    val2 = float(input("Enter val2 (higher current amplitude): "))
    
    # Get error threshold
    error_threshold = float(input("Enter error threshold (e.g., 0.01 for 10^-2): "))
    
    # Get system parameters
    iunre = float(input("Enter IUNRE value: "))
    base_current = float(input("Enter base current: "))
    
    # Get current vectors
    print("\nEnter current vector amplitudes and phases:")
    
    print("For IL_W1:")
    il1_w1_amp = float(input("IL1_W1 amplitude: "))
    il1_w1_phase = float(input("IL1_W1 phase (degrees): "))
    il2_w1_amp = float(input("IL2_W1 amplitude: "))
    il2_w1_phase = float(input("IL2_W1 phase (degrees): "))
    il3_w1_amp = float(input("IL3_W1 amplitude: "))
    il3_w1_phase = float(input("IL3_W1 phase (degrees): "))
    
    print("For IL_W2:")
    il1_w2_amp = float(input("IL1_W2 amplitude: "))
    il1_w2_phase = float(input("IL1_W2 phase (degrees): "))
    il2_w2_amp = float(input("IL2_W2 amplitude: "))
    il2_w2_phase = float(input("IL2_W2 phase (degrees): "))
    il3_w2_amp = float(input("IL3_W2 amplitude: "))
    il3_w2_phase = float(input("IL3_W2 phase (degrees): "))
    
    # UR values
    urw1 = float(input("Enter UR_W1: "))
    urw2 = float(input("Enter UR_W2: "))
    
    # Create il_vectors dictionary
    il_vectors = {
        'il1_w1': (il1_w1_amp, il1_w1_phase),
        'il2_w1': (il2_w1_amp, il2_w1_phase),
        'il3_w1': (il3_w1_amp, il3_w1_phase),
        'il1_w2': (il1_w2_amp, il1_w2_phase),
        'il2_w2': (il2_w2_amp, il2_w2_phase),
        'il3_w2': (il3_w2_amp, il3_w2_phase),
        'urw1': urw1,
        'urw2': urw2
    }
    
    print("\n" + "="*50)
    
    low, high, iterations = test_generator_interactive(val1, val2, il_vectors, iunre, base_current, error_threshold)
    
    return low, high, iterations

def example_interactive():
    """Quick example with predefined values"""
    
    print("=== Quick Example (1 to 100, threshold 0.01) ===")
    
    # Parameters for your example
    val1 = 1.0
    val2 = 100.0
    error_threshold = 0.01
    iunre = 10  # Example value
    base_current = 1.0  # Example value
    
    # Current vectors as you specified (amplitude, phase in degrees)
    il_vectors = {
        'il1_w1': (0.964, -0.432 * 180/math.pi),  # Convert radians to degrees
        'il2_w1': (0.964, (-0.432 - 2*math.pi/3) * 180/math.pi),
        'il3_w1': (0.964, (-0.432 + 2*math.pi/3) * 180/math.pi),
        'il1_w2': (0.757, -1.217 * 180/math.pi),
        'il2_w2': (0.757, (-1.217 - 2*math.pi/3) * 180/math.pi),
        'il3_w2': (0.757, (-1.217 + 2*math.pi/3) * 180/math.pi),
        'urw1': 1.0,
        'urw2': 1.0
    }
    
    low, high, iterations = test_generator_interactive(val1, val2, il_vectors, iunre, base_current, error_threshold)
    
    return low, high, iterations

# Utility function to verify IDL calculations
def verify_idl_calculation(current_amplitude, il_vectors):
    """Verify IDL calculation step by step"""
    
    print(f"=== Verifying IDL Calculation at amplitude {current_amplitude} ===")
    
    idl_currents = calculate_idl_currents(current_amplitude, il_vectors)
    idl_magnitudes = np.abs(idl_currents)
    idl_phases = np.angle(idl_currents, deg=True)
    
    print("IDL Results:")
    for i, (mag, phase) in enumerate(zip(idl_magnitudes, idl_phases), 1):
        print(f"  IDL{i}: {mag:.6f} ∠ {phase:.2f}°")
    
    return idl_currents, idl_magnitudes

if __name__ == "__main__":
    print("Choose an option:")
    print("1. Run interactive bisection with custom inputs")
    print("2. Run quick example (1 to 100, threshold 0.01)")
    print("3. Verify IDL calculation at specific amplitude")
    
    choice = input("Enter choice (1/2/3): ").strip()
    
    if choice == "1":
        run_interactive_bisection()
    elif choice == "2":
        example_interactive()
    elif choice == "3":
        amp = float(input("Enter amplitude to test: "))
        # Use example vectors for verification
        il_vectors = {
            'il1_w1': (2.5, 0.0),
            'il2_w1': (2.3,  -120.0),
            'il3_w1': (2.7,  120.0),
            'il1_w2': (1.8, 45.0),
            'il2_w2': (1.9,  -75.0),
            'il3_w2': (1.7, 165.0),
            'urw1': 1.0, 
            'urw2': 1.15
        }
        verify_idl_calculation(amp, il_vectors)
    else:
        print("Invalid choice")
    
    print("\nInteractive Trip Generator Ready!")
    print("Use test_generator_interactive() for step-by-step bisection search.")