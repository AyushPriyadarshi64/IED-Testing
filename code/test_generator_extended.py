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

def theoretical_trip_boundaries(ref_min_w1, ref_max_w1, ref_min_w2, ref_max_w2, k, trip_threshold):
    """
    Case 1: Cannot Trip Analysis - Determines if system can never trip under worst-case conditions
    Case 2: Guaranteed Trip Analysis - Determines if system will definitely trip under best-case conditions
    
    Args:
        ref_min_w1: Reference minimum current value for Winding 1
        ref_max_w1: Reference maximum current value for Winding 1
        ref_min_w2: Reference minimum current value for Winding 2
        ref_max_w2: Reference maximum current value for Winding 2
        k: Ratio Ur_W2 / Ur_W1
        trip_threshold: Trip current threshold
    
    Returns:
        Dictionary with analysis results
    """
    
    print("=== Theoretical Trip Boundary Analysis ===")
    print(f"Reference W1 current range: [{ref_min_w1}, {ref_max_w1}]")
    print(f"Reference W2 current range: [{ref_min_w2}, {ref_max_w2}]")
    print(f"k (Ur_W2/Ur_W1): {k}")
    print(f"Trip threshold: {trip_threshold}")
    print()
    
    # Case 1: Cannot Trip Analysis
    print("--- Case 1: Cannot Trip Analysis ---")
    max_amplitude_idl1_worst_case = ref_max_w1 + k * ref_max_w2
    cannot_trip = max_amplitude_idl1_worst_case <= trip_threshold
    
    print(f"Worst-case maximum IDL1 amplitude: {max_amplitude_idl1_worst_case:.6f}")
    print(f"Trip threshold: {trip_threshold:.6f}")
    
    if cannot_trip:
        print("Result: It cannot trip.")
    else:
        print("Result: It may trip.")
    
    # Maximum allowable current for 100% guarantee
    i_threshold = trip_threshold / (1 + k)
    print(f"Maximum allowable current for 100% no-trip guarantee: {i_threshold:.6f}")
    print()
    
    # Case 2: Guaranteed Trip Analysis
    print("--- Case 2: Guaranteed Trip Analysis ---")
    
    # Calculate component amplitudes at reference levels
    amplitude_p1_at_min_w1 = ref_min_w1
    amplitude_p1_at_max_w1 = ref_max_w1
    amplitude_p2_at_min_w2 = k * ref_min_w2
    amplitude_p2_at_max_w2 = k * ref_max_w2
    
    print(f"P1 amplitude at min W1: {amplitude_p1_at_min_w1:.6f}")
    print(f"P1 amplitude at max W1: {amplitude_p1_at_max_w1:.6f}")
    print(f"P2 amplitude at min W2: {amplitude_p2_at_min_w2:.6f}")
    print(f"P2 amplitude at max W2: {amplitude_p2_at_max_w2:.6f}")
    
    # Calculate absolute minimum possible IDL1 amplitude across boundary scenarios
    scenarios = [
        abs(amplitude_p1_at_min_w1 - amplitude_p2_at_min_w2),
        abs(amplitude_p1_at_min_w1 - amplitude_p2_at_max_w2),
        abs(amplitude_p1_at_max_w1 - amplitude_p2_at_min_w2),
        abs(amplitude_p1_at_max_w1 - amplitude_p2_at_max_w2)
    ]
    
    r_idl1_abs_min_bound = min(scenarios)
    guaranteed_trip = r_idl1_abs_min_bound > trip_threshold
    
    print(f"Boundary scenario amplitudes: {[f'{s:.6f}' for s in scenarios]}")
    print(f"Absolute minimum IDL1 amplitude: {r_idl1_abs_min_bound:.6f}")
    print(f"Trip threshold: {trip_threshold:.6f}")
    
    if guaranteed_trip:
        print("Result: It will definitely trip.")
    else:
        print("Result: It may not trip.")
    
    return {
        'cannot_trip': cannot_trip,
        'guaranteed_trip': guaranteed_trip,
        'max_worst_case_idl1': max_amplitude_idl1_worst_case,
        'min_best_case_idl1': r_idl1_abs_min_bound,
        'max_allowable_current': i_threshold,
        'trip_threshold': trip_threshold
    }

def comprehensive_idl_analysis(I1, I2, I3, I4, I5, I6, phi, k):
    """
    Case 3: Comprehensive IDL Analysis - Detailed calculation of instantaneous magnitude and phase
    
    Args:
        I1, I2, I3, I4, I5, I6: Amplitudes of respective currents
        phi: Phase angle difference between W1 and W2 systems (in radians)
        k: Ratio Ur_W2 / Ur_W1
    
    Returns:
        Dictionary with detailed IDL analysis
    """
    
    print("=== Comprehensive IDL Analysis ===")
    print(f"Current amplitudes: I1={I1}, I2={I2}, I3={I3}, I4={I4}, I5={I5}, I6={I6}")
    print(f"Phase difference (phi): {phi:.6f} radians ({math.degrees(phi):.2f}°)")
    print(f"k (Ur_W2/Ur_W1): {k}")
    print()
    
    # Coefficients for each IDL
    coefficients = {
        'IDL1': {'c': [2/3, -1/3, -1/3], 'd': [-1, 0, 1]},
        'IDL2': {'c': [-1/3, 2/3, -1/3], 'd': [1, -1, 0]},
        'IDL3': {'c': [-1/3, -1/3, 2/3], 'd': [0, 1, -1]}
    }
    
    currents = [I1, I2, I3, I4, I5, I6]
    results = {}
    
    for idl_name, coeff in coefficients.items():
        print(f"--- {idl_name} Calculation ---")
        
        # P1 component coefficients
        c1, c2, c3 = coeff['c']
        A1 = c1 * I1 - 0.5 * (c2 * I2 + c3 * I3)
        B1 = (math.sqrt(3)/2) * (c3 * I3 - c2 * I2)
        
        # print(f"P1 component: A1={A1:.6f}, B1={B1:.6f}")
        
        # P2 component coefficients (initial frame)
        d1, d2, d3 = coeff['d']
        A2_prime = (k/math.sqrt(3)) * (d1 * I4 - 0.5 * (d2 * I5 + d3 * I6))
        B2_prime = (k/math.sqrt(3)) * ((math.sqrt(3)/2) * (d3 * I6 - d2 * I5))
        
        # print(f"P2 component (initial): A2'={A2_prime:.6f}, B2'={B2_prime:.6f}")
        
        # Convert P2 to sin(ωt) and cos(ωt) reference frame
        R2 = math.sqrt(A2_prime**2 + B2_prime**2)
        alpha2_prime = math.atan2(B2_prime, A2_prime)
        
        A2 = R2 * math.cos(phi + alpha2_prime)
        B2 = R2 * math.sin(phi + alpha2_prime)
        
        # print(f"P2 component (converted): R2={R2:.6f}, alpha2'={alpha2_prime:.6f} rad")
        # print(f"P2 component (final): A2={A2:.6f}, B2={B2:.6f}")
        
        # Overall IDL coefficients
        A_IDL = A1 + A2
        B_IDL = B1 + B2
        
        # Calculate magnitude and phase
        magnitude = math.sqrt(A_IDL**2 + B_IDL**2)
        phase = math.atan2(B_IDL, A_IDL)
        
        print(f"Combined: A_IDL={A_IDL:.6f}, B_IDL={B_IDL:.6f}")
        print(f"Magnitude: {magnitude:.6f}")
        print(f"Phase: {phase:.6f} radians ({math.degrees(phase):.2f}°)")
        print()
        
        results[idl_name] = {
            'magnitude': magnitude,
            'phase_rad': phase,
            'phase_deg': math.degrees(phase),
            'A_component': A_IDL,
            'B_component': B_IDL,
            'P1_A': A1,
            'P1_B': B1,
            'P2_A': A2,
            'P2_B': B2
        }
    
    return results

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

def run_trip_boundary_analysis():
    """Run theoretical trip boundary analysis"""
    
    print("=== Trip Boundary Analysis Setup ===")
    
    # Get reference current ranges
    ref_min_w1 = float(input("Enter reference minimum current W1: "))
    ref_max_w1 = float(input("Enter reference maximum current W1: "))
    ref_min_w2 = float(input("Enter reference minimum current W2: "))
    ref_max_w2 = float(input("Enter reference maximum current W2: "))
    
    # Get system parameters
    k = float(input("Enter k (Ur_W2/Ur_W1): "))
    trip_threshold = float(input("Enter trip threshold: "))
    
    print("\n" + "="*50)
    
    results = theoretical_trip_boundaries(ref_min_w1, ref_max_w1, ref_min_w2, ref_max_w2, k, trip_threshold)
    
    return results

def run_comprehensive_idl_analysis():
    """Run comprehensive IDL analysis"""
    
    print("=== Comprehensive IDL Analysis Setup ===")
    
    # Get current amplitudes
    I1 = float(input("Enter I1 amplitude: "))
    I2 = float(input("Enter I2 amplitude: "))
    I3 = float(input("Enter I3 amplitude: "))
    I4 = float(input("Enter I4 amplitude: "))
    I5 = float(input("Enter I5 amplitude: "))
    I6 = float(input("Enter I6 amplitude: "))
    
    # Get phase difference
    phi_deg = float(input("Enter phase difference phi (degrees): "))
    phi = math.radians(phi_deg)
    
    # Get k ratio
    k = float(input("Enter k (Ur_W2/Ur_W1): "))
    
    print("\n" + "="*50)
    
    results = comprehensive_idl_analysis(I1, I2, I3, I4, I5, I6, phi, k)
    
    return results

def example_comprehensive_analysis():
    """Example comprehensive analysis with all three cases"""
    
    print("=== Example: Complete System Analysis ===")
    
    # Example parameters
    ref_min_w1, ref_max_w1 = 0.5, 5.0
    ref_min_w2, ref_max_w2 = 0.3, 3.0
    k = 1.2
    trip_threshold = 10.0
    
    I1, I2, I3 = 2.0, 2.0, 2.0
    I4, I5, I6 = 1.5, 1.5, 1.5
    phi = math.radians(30)  # 30 degrees
    
    print("Using example parameters:")
    print(f"W1 range: [{ref_min_w1}, {ref_max_w1}], W2 range: [{ref_min_w2}, {ref_max_w2}]")
    print(f"k: {k}, Trip threshold: {trip_threshold}")
    print(f"Currents: I1-I3={I1}, I4-I6={I4}, phi={math.degrees(phi)}°")
    print()
    
    # Run all analyses
    boundary_results = theoretical_trip_boundaries(ref_min_w1, ref_max_w1, ref_min_w2, ref_max_w2, k, trip_threshold)
    print("\n" + "="*50)
    
    idl_results = comprehensive_idl_analysis(I1, I2, I3, I4, I5, I6, phi, k)
    
    return boundary_results, idl_results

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

# if __name__ == "__main__":
#     print("=== Comprehensive Trip Analysis System ===")
#     print("Choose an analysis mode:")
#     print("1. Interactive Bisection Search")
#     print("2. Theoretical Trip Boundary Analysis")
#     print("3. Comprehensive IDL Analysis")
#     print("4. Complete System Analysis (Example)")
#     print("5. Verify IDL Calculation")
    
#     choice = input("Enter choice (1-5): ").strip()
    
#     if choice == "1":
#         run_interactive_bisection()
#     elif choice == "2":
#         run_trip_boundary_analysis()
#     elif choice == "3":
#         run_comprehensive_idl_analysis()
#     elif choice == "4":
#         example_comprehensive_analysis()
#     elif choice == "5":
#         amp = float(input("Enter amplitude to test: "))
#         # Use example vectors for verification
#         il_vectors = {
#             'il1_w1': (0.964, -24.75),
#             'il2_w1': (0.964, -144.75),
#             'il3_w1': (0.964, 95.25),
#             'il1_w2': (0.757, -69.74),
#             'il2_w2': (0.757, -189.74),
#             'il3_w2': (0.757, 50.26),
#             'urw1': 1.0,
#             'urw2': 1.0
#         }
#         verify_idl_calculation(amp, il_vectors)
#     else:
#         print("Invalid choice")
    
#     print("\n=== System Ready ===")
#     print("Available functions:")
#     print("- test_generator_interactive(): Interactive bisection search")
#     print("- theoretical_trip_boundaries(): Boundary analysis")
#     print("- comprehensive_idl_analysis(): Detailed IDL calculation")
#     print("- example_comprehensive_analysis(): Complete system demo")


# ============================================================================
# EXAMPLE USAGE OF ALL THREE CASES - COMMENTED OUT FOR REFERENCE
# ============================================================================

"""
# =============================================================================
# CASE 1: INTERACTIVE BISECTION SEARCH EXAMPLE
# =============================================================================
# This case performs an interactive bisection search to find the exact trip point
# by testing midpoints and narrowing down the range based on actual trip results

# Example parameters for interactive bisection search
val1 = 0.5          # Lower current amplitude bound
val2 = 8.0          # Upper current amplitude bound
iunre = 2.5         # IUNRE protection setting
base_current = 4.0  # Base current reference
error_threshold = 0.01  # Convergence threshold (1% accuracy)

# Example current vectors - these represent the phasor currents in the system
il_vectors_example = {
    'il1_w1': (0.964, -24.75),    # Winding 1, Phase 1: (amplitude, phase in degrees)
    'il2_w1': (0.964, -144.75),   # Winding 1, Phase 2: (amplitude, phase in degrees)
    'il3_w1': (0.964, 95.25),     # Winding 1, Phase 3: (amplitude, phase in degrees)
    'il1_w2': (0.757, -69.74),    # Winding 2, Phase 1: (amplitude, phase in degrees)
    'il2_w2': (0.757, -189.74),   # Winding 2, Phase 2: (amplitude, phase in degrees)
    'il3_w2': (0.757, 50.26),     # Winding 2, Phase 3: (amplitude, phase in degrees)
    'urw1': 1.0,                  # Voltage reference for Winding 1
    'urw2': 1.2                   # Voltage reference for Winding 2
}

# Run the interactive bisection search
# This will prompt the user at each iteration to confirm if the system trips
low_result, high_result, iterations = test_generator_interactive(
    val1, val2, il_vectors_example, iunre, base_current, error_threshold
)

print(f"Interactive bisection completed:")
print(f"Trip point is between {low_result:.6f} and {high_result:.6f}")
print(f"Estimated trip current: {(low_result + high_result) / 2:.6f}")
print(f"Completed in {iterations} iterations")
"""

"""
# =============================================================================
# CASE 2: THEORETICAL TRIP BOUNDARY ANALYSIS EXAMPLE
# =============================================================================
# This case analyzes theoretical boundaries to determine if a system:
# a) Cannot trip under any conditions (worst-case analysis)
# b) Will definitely trip under all conditions (best-case analysis)

# Example parameters for boundary analysis
ref_min_w1 = 0.8    # Minimum reference current for Winding 1
ref_max_w1 = 4.5    # Maximum reference current for Winding 1
ref_min_w2 = 0.6    # Minimum reference current for Winding 2
ref_max_w2 = 3.2    # Maximum reference current for Winding 2
k_ratio = 1.3       # Voltage ratio Ur_W2/Ur_W1
trip_threshold = 8.0  # Trip current threshold

# Run theoretical boundary analysis
boundary_results = theoretical_trip_boundaries(
    ref_min_w1, ref_max_w1, ref_min_w2, ref_max_w2, k_ratio, trip_threshold
)

print(f"Boundary analysis results:")
print(f"Cannot trip: {boundary_results['cannot_trip']}")
print(f"Guaranteed trip: {boundary_results['guaranteed_trip']}")
print(f"Maximum allowable current for no-trip guarantee: {boundary_results['max_allowable_current']:.6f}")
print(f"Worst-case maximum IDL1: {boundary_results['max_worst_case_idl1']:.6f}")
print(f"Best-case minimum IDL1: {boundary_results['min_best_case_idl1']:.6f}")
"""


# =============================================================================
# CASE 3: COMPREHENSIVE IDL ANALYSIS EXAMPLE
# =============================================================================
# This case performs detailed phasor analysis of IDL currents considering
# instantaneous magnitudes, phases, and component contributions

# Example current amplitudes for all six phases
I1 = 2.5    # Phase 1, Winding 1 current amplitude
I2 = 2.3    # Phase 2, Winding 1 current amplitude  
I3 = 2.7    # Phase 3, Winding 1 current amplitude
I4 = 1.8    # Phase 1, Winding 2 current amplitude
I5 = 1.9    # Phase 2, Winding 2 current amplitude
I6 = 1.7    # Phase 3, Winding 2 current amplitude

# Phase difference between winding systems
phi_degrees = 45.0  # Phase difference in degrees
phi_radians = math.radians(phi_degrees)

# Voltage ratio between windings
k_comprehensive = 1.15

# Trip threshold for this example (define before use)
trip_threshold = 8.0

# Run comprehensive IDL analysis
idl_results = comprehensive_idl_analysis(
    I1, I2, I3, I4, I5, I6, phi_radians, k_comprehensive
)

print(f"Comprehensive IDL analysis results:")
for idl_name, data in idl_results.items():
    print(f"{idl_name}:")
    print(f"  Magnitude: {data['magnitude']:.6f}")
    print(f"  Phase: {data['phase_deg']:.2f}°")
    print(f"  A-component: {data['A_component']:.6f}")
    print(f"  B-component: {data['B_component']:.6f}")
    print(f"  P1 contribution: A1={data['P1_A']:.6f}, B1={data['P1_B']:.6f}")
    print(f"  P2 contribution: A2={data['P2_A']:.6f}, B2={data['P2_B']:.6f}")
    print()

# Find the maximum IDL magnitude for trip evaluation
max_idl_magnitude = max(data['magnitude'] for data in idl_results.values())
print(f"Maximum IDL magnitude: {max_idl_magnitude:.6f}")
print(f"Trip evaluation against threshold {trip_threshold}: {'TRIP' if max_idl_magnitude >= trip_threshold else 'NO TRIP'}")


"""
# =============================================================================
# COMPLETE SYSTEM ANALYSIS EXAMPLE
# =============================================================================
# This example combines all three cases for a comprehensive system evaluation

# System parameters
system_params = {
    'ref_min_w1': 1.0, 'ref_max_w1': 5.0,
    'ref_min_w2': 0.8, 'ref_max_w2': 4.0,
    'k': 1.25,
    'trip_threshold': 12.0,
    'I1': 3.0, 'I2': 3.0, 'I3': 3.0,
    'I4': 2.4, 'I5': 2.4, 'I6': 2.4,
    'phi_deg': 30.0
}

print("=== COMPLETE SYSTEM ANALYSIS ===")
print(f"System parameters: {system_params}")
print()

# Step 1: Boundary analysis to understand theoretical limits
print("Step 1: Theoretical Boundary Analysis")
boundary_analysis = theoretical_trip_boundaries(
    system_params['ref_min_w1'], system_params['ref_max_w1'],
    system_params['ref_min_w2'], system_params['ref_max_w2'],
    system_params['k'], system_params['trip_threshold']
)

print(f"Boundary conclusions:")
print(f"- System cannot trip: {boundary_analysis['cannot_trip']}")
print(f"- System guaranteed to trip: {boundary_analysis['guaranteed_trip']}")
print()

# Step 2: Detailed IDL analysis at specific operating point
print("Step 2: Comprehensive IDL Analysis at Operating Point")
phi_rad = math.radians(system_params['phi_deg'])
idl_analysis = comprehensive_idl_analysis(
    system_params['I1'], system_params['I2'], system_params['I3'],
    system_params['I4'], system_params['I5'], system_params['I6'],
    phi_rad, system_params['k']
)

max_idl = max(data['magnitude'] for data in idl_analysis.values())
print(f"Maximum IDL at operating point: {max_idl:.6f}")
print(f"Trip prediction: {'TRIP' if max_idl >= system_params['trip_threshold'] else 'NO TRIP'}")
print()

# Step 3: If needed, interactive bisection to find exact trip point
if not boundary_analysis['cannot_trip'] and not boundary_analysis['guaranteed_trip']:
    print("Step 3: Interactive bisection needed to find exact trip point")
    print("(This would require user interaction - see Case 1 example)")
else:
    print("Step 3: Interactive bisection not needed - boundaries are definitive")

print()
print("=== ANALYSIS COMPLETE ===")
"""

# ============================================================================
# MAIN EXECUTION SECTION
# ============================================================================

if __name__ == "__main__":
    print("=== Trip Analysis System with Examples ===")
    print("This file contains three main analysis cases:")
    print("1. Interactive Bisection Search - finds exact trip point through user testing")
    print("2. Theoretical Boundary Analysis - determines trip possibility without testing")
    print("3. Comprehensive IDL Analysis - detailed phasor calculations")
    print()
    print("All example usage is commented out above.")
    print("Uncomment the relevant sections to run specific examples.")
    print()
    print("Available functions:")
    print("- test_generator_interactive()")
    print("- theoretical_trip_boundaries()")
    print("- comprehensive_idl_analysis()")
    print("- calculate_idl_currents()")