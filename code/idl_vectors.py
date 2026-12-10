import math

def to_ab_components(amplitude, phase_deg):
    """
    Converts a sinusoidal current from (amplitude, phase_degrees) to
    (A_component, B_component) where current = A_component*sin(wt) + B_component*cos(wt).
    """
    phase_rad = math.radians(phase_deg)
    A_component = amplitude * math.cos(phase_rad)
    B_component = amplitude * math.sin(phase_rad)
    return A_component, B_component

def calculate_idl_vectors(data):
    """
    Calculates the magnitude and phase of IDL1, IDL2, and IDL3 currents.

    Args:
        data (dict): A dictionary containing current amplitudes and phases,
                     and Ur_W1/Ur_W2 values.
                     Example: {'il1_w1': (amp, phase_deg), ..., 'urw1': val, 'urw2': val}

    Returns:
        dict: A dictionary with magnitudes and phases (in degrees and radians)
              for IDL1, IDL2, and IDL3.
    """
    # Extract input data
    I1, phase1_deg = data['il1_w1']
    I2, phase2_deg = data['il2_w1']
    I3, phase3_deg = data['il3_w1']
    I4, phase4_deg = data['il1_w2']
    I5, phase5_deg = data['il2_w2']
    I6, phase6_deg = data['il3_w2']
    urw1 = data['urw1']
    urw2 = data['urw2']

    # Calculate k
    k = urw2 / urw1
    sqrt3 = math.sqrt(3)

    # Convert all input currents to their A and B components
    # A_comp = I * cos(phase_rad), B_comp = I * sin(phase_rad)
    A_IL1W1, B_IL1W1 = to_ab_components(I1, phase1_deg)
    A_IL2W1, B_IL2W1 = to_ab_components(I2, phase2_deg)
    A_IL3W1, B_IL3W1 = to_ab_components(I3, phase3_deg)

    A_IL1W2, B_IL1W2 = to_ab_components(I4, phase4_deg)
    A_IL2W2, B_IL2W2 = to_ab_components(I5, phase5_deg)
    A_IL3W2, B_IL3W2 = to_ab_components(I6, phase6_deg)

    # --- Calculate IDL1 components (A_IDL1, B_IDL1) ---
    # P1_IDL1 contributions
    A_P1_IDL1 = (2/3) * A_IL1W1 - (1/3) * A_IL2W1 - (1/3) * A_IL3W1
    B_P1_IDL1 = (2/3) * B_IL1W1 - (1/3) * B_IL2W1 - (1/3) * B_IL3W1

    # P2_IDL1 contributions
    # From the matrix: IDL1_P2 = (k/sqrt3) * (-IL1_W2 + IL3_W2)
    A_P2_IDL1 = (k / sqrt3) * (-A_IL1W2 + A_IL3W2)
    B_P2_IDL1 = (k / sqrt3) * (-B_IL1W2 + B_IL3W2)

    # Total IDL1 A and B components
    A_IDL1 = A_P1_IDL1 + A_P2_IDL1
    B_IDL1 = B_P1_IDL1 + B_P2_IDL1

    # Magnitude and Phase for IDL1
    Magnitude_IDL1 = math.sqrt(A_IDL1**2 + B_IDL1**2)
    Phase_IDL1_rad = math.atan2(B_IDL1, A_IDL1)
    Phase_IDL1_deg = math.degrees(Phase_IDL1_rad)

    # --- Calculate IDL2 components (A_IDL2, B_IDL2) ---
    # P1_IDL2 contributions
    A_P1_IDL2 = (-1/3) * A_IL1W1 + (2/3) * A_IL2W1 - (1/3) * A_IL3W1
    B_P1_IDL2 = (-1/3) * B_IL1W1 + (2/3) * B_IL2W1 - (1/3) * B_IL3W1

    # P2_IDL2 contributions
    # From the matrix: IDL2_P2 = (k/sqrt3) * (IL1_W2 - IL2_W2)
    A_P2_IDL2 = (k / sqrt3) * (A_IL1W2 - A_IL2W2)
    B_P2_IDL2 = (k / sqrt3) * (B_IL1W2 - B_IL2W2)

    # Total IDL2 A and B components
    A_IDL2 = A_P1_IDL2 + A_P2_IDL2
    B_IDL2 = B_P1_IDL2 + B_P2_IDL2

    # Magnitude and Phase for IDL2
    Magnitude_IDL2 = math.sqrt(A_IDL2**2 + B_IDL2**2)
    Phase_IDL2_rad = math.atan2(B_IDL2, A_IDL2)
    Phase_IDL2_deg = math.degrees(Phase_IDL2_rad)

    # --- Calculate IDL3 components (A_IDL3, B_IDL3) ---
    # P1_IDL3 contributions
    A_P1_IDL3 = (-1/3) * A_IL1W1 - (1/3) * A_IL2W1 + (2/3) * A_IL3W1
    B_P1_IDL3 = (-1/3) * B_IL1W1 - (1/3) * B_IL2W1 + (2/3) * B_IL3W1

    # P2_IDL3 contributions
    # From the matrix: IDL3_P2 = (k/sqrt3) * (IL2_W2 - IL3_W2)
    A_P2_IDL3 = (k / sqrt3) * (A_IL2W2 - A_IL3W2)
    B_P2_IDL3 = (k / sqrt3) * (B_IL2W2 - B_IL3W2)

    # Total IDL3 A and B components
    A_IDL3 = A_P1_IDL3 + A_P2_IDL3
    B_IDL3 = B_P1_IDL3 + B_P2_IDL3

    # Magnitude and Phase for IDL3
    Magnitude_IDL3 = math.sqrt(A_IDL3**2 + B_IDL3**2)
    Phase_IDL3_rad = math.atan2(B_IDL3, A_IDL3)
    Phase_IDL3_deg = math.degrees(Phase_IDL3_rad)

    return {
        'IDL1': {'magnitude': Magnitude_IDL1, 'phase_rad': Phase_IDL1_rad, 'phase_deg': Phase_IDL1_deg},
        'IDL2': {'magnitude': Magnitude_IDL2, 'phase_rad': Phase_IDL2_rad, 'phase_deg': Phase_IDL2_deg},
        'IDL3': {'magnitude': Magnitude_IDL3, 'phase_rad': Phase_IDL3_rad, 'phase_deg': Phase_IDL3_deg}
    }

# Given input data
input_data = {
    'il1_w1': (0.964, -24.75),
    'il2_w1': (0.964, -144.75),
    'il3_w1': (0.964, 95.25),
    'il1_w2': (0.757, -69.74),
    'il2_w2': (0.757, -189.74),
    'il3_w2': (0.757, 50.26),
    'urw1': 1.0,
    'urw2': 1.0
}

# Calculate IDL vectors
idl_results = calculate_idl_vectors(input_data)

# Print the results
for idl_key, values in idl_results.items():
    print(f"{idl_key}:")
    print(f"  Magnitude: {values['magnitude']:.4f}")
    print(f"  Phase (radians): {values['phase_rad']:.4f}")
    print(f"  Phase (degrees): {values['phase_deg']:.4f}")
    print("-" * 30)