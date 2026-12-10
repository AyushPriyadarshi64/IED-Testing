import pyshark
import argparse
import struct
import sys
import socket
import csv
import os
import time
import matplotlib.pyplot as plt
from collections import defaultdict

CHANNEL_ORDER = ['I_A', 'I_B', 'I_C', 'I_G', 'V_A', 'V_B', 'V_C', 'V_G']
VAL_LEN = 4     # 4 bytes per sample value (signed int32)
QUAL_LEN = 4    # 4 bytes per quality (uint32)
SV_ETHER_TYPE = 0x88BA

def parse_pcap(path):
    packets = []
    with open(path, 'rb') as f:
        global_hdr = f.read(24)
        magic = global_hdr[:4]
        fmt = '<IIII' if magic==b'\xd4\xc3\xb2\xa1' else '>IIII'
        while True:
            hdr = f.read(16)
            if len(hdr)<16: break
            ts_sec, ts_usec, incl, _ = struct.unpack(fmt, hdr)
            pkt = f.read(incl)
            if len(pkt)<incl: break
            ts = ts_sec + ts_usec/1_000_000
            packets.append(pkt)
    return packets

def write_pcap(path, packet_list):
    global_hdr = struct.pack(
        '<IHHIIII',
        0xa1b2c3d4,  # Magic number (little endian)
        2,           # Major version
        4,           # Minor version
        0,           # GMT to local (0)
        0,           # Accuracy of timestamps
        65535,       # Snaplen (capture length)
        1            # DLT_EN10MB (Ethernet)
    )
    with open(path, 'wb') as f:
        f.write(global_hdr)
        for pkt in packet_list:
            # Use current time for timestamp
            ts = time.time()
            ts_sec = int(ts)
            ts_usec = int((ts - ts_sec) * 1_000_000)
            incl_len = len(pkt)
            orig_len = incl_len
            # PCAP packet header (little-endian)
            pkt_hdr = struct.pack('<IIII', ts_sec, ts_usec, incl_len, orig_len)
            f.write(pkt_hdr)
            f.write(pkt)

def is_sv_frame(frame):
    if len(frame) < 14:
        return False

    offset = 12
    while True:
        if offset + 2 > len(frame):
            return False
        ether_type = struct.unpack('!H', frame[offset:offset+2])[0]
        # VLAN tag? skip 4 bytes
        if ether_type == 0x8100:
            offset += 4
            continue
        # HSR tag? skip 8 bytes
        if ether_type == 0x892F:
            offset += 8
            continue
        break

    return ether_type == SV_ETHER_TYPE

def parse_sv_packet(frame, ct=1.0, vt=1.0):
    """
    Parse one raw Ethernet frame (bytes) for SV ASDUs.
    Returns a list of dicts, each containing:
      {
        'svID': str,
        'smpCnt': int,
        'confRev': int,
        'values': { channel_name: [float, ...], ... },
        'qualities': { channel_name: [int, ...], ... }
      }
    The float values are scaled by dividing by ct (if I_) or vt (if V_).
    """
    results = []
    offset = 12  # After dest MAC (6) + src MAC (6)

    # Skip VLAN (0x8100) or HSR (0x892F)
    while True:
        if offset + 2 > len(frame):
            return results
        ether_type = struct.unpack('!H', frame[offset:offset+2])[0]
        if ether_type == 0x8100:
            offset += 4
            continue
        if ether_type == 0x892F:
            offset += 8
            continue
        break

    if ether_type != SV_ETHER_TYPE or (offset + 10) > len(frame):
        return results

    # Move past: EtherType(2) + APPID(2) + Length(2) + Reserved1(2) + Reserved2(2)
    offset += 2 + 8
    apdu = frame[offset:]
    idx = 0

    # SavPDU tag = 0x60
    if idx >= len(apdu) or (apdu[idx] & 0xF0) != 0x60:
        return results
    idx += 1

    # SavPDU length (BER)
    length = apdu[idx]
    idx += 1
    if length & 0x80:
        num_bytes = length & 0x7F
        length = int.from_bytes(apdu[idx:idx+num_bytes], 'big')
        idx += num_bytes

    pdu_end = idx + length
    if pdu_end > len(apdu):
        return results

    # noASDU (tag 0x80)
    if idx >= pdu_end or (apdu[idx] & 0xF0) != 0x80:
        return results
    idx += 1
    len_no_asdu = apdu[idx]
    idx += 1
    no_asdu = int.from_bytes(apdu[idx:idx+len_no_asdu], 'big')
    idx += len_no_asdu

    # Sequence of ASDUs (tag 0xA2)
    if idx >= pdu_end or apdu[idx] != 0xA2:
        return results
    idx += 1

    seq_len = apdu[idx]
    idx += 1
    if seq_len & 0x80:
        num_bytes = seq_len & 0x7F
        seq_len = int.from_bytes(apdu[idx:idx+num_bytes], 'big')
        idx += num_bytes

    # Process each ASDU
    for _ in range(no_asdu):
        asdu = {
            'svID': None,
            'smpCnt': None,
            'confRev': None,
            'values': defaultdict(list),
            'qualities': defaultdict(list)
        }
        # ASDU container tag (0x30)
        if idx >= pdu_end or apdu[idx] != 0x30:
            break
        idx += 1

        # ASDU length (BER)
        asdu_len = apdu[idx]
        idx += 1
        if asdu_len & 0x80:
            num_bytes = asdu_len & 0x7F
            asdu_len = int.from_bytes(apdu[idx:idx+num_bytes], 'big')
            idx += num_bytes

        asdu_end = idx + asdu_len

        # Parse fields inside this ASDU
        while idx < asdu_end:
            tag = apdu[idx]
            idx += 1

            # svID (tag 0x80)
            if tag == 0x80:
                len_svid = apdu[idx]
                idx += 1
                asdu['svID'] = apdu[idx:idx+len_svid].decode('ascii', errors='ignore')
                idx += len_svid

            # smpCnt (tag 0x82)
            elif tag == 0x82:
                len_cnt = apdu[idx]
                idx += 1
                asdu['smpCnt'] = int.from_bytes(apdu[idx:idx+len_cnt], 'big')
                idx += len_cnt

            # confRev (tag 0x83)
            elif tag == 0x83:
                len_rev = apdu[idx]
                idx += 1
                asdu['confRev'] = int.from_bytes(apdu[idx:idx+len_rev], 'big')
                idx += len_rev

            # PhsMeas1 (samples, tag 0x87)
            elif tag == 0x87:
                len_samples = apdu[idx]
                idx += 1
                if len_samples & 0x80:
                    num_bytes = len_samples & 0x7F
                    len_samples = int.from_bytes(apdu[idx:idx+num_bytes], 'big')
                    idx += num_bytes

                sample_bytes = apdu[idx:idx+len_samples]
                idx += len_samples

                num_channels = len(CHANNEL_ORDER)
                bytes_per_sample = num_channels * (VAL_LEN + QUAL_LEN)
                if len(sample_bytes) % bytes_per_sample != 0:
                    break  # malformed block

                num_samples = len(sample_bytes) // bytes_per_sample
                for s_i in range(num_samples):
                    base = s_i * bytes_per_sample
                    for ch_i, ch_name in enumerate(CHANNEL_ORDER):
                        val_start = base + ch_i * (VAL_LEN + QUAL_LEN)
                        val_bytes = sample_bytes[val_start:val_start+VAL_LEN]
                        raw_value = int.from_bytes(val_bytes, 'big', signed=True)
                        if ch_name.startswith('I_'):
                            scaled_value = raw_value / ct
                        else:
                            scaled_value = raw_value / vt
                        qual_start = val_start + VAL_LEN
                        qual_bytes = sample_bytes[qual_start:qual_start+QUAL_LEN]
                        quality = int.from_bytes(qual_bytes, 'big')

                        asdu['values'][ch_name].append(scaled_value)
                        asdu['qualities'][ch_name].append(quality)

            else:
                # Skip unknown tag
                len_skip = apdu[idx]
                idx += 1
                if len_skip & 0x80:
                    nb = len_skip & 0x7F
                    len_skip = int.from_bytes(apdu[idx:idx+nb], 'big')
                    idx += nb
                idx += len_skip

        results.append(asdu)

    return results

def cmd_view(args):
    """
    Summarize SV frames in the PCAP. For each frame, print how many ASDUs it contains,
    and for each ASDU, print svID and smpCnt.
    """
    packets = parse_pcap(args.file)
    for i, frame in enumerate(packets):
        if not is_sv_frame(frame):
            continue
        asdus = parse_sv_packet(frame, ct=args.ct, vt=args.vt)
        print(f"Packet {i}: {len(asdus)} ASDU(s)")
        for j, asdu in enumerate(asdus):
            print(f"  ASDU {j}: svID={asdu.get('svID')} smpCnt={asdu.get('smpCnt')}")

def cmd_plot(args):
    if plt is None:
        print("Error: matplotlib not installed; cannot plot.", file=sys.stderr)
        return

    packets = parse_pcap(args.file)
    freq = 4800.0

    # Group packets by source MAC address
    from collections import defaultdict
    src_groups = defaultdict(list)
    for frame in packets:
        if not is_sv_frame(frame):
            continue
        src_mac = frame[6:12].hex(':')  # Extract source MAC as string
        src_groups[src_mac].append(frame)

    for src_mac, frames in src_groups.items():
        all_values = {ch: [] for ch in CHANNEL_ORDER}
        smpCnts = []
        for frame in frames:
            asdus = parse_sv_packet(frame, ct=args.ct, vt=args.vt)
            for asdu in asdus:
                vals = asdu['values']
                if not vals or not vals[CHANNEL_ORDER[0]]:
                    continue
                n = len(vals[CHANNEL_ORDER[0]])
                for ch in CHANNEL_ORDER:
                    all_values[ch].extend(vals[ch])
                smpCnts.extend([asdu['smpCnt'] + i for i in range(n)])

        num_points = len(all_values[CHANNEL_ORDER[0]])
        if num_points == 0:
            print(f"No SV samples found for source {src_mac}; nothing to plot.")
            continue

        # Determine time axis
        if len(smpCnts) != num_points or len(set(smpCnts)) <= 1:
            print(f"Warning: Unable to derive real timestamps for {src_mac}; using index-based timing.")
            time_axis = [i / freq for i in range(num_points)]
        else:
            time_axis = [(cnt - smpCnts[0]) / freq for cnt in smpCnts]

        fig, axs = plt.subplots(4, 2, figsize=(14, 10), sharex=True)
        fig.suptitle(f"IEC 61850-9-2 SV Waveforms (Source: {src_mac})")

        max_points = 100000
        for idx, ch in enumerate(CHANNEL_ORDER):
            row = idx // 2
            col = idx % 2
            ax = axs[row][col]
            y_vals = all_values[ch]
            x_vals = time_axis[:len(y_vals)]

            if not y_vals:
                ax.set_title(f"{ch} (no data)")
                continue

            max_abs = max(abs(v) for v in y_vals)
            ax.set_ylim(-1.2 * max_abs, 1.2 * max_abs)
            if len(y_vals) > max_points:
                step = len(y_vals) // max_points
                ax.plot(x_vals[::step], y_vals[::step], 'b-', linewidth=0.5)
            else:
                ax.plot(x_vals, y_vals, 'b-', linewidth=0.5)

            ax.set_title(ch)
            if row == 3:
                ax.set_xlabel("Time (s)")
            if col == 0:
                ax.set_ylabel("Value")
            ax.grid(True)

        plt.tight_layout(rect=[0, 0, 1, 0.95])
        fname = f"waveforms_{src_mac.replace(':','')}.png"
        plt.savefig(fname, dpi=100, bbox_inches="tight")
        plt.close()
        print(f"Plot saved to '{fname}'.")

def cmd_zoom(args):
    """
    Zoom into the first cycle of each channel waveform for each source MAC.
    Saves figures to 'zoomed_waveforms_<src>.png' and records the plotted data.
    Also performs least squares and FFT-based curve fitting for I_A, I_B, I_C.
    """
    if plt is None:
        print("Error: matplotlib not installed; cannot zoom-plot.", file=sys.stderr)
        return

    import numpy as np

    packets = parse_pcap(args.file)
    freq = 4000.0
    system_freq = args.freq   # 50 or 60 Hz
    samples_per_cycle = int(freq / system_freq)
    num_cycles = 3
    samples_to_plot = samples_per_cycle * num_cycles

    all_values = {ch: [] for ch in CHANNEL_ORDER}
    for frame in packets:
        if not is_sv_frame(frame):
            continue
        asdus = parse_sv_packet(frame, ct=args.ct, vt=args.vt)
        for asdu in asdus:
            vals = asdu['values']
            if not vals or not vals[CHANNEL_ORDER[0]]:
                continue
            for ch in CHANNEL_ORDER:
                all_values[ch].extend(vals[ch])

    # Store the samples that will be plotted (useful for curve fitting later)
    stored_samples = {
        ch: all_values[ch][:samples_to_plot] for ch in CHANNEL_ORDER
    }

    plt.figure(figsize=(12, 8))
    for idx, ch in enumerate(CHANNEL_ORDER):
        y = stored_samples[ch]
        x = [i / freq for i in range(len(y))]
        plt.subplot(4, 2, idx + 1)
        plt.plot(x, y, 'b-', marker='o', markersize=3)
        plt.title(f"{ch} ({num_cycles} Cycles)")
        plt.grid(True)
        plt.xlim(0, num_cycles / system_freq)

    plt.tight_layout()
    fname = f"zoomed_waveforms_{num_cycles}_cycles.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Zoomed plot for {num_cycles} cycles saved to '{fname}'.")

    def fit_least_squares(x, y, omega):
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
        r2 = 1 - ss_res / ss_tot
        return A, phi, omega, y_fit, r2, D

    def fit_fft(x, y, fs):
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
        r2 = 1 - ss_res / ss_tot  # R-squared
        
        rmse = np.sqrt(np.mean((y - y_fit)**2))  # Root Mean Square Error
        mae = np.mean(np.abs(y - y_fit))  # Mean Absolute Error
        
        return A, phi, omega, y_fit, r2, rmse, mae, dc_offset

    # Create a combined figure for all I_A, I_B, I_C fitting results
    current_channels = ['I_A', 'I_B', 'I_C']
    available_channels = [ch for ch in current_channels if ch in stored_samples]
    
    if available_channels:
        fig, axes = plt.subplots(len(available_channels), 1, figsize=(12, 4 * len(available_channels)))
        if len(available_channels) == 1:
            axes = [axes]  # Make it iterable for single subplot
        
        fig.suptitle('Sinusoidal Curve Fitting for Current Channels (I_A, I_B, I_C)', fontsize=16)
        
        results = {}
        
        for i, ch in enumerate(available_channels):
            y = stored_samples[ch]
            x = [i / freq for i in range(len(y))]

            # Least Squares
            omega = 2 * np.pi * system_freq
            A_lsq, phi_lsq, _, y_lsq, r2_ls, dc_lsq = fit_least_squares(x, y, omega)
            
            # FFT
            A_fft, phi_fft, omega_fft, y_fft, r2_fft, rmse_fft, mae_fft, dc_fft = fit_fft(x, y, freq)
            
            # Store results
            results[ch] = {
                'least_squares': {
                    'amplitude': A_lsq,
                    'phase': phi_lsq,
                    'frequency': omega / (2 * np.pi),
                    'dc_offset': dc_lsq,
                    'r_squared': r2_ls,
                    'fitted_curve': y_lsq
                },
                'fft': {
                    'amplitude': A_fft,
                    'phase': phi_fft,
                    'frequency': omega_fft / (2 * np.pi),
                    'dc_offset': dc_fft,
                    'r_squared': r2_fft,
                    'rmse': rmse_fft,
                    'mae': mae_fft,
                    'fitted_curve': y_fft
                }
            }
            
            # Plot results without blue dots (scatter plot commented out)
            ax = axes[i]
            ax.plot(x, y, 'b-', label='Original Data', alpha=0.7, linewidth=1)
            # ax.scatter(x, y, c='blue', s=30, alpha=0.8, zorder=5, edgecolors='darkblue', linewidth=0.5)
            ax.plot(x, y_lsq, 'r--', label=f'Least Squares (R²={r2_ls:.3f})', linewidth=2)
            ax.plot(x, y_fft, 'g:', label=f'FFT (R²={r2_fft:.3f})', linewidth=2)
            
            # Add text annotations with fitting parameters
            ls_text = f'LS: A={A_lsq:.1f}, ω={omega:.2f}, φ={phi_lsq:.2f}'
            fft_text = f'FFT: A={A_fft:.1f}, ω={omega_fft:.2f}, φ={phi_fft:.2f}'
            param_text = f'{ls_text}\n{fft_text}'
            
            # Position text box in upper right corner
            ax.text(0.98, 0.98, param_text, transform=ax.transAxes, 
                   verticalalignment='top', horizontalalignment='right',
                   bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8),
                   fontsize=9, fontfamily='monospace')
            
            # ax.set_title(f'{ch} - Sinusoidal Curve Fitting')
            ax.set_xlabel('Time (s)')
            ax.set_ylabel('Amplitude')
            ax.legend(loc='upper left')
            ax.grid(True, alpha=0.3)

            # Print comparison
            print(f"\n{ch} Fitting Results:")
            print(f"  Least Squares: A={A_lsq:.2f}, φ={phi_lsq:.2f}, DC={dc_lsq:.2f}, R²={r2_ls:.4f}")
            print(f"  FFT:          A={A_fft:.2f}, φ={phi_fft:.2f}, DC={dc_fft:.2f}, R²={r2_fft:.4f}")
            print(f"  RMSE - LS: {np.sqrt(np.mean((y - y_lsq)**2)):.1f}, FFT: {rmse_fft:.1f}")
            print(f"  MAE  - LS: {np.mean(np.abs(y - y_lsq)):.1f}, FFT: {mae_fft:.1f}")

        plt.tight_layout()
        
        # Save the combined plot
        combined_fname = "combined_sinusoidal_fits_current_channels.png"
        plt.savefig(combined_fname, dpi=150, bbox_inches='tight')
        print(f"\nCombined sinusoidal fitting plot saved as: {combined_fname}")
        
        plt.show()
    else:
        print("No current channels (I_A, I_B, I_C) found in stored samples.")

    print(stored_samples)
    return stored_samples


def cmd_send(args):
    """
    Read all frames from the input PCAP and:
      1) Send any SV frame (EtherType 0x88BA) out on the given interface.
      2) Write all sent SV frames to an output PCAP (if --out-pcap is specified).
      3) Log header fields of each sent SV packet to a CSV (if --log is specified).
    """
    packets = parse_pcap(args.file)
    try:
        sock = socket.socket(socket.AF_PACKET, socket.SOCK_RAW)
        sock.bind((args.interface, 0))
    except PermissionError:
        print("Error: Root privileges required for raw socket access.", file=sys.stderr)
        return
    except Exception as e:
        print(f"Error: Could not open raw socket on interface '{args.interface}': {e}", file=sys.stderr)
        return

    # Prepare output PCAP list and CSV log if needed
    sent_sv_packets = []
    log_writer = None
    if args.log:
        log_fh = open(args.log, 'w', newline='')
        log_writer = csv.writer(log_fh)
        # Write header
        log_writer.writerow([
            "timestamp", "src_mac", "dst_mac", "vlan_id", "ether_type",
            "APPID", "confRev", "svID", "smpCnt"
        ])

    count = 0
    for frame in packets:
        if not is_sv_frame(frame):
            continue

        # Optionally log header fields before sending
        if log_writer:
            # Extract MACs
            dst_mac = ':'.join(f"{b:02x}" for b in frame[0:6])
            src_mac = ':'.join(f"{b:02x}" for b in frame[6:12])
            # Check VLAN
            vlan_id = None
            offset = 12
            while True:
                if offset + 2 > len(frame):
                    break
                et = struct.unpack('!H', frame[offset:offset+2])[0]
                if et == 0x8100:
                    tci = struct.unpack('!H', frame[offset+2:offset+4])[0]
                    vlan_id = tci & 0x0FFF
                    offset += 4
                    continue
                if et == 0x892F:
                    offset += 8
                    continue
                break
            # EtherType
            ether_type = struct.unpack('!H', frame[offset:offset+2])[0]
            # APPID + SV fields
            # Move to APDU: EtherType(2) + APPID(2) + Length(2) + Res1(2) + Res2(2)
            apdu_offset = offset + 2 + 8
            apdu = frame[apdu_offset:]
            # Parse minimal: skip SavPDU tag+len, noASDU tag/len, sequence tag/len, ASDU tag/len
            idx = 0
            # SavPDU tag = 0x60
            if idx < len(apdu) and (apdu[idx] & 0xF0) == 0x60:
                idx += 1
                # Skip length bytes
                length = apdu[idx]; idx += 1
                if length & 0x80:
                    nb = length & 0x7F
                    idx += nb
            # noASDU (0x80)
            if idx < len(apdu) and (apdu[idx] & 0xF0) == 0x80:
                idx += 1
                len_no_asdu = apdu[idx]; idx += 1
                idx += len_no_asdu
            # Sequence of ASDUs (0xA2)
            if idx < len(apdu) and apdu[idx] == 0xA2:
                idx += 1
                seq_len = apdu[idx]; idx += 1
                if seq_len & 0x80:
                    nb = seq_len & 0x7F
                    seq_len = int.from_bytes(apdu[idx:idx+nb], 'big')
                    idx += nb
            # ASDU container (0x30)
            if idx < len(apdu) and apdu[idx] == 0x30:
                idx += 1
                asdu_len = apdu[idx]; idx += 1
                if asdu_len & 0x80:
                    nb = asdu_len & 0x7F
                    asdu_len = int.from_bytes(apdu[idx:idx+nb], 'big')
                    idx += nb
                # Now inside ASDU: look for svID (0x80), smpCnt (0x82), confRev (0x83)
                svID_val = None
                smpCnt_val = None
                confRev_val = None
                end_asdu = idx + asdu_len
                while idx < end_asdu:
                    t = apdu[idx]; idx += 1
                    # svID
                    if t == 0x80:
                        l = apdu[idx]; idx += 1
                        svID_val = apdu[idx:idx+l].decode('ascii', errors='ignore')
                        idx += l
                    # smpCnt
                    elif t == 0x82:
                        l = apdu[idx]; idx += 1
                        smpCnt_val = int.from_bytes(apdu[idx:idx+l], 'big')
                        idx += l
                    # confRev
                    elif t == 0x83:
                        l = apdu[idx]; idx += 1
                        confRev_val = int.from_bytes(apdu[idx:idx+l], 'big')
                        idx += l
                    # PhsMeas1 or others: skip
                    else:
                        skip_len = apdu[idx]; idx += 1
                        if skip_len & 0x80:
                            nb = skip_len & 0x7F
                            skip_len = int.from_bytes(apdu[idx:idx+nb], 'big')
                            idx += nb
                        idx += skip_len
                timestamp = time.time()
                log_writer.writerow([
                    f"{timestamp:.6f}", src_mac, dst_mac, vlan_id, f"0x{ether_type:04x}",
                    sv_ether_appid(frame, offset), confRev_val, svID_val, smpCnt_val
                ])

        # Actually send the frame
        try:
            sock.send(frame)
            count += 1
        except Exception as e:
            print(f"Error sending packet: {e}", file=sys.stderr)
            continue

        if args.out_pcap:
            sent_sv_packets.append(frame)

        if args.verbose:
            print(f"Sent SV packet #{count}")

    sock.close()
    if args.out_pcap and sent_sv_packets:
        write_pcap(args.out_pcap, sent_sv_packets)
        print(f"Sent SV packets written to: {args.out_pcap}")
    if log_writer:
        log_fh.close()
        print(f"SV header log written to: {args.log}")

    print(f"Total SV packets sent: {count}")


def sv_ether_appid(frame, offset):
    appid_bytes = frame[offset+2 : offset+4]
    return f"0x{int.from_bytes(appid_bytes, 'big'):04x}"

def cmd_modify(args):
    packets = parse_pcap(args.file)
    modified_packets = []

    for frame in packets:
        # parse_pcap likely returns tuples like (ts_sec, ts_usec, raw_bytes)
        try:
            *hdr, raw = frame
        except Exception:
            # if parse_pcap returns just raw bytes
            raw = frame
            hdr = []

        # leave non-SV frames unchanged (only raw bytes)
        if not is_sv_frame(raw):
            modified_packets.append(raw)
            continue

        pkt = bytearray(raw)

        # 1) Ethernet header
        if args.dst_mac:
            try:
                pkt[0:6] = bytes.fromhex(args.dst_mac.replace(':', ''))
            except Exception:
                print("Warning: invalid --dst-mac; skipping.", file=sys.stderr)
        if args.src_mac:
            try:
                pkt[6:12] = bytes.fromhex(args.src_mac.replace(':', ''))
            except Exception:
                print("Warning: invalid --src-mac; skipping.", file=sys.stderr)

        # 2) VLAN tag
        if args.vlan is not None:
            offset = 12
            found = False
            while offset+2 <= len(pkt):
                eth = struct.unpack('!H', pkt[offset:offset+2])[0]
                if eth == 0x8100:
                    old_tci = struct.unpack('!H', pkt[offset+2:offset+4])[0]
                    prio = (old_tci >> 13) & 0x07
                    new_tci = (prio << 13) | (args.vlan & 0x0FFF)
                    pkt[offset+2:offset+4] = struct.pack('!H', new_tci)
                    found = True
                    break
                if eth == 0x892F:
                    offset += 8
                    continue
                break
            if not found:
                et = pkt[12:14]
                rest = pkt[14:]
                hdr_bytes = struct.pack('!HH', 0x8100, (4<<13)|(args.vlan & 0x0FFF))
                pkt = pkt[:12] + hdr_bytes + et + rest

        # 3) Skip VLAN/Q-in-Q to reach SV EtherType
        offset = 12
        while offset+2 <= len(pkt):
            eth = struct.unpack('!H', pkt[offset:offset+2])[0]
            if eth == 0x8100:
                offset += 4; continue
            if eth == 0x892F:
                offset += 8; continue
            break
        if offset+10 > len(pkt):
            modified_packets.append(bytes(pkt))
            continue

        # SV APDU start
        apdu_offset = offset + 2 + 8
        apdu = pkt[apdu_offset:]
        idx = 0

        # skip SavPDU tag/length
        if idx>=len(apdu) or (apdu[idx]&0xF0)!=0x60:
            modified_packets.append(bytes(pkt)); continue
        idx+=1; sl=apdu[idx]; idx+=1
        if sl&0x80:
            nb=sl&0x7F; sl=int.from_bytes(apdu[idx:idx+nb],'big'); idx+=nb

        # skip noASDU tag/len + content
        if idx>=len(apdu) or (apdu[idx]&0xF0)!=0x80:
            modified_packets.append(bytes(pkt)); continue
        no_len = apdu[idx+1]
        idx += 2 + no_len

        # skip sequence tag/len
        if idx>=len(apdu) or apdu[idx]!=0xA2:
            modified_packets.append(bytes(pkt)); continue
        idx+=1; ql=apdu[idx]; idx+=1
        if ql&0x80:
            nb=ql&0x7F; ql=int.from_bytes(apdu[idx:idx+nb],'big'); idx+=nb

        # skip ASDU container tag/len
        if idx>=len(apdu) or apdu[idx]!=0x30:
            modified_packets.append(bytes(pkt)); continue
        idx+=1; al=apdu[idx]; idx+=1
        if al&0x80:
            nb=al&0x7F; al=int.from_bytes(apdu[idx:idx+nb],'big'); idx+=nb
        asdu_start=idx; asdu_end=asdu_start+al

        # parse tags
        cursor=asdu_start
        while cursor<asdu_end:
            tag=apdu[cursor]; cursor+=1
            lb=apdu[cursor]; cursor+=1
            dlen=lb
            if lb&0x80:
                nb=lb&0x7F
                dlen=int.from_bytes(apdu[cursor:cursor+nb],'big')
                cursor+=nb
            pos=cursor

            if tag==0x87 and args.modify_currents:
                for i in range(0, dlen//2, 8):
                    vb=apdu[pos+i:pos+i+4]
                    v=int.from_bytes(vb,'big',signed=True)+1
                    pkt[apdu_offset+pos+i:apdu_offset+pos+i+4]=v.to_bytes(4,'big',signed=True)
            cursor=pos+dlen

        # collect modified raw bytes
        modified_packets.append(bytes(pkt))

    # write out modified byte list
    write_pcap(args.output, modified_packets)
    print(f"Modified PCAP saved to: {args.output}")


def parse_goose_pcap(path):
    if pyshark is None:
        raise RuntimeError("pyshark required")

    cap = pyshark.FileCapture(path, display_filter='goose')
    times, bools = [], []
    for pkt in cap:
        ts = float(pkt.sniff_timestamp)
        times.append(ts)
        bvals = []
        if hasattr(pkt.goose, 'boolean'):
            v = pkt.goose.boolean
            if not isinstance(v, list):
                v = [v]
            bvals = [1 if x == 'True' else 0 for x in v]

        bools.append(bvals)

    cap.close()
    return times, bools


def cmd_plot_aligned(args):
    svm = parse_pcap(args.svm)
    analog_times, analog_data = [], defaultdict(list)
    for ts, frame in svm:
        if not is_sv_frame(frame): continue
        for asdu in parse_sv_packet(frame, args.ct, args.vt):
            n = len(asdu['values'][CHANNEL_ORDER[0]])
            for i in range(n):
                analog_times.append(ts + i/args.freq)
                for ch in CHANNEL_ORDER:
                    analog_data[ch].append(asdu['values'][ch][i])

    # --- load & parse GOOSE Booleans only ---
    g_times, g_bools = parse_goose_pcap(args.goose)

    # --- align to common t0 ---
    t0 = min(min(analog_times), min(g_times))
    analog_rel = [t-t0 for t in analog_times]
    goose_rel  = [t-t0 for t in g_times]

    # total subplots = #analog + #boolean channels
    n_analog = len(CHANNEL_ORDER)
    n_bool   = max(len(b) for b in g_bools) if g_bools else 0
    total    = n_analog + n_bool

    fig, axs = plt.subplots(total, 1,
                             figsize=(12, 2*total),
                             sharex=True)

    # 1) analog waveforms
    for i, ch in enumerate(CHANNEL_ORDER):
        ax = axs[i]
        ax.plot(analog_rel, analog_data[ch], linewidth=0.7)
        ax.set_ylabel(ch)
        ax.grid(True)

    # 2) boolean GOOSE outputs
    for j in range(n_bool):
        ax = axs[n_analog + j]
        vals = [(b[j] if j < len(b) else 0) for b in g_bools]
        ax.step(goose_rel, vals, where='post')
        ax.set_ylabel(f'GOOSE Bool {j+1}')
        ax.set_ylim(-0.1, 1.1)
        ax.grid(True)

    axs[-1].set_xlabel('Time (s)')
    plt.tight_layout()
    plt.savefig(args.out)
    print(f"Aligned plot saved to {args.out}")


def main():
    parser = argparse.ArgumentParser(
        description="IEC 61850 Sampled Values (SV) Packet Tool\n\n"
                    "Commands:\n"
                    "  view    : Summarize SV frames (svID, smpCnt) in a PCAP\n"
                    "  plot    : Plot all channel waveforms from a PCAP\n"
                    "  zoom    : Zoom into one cycle of waveforms\n"
                    "  send    : Replay SV frames over a network interface (and optionally log/write keys)\n"
                    "  modify  : Modify SV frame fields (MACs, VLAN, svID, smpCnt, confRev) in a PCAP\n"
                    "  create  : Build new SV frames from scratch (single-sample) and optionally send/write them\n"
    )
    parser.add_argument(
        "--ct", type=float, default=1.0,
        help="Current transformer (CT) scaling factor (default 1.0)"
    )
    parser.add_argument(
        "--vt", type=float, default=1.0,
        help="Voltage transformer (VT) scaling factor (default 1.0)"
    )

    subparsers = parser.add_subparsers(dest="cmd", required=True, help="Sub-command to run")

    # ---- view subcommand ----
    sp_view = subparsers.add_parser("view", help="View SV packet summary (svID, smpCnt)")
    sp_view.add_argument(
        "-f", "--file", required=True, help="Input PCAP file containing SV frames"
    )
    sp_view.set_defaults(func=cmd_view)

    # ---- plot subcommand ----
    sp_plot = subparsers.add_parser("plot", help="Plot full waveforms from SV PCAP")
    sp_plot.add_argument(
        "-f", "--file", required=True, help="Input PCAP file containing SV frames"
    )
    sp_plot.set_defaults(func=cmd_plot)

    # ---- zoom subcommand ----
    sp_zoom = subparsers.add_parser("zoom", help="Zoom into first cycle of SV waveforms")
    sp_zoom.add_argument(
        "-f", "--file", required=True, help="Input PCAP file containing SV frames"
    )
    sp_zoom.add_argument(
        "--freq", type=float, default=60.0,
        help="System frequency in Hz (50 or 60) for one-cycle zoom (default 60)"
    )
    sp_zoom.set_defaults(func=cmd_zoom)

    # ---- send subcommand ----
    sp_send = subparsers.add_parser("send", help="Send SV frames over network; optionally log/write PCAP")
    sp_send.add_argument(
        "-f", "--file", required=True, help="Input PCAP file containing SV frames"
    )
    sp_send.add_argument(
        "-i", "--interface", required=True, help="Network interface to send out SV frames (e.g. eth0)"
    )
    sp_send.add_argument(
        "-v", "--verbose", action="store_true", help="Print a count for each sent packet"
    )
    sp_send.add_argument(
        "--out-pcap", help="(Optional) Output PCAP file to write sent SV frames"
    )
    sp_send.add_argument(
        "--log", help="(Optional) CSV file to log header fields of sent SV frames"
    )
    sp_send.set_defaults(func=cmd_send)

    # ---- modify subcommand ----
    sp_mod = subparsers.add_parser("modify", help="Modify SV frames (MACs, VLAN, svID, smpCnt, confRev)")
    sp_mod.add_argument(
        "-f", "--file", required=True, help="Input PCAP file containing SV frames"
    )
    sp_mod.add_argument(
        "-o", "--output", required=True, help="Output PCAP filename for modified frames"
    )
    sp_mod.add_argument(
        "--src-mac", help="New source MAC address (format XX:XX:XX:XX:XX:XX)"
    )
    sp_mod.add_argument(
        "--dst-mac", help="New destination MAC address (format XX:XX:XX:XX:XX:XX)"
    )
    sp_mod.add_argument(
        "--vlan", type=int, help="Change VLAN ID (0..4095). Inserts VLAN tag if none present."
    )
    sp_mod.add_argument(
        "--svid", help="New svID (must match length of existing svID field)"
    )
    sp_mod.add_argument(
        "--smpCnt", type=int, help="New sample counter (replaces existing smpCnt)"
    )
    sp_mod.add_argument(
        "--confRev", type=int, help="New configuration revision (replaces existing confRev)"
    )
    sp_mod.add_argument(
        "--modify_currents", action="store_true",
        help="Increment all sample values (4 currents) by 1"
    )
    sp_mod.set_defaults(func=cmd_modify)
    args = parser.parse_args()
    args.func(args)
    # p = argparse.ArgumentParser()
    # sp = p.add_subparsers(dest='cmd')
    # sp.required = True

    # # Combined plot command
    # pa = sp.add_parser('plot-aligned', help='Plot SVM + GOOSE aligned')
    # pa.add_argument('--svm',   required=True, help='SVM PCAP file')
    # pa.add_argument('--goose', required=True, help='GOOSE PCAP file')
    # pa.add_argument('--freq',  type=float, default=4800.0, help='SVM sampling rate')
    # pa.add_argument('--ct',    type=float, default=1.0,    help='Current transformer ratio')
    # pa.add_argument('--vt',    type=float, default=1.0,    help='Voltage transformer ratio')
    # pa.add_argument('--out',   default='aligned.png',      help='Output image file')

    # args = p.parse_args()
    # if args.cmd == 'plot-aligned':
    #     cmd_plot_aligned(args)

if __name__ == '__main__':
    main()