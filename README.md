# IED Testing

Code and notes from my research internship at IISc (May–July 2025), advised by
[Prof. Deepak D'Souza](https://www.csa.iisc.ac.in/~deepakd/), on testing
**Intelligent Electronic Devices (IEDs)**. IEDs are protection relays in electrical substations.
They receive measurements as IEC 61850-9-2 **Sampled Values (SV)** over Ethernet and signal
events with **GOOSE** messages.

The work had two parts:

- **Tools for SV traffic:** read, plot, replay and modify captured SV packets.
- **Testing transformer differential protection:** generate test currents and find the point at
  which the relay trips.

## Contents

| Path | What it is |
|---|---|
| `code/sv_tool.py` | Command-line tool for SV packet captures (PCAP), with the sub-commands `view`, `plot`, `zoom`, `send` and `modify`. |
| `code/datafitter.py` | Fits sinusoids to three-phase signals by least squares and by FFT. Reports amplitude, phase, frequency, DC offset, R², RMSE and MAE, and saves a plot. |
| `code/smai_val_gen.py` | Generates three-phase 50 Hz signals sampled at 4 kHz and averages them in blocks of 12 samples, to imitate the relay's SMAI block output. |
| `code/idl_vectors.py` | Computes the differential currents IDL1–IDL3 of a two-winding transformer from the six phase currents (amplitude, phase) and the winding voltages UrW1 and UrW2. |
| `code/test_generator.py` | Interactive bisection search for the trip threshold. It proposes a test current, shows the expected differential currents, asks whether the relay tripped, and narrows the range. |
| `code/test_generator_extended.py` | The same search, plus theoretical trip boundaries and a full analysis of the differential-current phasors. |
| `slides/sv-wireshark-analysis.pdf` | Notes covering: reading SV packets in Wireshark; a byte-by-byte breakdown of an SV frame; extracting differential currents and checking the curve-fitting error; deriving test cases from the differential protection equations; and how the test generator works. |
| `slides/compositional-testing-presentation.pdf` | Presentation of the paper *Compositional Testing of Real-Time Systems* (Larsen, Legay, Mikučionis, Nielsen, Nyman), which models systems as timed input/output automata (TIOA). |

## Running the code

Requires Python 3 with `numpy`, `scipy`, `pandas` and `matplotlib`. `sv_tool.py` also needs
`pyshark` (and Wireshark's `tshark`).

```bash
python code/idl_vectors.py                      # differential currents for the built-in example
python code/datafitter.py data.csv --system_freq 50
python code/test_generator.py                   # interactive trip search

python code/sv_tool.py view -f capture.pcap
python code/sv_tool.py plot -f capture.pcap
python code/sv_tool.py zoom -f capture.pcap --freq 50
python code/sv_tool.py modify -f capture.pcap -o out.pcap --svid NEWID
sudo python code/sv_tool.py send -f capture.pcap -i eth0 --log sent.csv
```

`send` opens a raw socket, so it needs Linux and root privileges. Use `--ct` and `--vt`, before the
sub-command, to scale currents and voltages by the transformer ratios.

## References

- IEC 61850-9-2 (Edition 2.0, 2011): *Communication networks and systems for power utility
  automation, Part 9-2: Sampled values*.
- ABB RET670 technical manual (1MRK 504 164-UEN), section on transformer differential
  protection.
- K. G. Larsen, A. Legay, M. Mikučionis, B. Nielsen and U. Nyman, *Compositional Testing of
  Real-Time Systems*.

The papers and standards themselves are not included in this repository.

## License

MIT (see `LICENSE`).
