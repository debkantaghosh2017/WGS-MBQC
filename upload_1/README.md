# Codes and data for "Measurement-based quantum computation with variable-range interacting systems"

D. Ghosh, K. D. Agarwal, P. Halder and A. Sen(De), Harish-Chandra Research Institute, Prayagraj, India.

This repository contains the C++ codes used to generate the results of the article, the data plotted in its figures, and the Jupyter notebooks that make the figures.

## Contents

| Folder | What it contains |
|---|---|
| `codes/1_pauli_corrections` | Average gate fidelity with pMBQC, optimal affine and unrestricted (outcome-wise) Pauli corrections; single-qubit gates and CNOT |
| `codes/2_concatenation` | Concatenation of two single-qubit gates, protocols C1 and C2 |
| `codes/3_unsharp_measurements` | Gate fidelities with unsharp measurements |
| `codes/4_disorder` | Gate fidelities with disordered couplings |
| `codes/5_time_optimization` | Fidelity as a function of the fall-off rate and the evolution time |
| `codes/6_measurement_optimization` | Optimization of the local measurement directions (and of the evolution time) |
| `figures` | Plotting notebooks and all data files they read |

Gate labels in file names: `I` identity, `H` Hadamard, `P` or `phase` the pi/2-phase gate Rz(pi/2), `T` T gate, `CNOT` controlled-NOT.

## Which program produces which result

| Result in the article | Program(s) in `codes/` | Data in `figures/` | Notebook or script in `figures/` |
|---|---|---|---|
| Fig. 2, Tables 1 and 2 | `1_pauli_corrections/opt_corr_separable.cpp` (single-qubit gates), `1_pauli_corrections/opt_corr_CNOT_separable.cpp` (CNOT); pMBQC corrections: `3_unsharp_measurements/Gate_fid_unsharp.cpp` with lambda = 1, `1_pauli_corrections/gate_fid_CNOT_cu.cpp` | `opt_corr_sep_*.dat`, `one_qubit_avg_*.dat`, `avg_fid_channel_*_unsharp_0_0.dat`, `fid_Id.dat`, `CNOT_sharp.dat`, `gate_fid_CNOT_sharp*.dat` | `one_qubit_avg_fid.ipynb` |
| Fig. 3 | `1_pauli_corrections/opt_corr_separable.cpp`, `1_pauli_corrections/opt_corr_CNOT_separable.cpp` | `opt_corr_sep_{I,H,P,T,CNOT}.dat` | `one_qubit_avg_fid.ipynb` |
| Fig. 4 | `2_concatenation/protocol_C2_sep_fixed.cpp` | `concat_I_I.dat`, `concat_I_H.dat`, `concat_I_T.dat`, `concat_T_T.dat`, `concat_H_T.dat`, `concat_H_P.dat` | `fig4_concatenation.py` |
| Fig. 5 | `2_concatenation/protocol_C2_sep_fixed.cpp` | `concat_H_T.dat`, `concat_H_P.dat` | `one_qubit_avg_fid.ipynb` |
| Fig. 6 | `3_unsharp_measurements/Gate_fid_unsharp.cpp`, `3_unsharp_measurements/avg_fid_unsharp.cpp`, `3_unsharp_measurements/CNOT_unsharp_round.cpp` | `avg_fid_channel_*_unsharp_*.dat`, `avg_fid_opt_unsharp_*.dat`, `gate_fid_CNOT_unsharp_*.dat` | `one_qubit_unsharp.ipynb` |
| Fig. 7 | `3_unsharp_measurements/Gate_fid_unsharp_round.cpp`, `3_unsharp_measurements/CNOT_unsharp_round.cpp` | `opt_unsharp85_*.dat` | `delta_fidelity_unsharp.ipynb` |
| Fig. 8 | `4_disorder/gate_disorder.cpp`, `4_disorder/gate_fid_CNOT_disorder.cpp` | `avg_fid_*_disorder_*.dat`, `gate_fid_CNOT_dis_*.dat`, `avg_fid_channel_{H,T,phase}.dat` | `disorder.ipynb` |
| Fig. 9, Table 3 (optimized time) | `5_time_optimization/opt_corr_time_alpha.cpp`, `5_time_optimization/opt_corr_CNOT_time_alpha.cpp` | `{I,H,P,T,CNOT}_alpha_time.dat` | `gate_alpha_time.ipynb` |
| Fig. 10 | (a) as Fig. 9; (b) `6_measurement_optimization/xy_plane/optimisation_meas_time_new.cpp` | `H_alpha_time.dat`, `P_alpha_time.dat`, `T_alpha_time.dat`, `CNOT_alpha_time.dat`, `opt_meas_time_{I,H,P,T}.dat` | `gate_alpha_time.ipynb` |
| Figs. 11 and 12, Table 3 (optimized measurements) | `6_measurement_optimization/opt_meas_nonadaptive_bloch.cpp`, `6_measurement_optimization/opt_meas_nonadaptive_bloch_CNOT.cpp` | `opt_meas_nonadaptive_bloch_*.dat` | `measurement_optimization.ipynb` |

## Data files

The first column of every data file is the fall-off rate alpha. The main formats are:

| File | Columns |
|---|---|
| `opt_corr_sep_<gate>.dat` | alpha, fidelity with the optimal affine correction, fidelity with the unrestricted (outcome-wise) correction, followed by the optimal correction rules |
| `concat_<D1>_<D2>.dat` | alpha, C1 (affine), C1 (unrestricted), C2 (composed rule, Eq. (17)), C2 (unrestricted) |
| `<gate>_alpha_time.dat` | alpha, evolution time t (in units of 1/J), fidelity |
| `opt_meas_nonadaptive_bloch_<gate>.dat` | alpha, fidelity with affine corrections, fidelity with unrestricted corrections (optimized measurement directions, t = pi/J) |
| `opt_meas_time_<gate>.dat` | alpha, fidelity, optimal evolution time (evolution time and measurement angles in the xy-plane optimized together; Fig. 10(b)) |
| `opt_meas_<gate>.dat` | alpha, fidelity (measurement angles in the xy-plane optimized at t = pi/J); read by some notebook cells, not used in the article |

For the other files, the columns are those written by the output statement at the end of the corresponding program.

## Requirements and compilation

The codes are written in C++14 and use

* [Armadillo](https://arma.sourceforge.net) (linear algebra),
* [NLopt](https://github.com/stevengj/nlopt) (optimization),
* [QIClib](https://github.com/titaschanda/QIClib) (quantum information library; header-only).

On macOS with Homebrew: `brew install armadillo nlopt` and `git clone https://github.com/titaschanda/QIClib`. On Ubuntu: `sudo apt install libarmadillo-dev libnlopt-cxx-dev`.

Compile a program with

```
g++ -O2 -std=c++14 -I/path/to/QIClib/include program.cpp -o program -larmadillo -lnlopt
```

On Apple Silicon with Homebrew, add `-I/opt/homebrew/include -L/opt/homebrew/lib`.

## Running the codes

* Each program scans the fall-off rate alpha and writes one data file. The gate is chosen in the code: uncomment the line with the parameters of the desired gate (rotation angles of `rot_unit`, or the gate `G1`, `G2` in the concatenation code) and the matching output file name.
* `Gate_fid_unsharp.cpp`, `Gate_fid_unsharp_round.cpp` and `gate_disorder.cpp` read the optimal affine correction rules from `cu_<gate>.dat` (one row of coefficients per value of alpha), which are included in their folders; run these programs inside their folder.
* When two correction rules give the same fidelity, a program keeps the first one it finds, and which one comes first can depend on rounding in the last digits. This matters only where a chosen rule is used again, i.e. in the concatenation code: for alpha below about 1.7, the C1 and C2 (composed rule) columns of `concat_<D1>_<D2>.dat` can differ by a few hundredths between computers. The C2 (unrestricted) column and the curves at larger alpha are not affected. The files in `figures/` are the ones plotted in the article.
* The measurement optimizations use the stochastic global optimizer of NLopt, followed in some programs by a local refinement. Their results are lower bounds on the optimum and can differ slightly from run to run.

## Making the figures

Fig. 4 of the article is made by the script `fig4_concatenation.py`; the notebook cell that saves `avg_one_qubit_protocol.pdf` is an earlier version of this figure.

The notebooks and scripts in `figures/` need Python 3 with NumPy, Matplotlib and Jupyter; the scripts (e.g. `python3 fig4_concatenation.py`) also use LaTeX for the labels. Run them, or start Jupyter, inside `figures/`, so that they find the data files.

## Licence and citation

The codes and data are released under the MIT licence (see `LICENSE`). If you use them, please cite the article (see `CITATION.cff`).
