---

# Active-Nonlinear-Interfaces: High-Order Interface Growth & Active Noise Solver

This repository contains a high-performance CUDA/Thrust-accelerated spectral and real-space solver for simulating non-equilibrium, active nonlinear interface growth dynamics. The core framework focuses on modeling multi-scale crossovers and roughening regimes under the combined influence of **non-Hookean elasticity** and temporally correlated **active Ornstein–Uhlenbeck (OU) noise**.

This code is optimized for generating large-scale ensemble data matching analytical predictions (e.g., self-consistent Hartree approximations) detailed in our accompanying manuscript.

---

## 🔬 Mathematical Framework

The simulation numerically integrates the generalized stochastic partial differential equation governing the interface height profile $h(x,t)$:

$$\partial_t h(x,t) = c_2 \partial_x^2 h(x,t) + c_{2n} \partial_x \left[ \left(\partial_x h(x,t)\right)^{2n-1} \right] + \eta(x,t)$$

Where:

* **$c_2 > 0$**: The linear elasticity constant (Edwards-Wilkinson baseline surface tension).
* **$c_{2n} > 0$**: The anharmonic elasticity coefficient governing high-order gradient penalties ($n > 1$), which explicitly **breaks Statistical Tilt Symmetry (STS)**.
* **$\eta(x,t)$**: Active colored noise satisfying $\langle \eta(x,t) \rangle = 0$ with an exponential temporal correlation:

$$\langle \eta(x,t)\eta(x',t') \rangle = \frac{T}{\tau} \delta(x-x') e^{-\frac{|t-t'|}{\tau}}$$

where $\tau$ represents the active persistence timescale and $T$ is the noise temperature.

---

## ⚡ Features & Performance Optimizations

* **Parallelized Noise Update**: Implements decoupled, custom Thrust device functors utilizing highly vectorized pseudo-random number generation via `cuRAND` or `Random123 (Philox4x32)`.
* **Hybrid Real/Spectral Solver**: Efficiently switches execution spaces utilizing the `cuFFT` engine to compute exact structure factors $S(q,t)$ on the GPU without costly device-to-host memory overhead.
* **Multi-Precision Support**: Compile seamlessly in either `float` (single) or `double` precision depending on conservation law tolerances and hardware architectures.
* **Thermalization Warmup Loop**: Exposes an isolated, non-equilibrium initialization layer that pre-thermalizes the active colored noise field to its correct steady-state distribution prior to interface evolution.

---

## 🛠️ Installation & Dependencies

### Prerequisites

Ensure your local system has the following installed:

* **NVIDIA CUDA Toolkit (11.0 or higher)**
* **Thrust Template Library** (Bundled natively with CUDA)
* **Random123 Library** *(Optional, required only if compiling with `-DRANDOM123`)*
* A C++ compiler compatible with your CUDA version (`gcc`, `clang`, or `MSVC`)

### Cloning the Repository

```bash
git clone https://github.com/droyktton/ActiveInterface.git
cd ActiveInterface/src
```

### Compilation

The physical parameters are fixed at compile time through `make` variables. Each target selects which elastic terms are included:

* `make EW`: linear elasticity only ($c_2$).
* `make ANH`: $c_2$ plus anharmonic terms $c_4$ and $c_6$ (the case studied in the paper).
* `make ALM`: $c_2$, $c_4$ and $c_{12}$ with infinite persistence time.
* `make STRONGANH`: pure anharmonic $c_{12}$ term.
* `make KPZ`: $c_2$ plus a KPZ term (not used in the paper).

Parameters are set on the command line, for example:

```bash
make ANH C2=1.0 C4=1.0 TAU=10.0 TEMP=0.1 Dt=0.01
```

Available variables: `C2`, `C4`, `C6`, `C12`, `TAU`, `TEMP`, `Dt`, `MONITOR`, `MONITORCONF`. Use `EXTRA_FLAGS=-DDOUBLE` for double precision, and `EXTRA_FLAGS=-DRANDOM123 INCLUDES="-I/path/to/random123/include"` to use the Random123 generator instead of cuRAND. Adjust the `-arch`/`-gencode` flags in the Makefile to your GPU if needed.

---

## 🚀 Running the Simulation

```bash
./activeinterface L Nrun seed
```

* `L`: interface length (number of sites).
* `Nrun`: number of time steps; the first 75% are used for equilibration.
* `seed`: random seed.

### Example Command

```bash
./activeinterface 4096 1000000 42
```

### Output Files

The program writes the following files in the working directory:

* `conf.dat`, `lastconf.dat`: real-space height configurations $h(x)$.
* `sofq.dat`: time-averaged steady-state structure factor $S(q)$.
* `inst_sofq.dat`, `inst_sofq_monitor.dat`: instantaneous structure factors.
* `cm.dat`, `cmlog.dat`: time, velocity, center of mass and its second moment, maximum and minimum height (linear and logarithmic time sampling).
* `pdfu.dat`, `pdfdudx.dat`: distributions of heights and local slopes.
* `zerosdudx.dat`, `nzerosdudx.dat`: zeros of the local slope.
* `logfile.dat`: run parameters.

---

## 📊 Expected Scaling Regimes

This software is calibrated to capture three distinct self-affine regimes across spatial scales, depending on the coupling parameter 
$\Gamma_{2n} = \frac{c_{2n} T^{n-1}}{c_2^{(3n-1)/2} \tau^{(n-1)/2}}$:

1. **Larkin Regimes**.
2. **Anharmonic Larkin Regime**.
3. **Edwards-Wilkinson**.

---

## 🤝 Contributing & Feedback

If you find a bug, missing factor, or wish to contribute optimization loops (such as alternate boundary condition arrays for tilted configurations), feel free to open an **Issue** or submit a **Pull Request**.

---

## 📜 Citation

If this codebase assists your research or analytical data processing, please cite the corresponding paper:

```bibtex
@article{Camara2026Roughening,
  title={Roughening of nonlinear interfaces with broken tilt symmetry under persistent noise},
  author={C{\'a}mara, A. M. and Kolton, A. B. and Igua{\'\i}n, J. L.},
  journal={Physical Review E},
  year={2026},
  doi={10.1103/4qq6-fty8}
}
```
