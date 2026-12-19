/* gpuchem: batched stiff chemistry on an NVIDIA GPU, one cell per thread, FP64.

   A plain C interface so that a MinGW-built OpenFOAM library can call this MSVC/nvcc DLL.
   The mechanism is handed over as flat arrays (layout below); every cell is a constant-pressure,
   adiabatic reactor integrated over its own time step by a Rosenbrock method (Rodas34, or ode23s
   on request) with error control and an analytic Jacobian.

   Units are OpenFOAM's: kmol, m^3, s, K, Pa, kg/kmol; Arrhenius activation as Ta = Ea/R.

   Species thermo, nasa[15*nSp] per species: Tcommon, low[7], high[7] (dimensionless NASA-7).

   Reactions, ints[GPUCHEM_RXI*nRx] per reaction:
     0 kind   0 Arrhenius, 1 third body, 2 Lindemann fall-off, 3 Troe fall-off
     1 rev    0 irreversible, 1 reversible through Kc, 2 explicit reverse Arrhenius
     2 nL     3 nR
     4..9     left species indices   10..15 right species indices
   reals[GPUCHEM_RXD*nRx] per reaction:
     0..2 A beta Ta (kInf for a fall-off)   3..5 k0 A beta Ta   6..9 Troe alpha Tsss Ts Tss (Tss <= 0: absent)
     10..12 reverse A beta Ta   13..18 left coefficients 19..24 left exponents
     25..30 right coefficients  31..36 right exponents
   eff[nSp*nRx]: third-body efficiencies (used by kinds 1..3).
*/
#ifndef GPUCHEM_H
#define GPUCHEM_H

#ifdef _WIN32
#  ifdef GPUCHEM_BUILD
#    define GPUCHEM_API __declspec(dllexport)
#  else
#    define GPUCHEM_API __declspec(dllimport)
#  endif
#else
#  define GPUCHEM_API
#endif

#define GPUCHEM_RXI 16
#define GPUCHEM_RXD 40
#define GPUCHEM_MAXSIDE 6

#ifdef __cplusplus
extern "C" {
#endif

/* The last error, empty when none. */
GPUCHEM_API const char* gpuchem_error(void);

/* Upload a mechanism; returns a handle > 0, or 0 on error. */
GPUCHEM_API int gpuchem_create
(
    int nSp, int nRx, const double* W, const double* nasa,
    const int* ints, const double* reals, const double* eff, double Pstd
);

GPUCHEM_API void gpuchem_destroy(int handle);

/* Integrate nCells reactors. Y (nCells x nSp, cell by cell) and T are replaced by the state after
   dt[cell]; dtChem holds each cell's first sub-step on entry and its next suggested one on exit.
   onCpu: bit 0 runs the same code on the host (for checks), bit 1 uses a finite-difference
   Jacobian in place of the analytic one, bit 2 integrates with ode23s instead of the default
   Rodas34. Returns 0, or -1 with gpuchem_error(),
   or the number of cells that hit maxSteps (their state is where they stopped). */
GPUCHEM_API int gpuchem_solve
(
    int handle, int nCells, const double* p, double* T, double* Y, const double* dt,
    double* dtChem, double absTol, double relTol, int maxSteps, int onCpu
);

/* The rates of change at a state, for checks: dYdt (nSp) and dTdt. */
GPUCHEM_API int gpuchem_rates
(
    int handle, double p, double T, const double* Y, double* dYdt, double* dTdt
);

/* The Jacobian at a state y = (Y, T) as the integrator forms it (Jan) and by central differences
   (Jfd), both (nSp+1)^2 row-major, for checks. */
GPUCHEM_API int gpuchem_jacobian(int handle, double p, const double* y, double* Jan, double* Jfd);

#ifdef __cplusplus
}
#endif

#endif
