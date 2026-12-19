// gpuchem: batched stiff chemistry, one cell per GPU thread, FP64. See gpuchem.h for the layout.
//
// Each cell is an adiabatic constant-pressure reactor in (Y_1..Y_n, T):
//   dY_i/dt = W_i w_i / rho,   dT/dt = -sum_i h_i w_i / (rho cp)
// with w_i the molar production rates of the mass-action reactions (OpenFOAM's rules: concentrations
// floored at zero, reverse rates by Kc at pStd, kr = kf / max(Kc, rootSmall)). The integrator is the
// L-stable Rosenbrock pair of Shampine and Reichelt (ode23s, order 2 with an order-3 error estimate),
// with an analytic Jacobian (species columns exact, temperature column by one difference). The same
// functions run on the host for checks. A GPU launch advances each cell a bounded number of steps
// and is repeated until all are done, so no launch nears the Windows display-driver timeout.

#define GPUCHEM_BUILD
#include "gpuchem.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <vector>
#include <string>
#include <mutex>

#define HD __host__ __device__

namespace {

constexpr double RR = 8314.462618;   // J/kmol/K, as OpenFOAM's constant::thermodynamic::RR
constexpr double SMALL = 1e-15;      // OpenFOAM's small (double)
constexpr double ROOT_SMALL = 3.1622776601683794e-08;

struct Mech
{
    int nSp, nRx;
    const double* W;
    const double* nasa;
    const int* ints;
    const double* reals;
    const double* eff;
    double Pstd;
};

std::string lastError;
std::mutex lock;

void fail(const std::string& what) { lastError = what; }

bool cudaOk(cudaError_t e, const char* where)
{
    if (e == cudaSuccess) return true;
    fail(std::string(where) + ": " + cudaGetErrorString(e));
    return false;
}

// NASA-7: cp/R, h/RT and g/RT of species i at T.
HD inline void nasa7(const double* a, double T, double logT, double& cpR, double& hRT, double& gRT)
{
    const double T2 = T*T, T3 = T2*T, T4 = T3*T;
    cpR = a[0] + a[1]*T + a[2]*T2 + a[3]*T3 + a[4]*T4;
    hRT = a[0] + a[1]*T/2 + a[2]*T2/3 + a[3]*T3/4 + a[4]*T4/5 + a[5]/T;
    const double sR = a[0]*logT + a[1]*T + a[2]*T2/2 + a[3]*T3/3 + a[4]*T4/4 + a[6];
    gRT = hRT - sR;
}

HD inline double arrhenius(const double* k, double T, double logT)
{
    return k[0]*exp(k[1]*logT - k[2]/T);
}

HD inline double massAction(const double* c, const int* idx, const double* ex, int n)
{
    double C = 1;
    for (int s = 0; s < n; ++s)
    {
        const double ci = c[idx[s]];
        const double e = ex[s];
        if (ci >= SMALL || e >= 1)
        {
            const double cp = ci > 0 ? ci : 0;
            C *= (e == 1) ? cp : (e == 2 ? cp*cp : pow(cp, e));
        }
        else
        {
            C = 0;
        }
    }
    return C;
}

// dy/dt of the reactor; y = (Y_0..Y_{n-1}, T). Work arrays c, w, gRT, hRT hold n values each.
template<int NMAX>
HD void rhs(const Mech& m, double p, const double* y, double* f)
{
    const int n = m.nSp;
    double c[NMAX], w[NMAX], gRT[NMAX], hRT[NMAX];
    const double T = y[n];
    const double logT = log(T);
    double invW = 0, cpMass = 0;
    for (int i = 0; i < n; ++i)
    {
        invW += y[i]/m.W[i];
        double cpR;
        const double* a = m.nasa + 15*i;
        nasa7(T < a[0] ? a + 1 : a + 8, T, logT, cpR, hRT[i], gRT[i]);
        cpMass += y[i]*cpR*RR/m.W[i];
        w[i] = 0;
    }
    const double rho = p/(RR*T*invW);
    for (int i = 0; i < n; ++i) c[i] = rho*y[i]/m.W[i];

    for (int r = 0; r < m.nRx; ++r)
    {
        const int* I = m.ints + GPUCHEM_RXI*r;
        const double* D = m.reals + GPUCHEM_RXD*r;
        const int kind = I[0], rev = I[1], nL = I[2], nR = I[3];
        double kf = arrhenius(D, T, logT);
        if (kind > 0)
        {
            const double* e = m.eff + n*r;
            double M = 0;
            for (int i = 0; i < n; ++i) M += e[i]*c[i];
            if (kind == 1)
            {
                kf *= M;
            }
            else
            {
                const double k0 = arrhenius(D + 3, T, logT);
                const double Pr = k0*M/(kf > 0 ? kf : SMALL);
                double F = 1;
                if (kind == 3 && Pr > SMALL)
                {
                    const double alpha = D[6], Tsss = D[7], Ts = D[8], Tss = D[9];
                    double Fcent = (1 - alpha)*exp(-T/Tsss) + alpha*exp(-T/Ts);
                    if (Tss > 0) Fcent += exp(-Tss/T);
                    const double logFcent = log10(Fcent > SMALL ? Fcent : SMALL);
                    const double cc = -0.4 - 0.67*logFcent;
                    const double nn = 0.75 - 1.27*logFcent;
                    const double logPr = log10(Pr);
                    const double f1 = (logPr + cc)/(nn - 0.14*(logPr + cc));
                    F = pow(10.0, logFcent/(1 + f1*f1));
                }
                kf *= Pr/(1 + Pr)*F;
            }
        }
        double kr = 0;
        if (rev == 1)
        {
            double dg = 0, dn = 0;
            for (int s = 0; s < nR; ++s) { dg += D[25 + s]*gRT[I[10 + s]]; dn += D[25 + s]; }
            for (int s = 0; s < nL; ++s) { dg -= D[13 + s]*gRT[I[4 + s]]; dn -= D[13 + s]; }
            const double arg = -dg;
            double Kc = arg < 600 ? exp(arg) : 1e150;
            if (fabs(dn) > SMALL) Kc *= pow(m.Pstd/(RR*T), dn);
            kr = kf/(Kc > ROOT_SMALL ? Kc : ROOT_SMALL);
        }
        else if (rev == 2)
        {
            kr = arrhenius(D + 10, T, logT);
        }
        double q = kf*massAction(c, I + 4, D + 19, nL);
        if (kr != 0) q -= kr*massAction(c, I + 10, D + 31, nR);
        for (int s = 0; s < nL; ++s) w[I[4 + s]] -= D[13 + s]*q;
        for (int s = 0; s < nR; ++s) w[I[10 + s]] += D[25 + s]*q;
    }
    double dh = 0;
    for (int i = 0; i < n; ++i)
    {
        f[i] = w[i]*m.W[i]/rho;
        dh += w[i]*hRT[i]*RR*T;
    }
    f[n] = -dh/(rho*cpMass);
}

// d(prod c^e)/dc of the entry s of a side, by the product of the other entries (no division by c).
HD inline double massActionDeriv(const double* c, const int* idx, const double* ex, int n, int s)
{
    double C = 1;
    for (int o = 0; o < n; ++o)
    {
        const double ci = c[idx[o]];
        const double e = ex[o];
        const double cp = ci > 0 ? ci : 0;
        if (o == s)
        {
            if (e == 1) continue;
            if (e < 1 && ci < SMALL) return 0;   // OpenFOAM holds such a factor at zero
            C *= (e == 2) ? 2*cp : e*pow(cp, e - 1);
        }
        else if (ci >= SMALL || e >= 1)
        {
            C *= (e == 1) ? cp : (e == 2 ? cp*cp : pow(cp, e));
        }
        else
        {
            return 0;
        }
    }
    return C;
}

// The Jacobian of rhs at y into A (row-major, stride NMAX): the species columns exactly from the
// mass-action derivatives (third-body and fall-off dependence on M included), the temperature
// column by one finite difference. F0 is rhs at y; work is scratch for N values.
template<int NMAX>
HD void jacobian(const Mech& m, double p, double* y, const double* F0, double* A, double* work)
{
    const int n = m.nSp, N = n + 1;
    double c[NMAX], w[NMAX], hRT[NMAX], cpm[NMAX], gRT[NMAX];
    double D[NMAX*NMAX];   // d(omega_i)/d(c_k) at fixed T, rows i, columns k
    const double T = y[n];
    const double logT = log(T);
    double invW = 0, cpMass = 0;
    for (int i = 0; i < n; ++i)
    {
        invW += y[i]/m.W[i];
        double cpR;
        const double* a = m.nasa + 15*i;
        nasa7(T < a[0] ? a + 1 : a + 8, T, logT, cpR, hRT[i], gRT[i]);
        cpm[i] = cpR*RR/m.W[i];
        cpMass += y[i]*cpm[i];
        w[i] = 0;
        for (int k = 0; k < n; ++k) D[i*NMAX + k] = 0;
    }
    const double Wbar = 1/invW;
    const double rho = p/(RR*T*invW);
    for (int i = 0; i < n; ++i) c[i] = rho*y[i]/m.W[i];

    for (int r = 0; r < m.nRx; ++r)
    {
        const int* I = m.ints + GPUCHEM_RXI*r;
        const double* Dr = m.reals + GPUCHEM_RXD*r;
        const int kind = I[0], rev = I[1], nL = I[2], nR = I[3];
        const double kArr = arrhenius(Dr, T, logT);
        double kf = kArr, dkfdM = 0;
        if (kind > 0)
        {
            const double* e = m.eff + n*r;
            double M = 0;
            for (int i = 0; i < n; ++i) M += e[i]*c[i];
            if (kind == 1)
            {
                kf = kArr*M;
                dkfdM = kArr;
            }
            else
            {
                const double k0 = arrhenius(Dr + 3, T, logT);
                const double kInf = kArr > 0 ? kArr : SMALL;
                const double Pr = k0*M/kInf;
                double F = 1, g = 0;   // g = dlog10(F)/dlog10(Pr)
                if (kind == 3 && Pr > SMALL)
                {
                    const double alpha = Dr[6], Tsss = Dr[7], Ts = Dr[8], Tss = Dr[9];
                    double Fcent = (1 - alpha)*exp(-T/Tsss) + alpha*exp(-T/Ts);
                    if (Tss > 0) Fcent += exp(-Tss/T);
                    const double logFcent = log10(Fcent > SMALL ? Fcent : SMALL);
                    const double cc = -0.4 - 0.67*logFcent;
                    const double nn = 0.75 - 1.27*logFcent;
                    const double L = log10(Pr) + cc;
                    const double den = nn - 0.14*L;
                    const double f1 = L/den;
                    F = pow(10.0, logFcent/(1 + f1*f1));
                    const double df1 = nn/(den*den);
                    g = -logFcent*2*f1*df1/((1 + f1*f1)*(1 + f1*f1));
                }
                const double lind = Pr/(1 + Pr);
                kf = kInf*lind*F;
                // dkf/dM = kf/M (dln(lind)/dlnPr + g) with dln(lind)/dlnPr = 1/(1 + Pr)
                dkfdM = M > SMALL ? kf/M*(1/(1 + Pr) + g) : k0*F;
            }
        }
        double invKc = 0;
        bool hasRev = false;
        double krArr = 0;
        if (rev == 1)
        {
            double dg = 0, dn = 0;
            for (int s = 0; s < nR; ++s) { dg += Dr[25 + s]*gRT[I[10 + s]]; dn += Dr[25 + s]; }
            for (int s = 0; s < nL; ++s) { dg -= Dr[13 + s]*gRT[I[4 + s]]; dn -= Dr[13 + s]; }
            double Kc = -dg < 600 ? exp(-dg) : 1e150;
            if (fabs(dn) > SMALL) Kc *= pow(m.Pstd/(RR*T), dn);
            invKc = 1/(Kc > ROOT_SMALL ? Kc : ROOT_SMALL);
            hasRev = true;
        }
        else if (rev == 2)
        {
            krArr = arrhenius(Dr + 10, T, logT);
            hasRev = true;
        }
        const double kr = rev == 1 ? kf*invKc : krArr;
        const double Cf = massAction(c, I + 4, Dr + 19, nL);
        const double Cr = hasRev ? massAction(c, I + 10, Dr + 31, nR) : 0;
        // dq/dc_k, accumulated into D through the stoichiometry
        for (int s = 0; s < nL; ++s)
        {
            const int k = I[4 + s];
            const double dq = kf*massActionDeriv(c, I + 4, Dr + 19, nL, s);
            for (int u = 0; u < nL; ++u) D[I[4 + u]*NMAX + k] -= Dr[13 + u]*dq;
            for (int u = 0; u < nR; ++u) D[I[10 + u]*NMAX + k] += Dr[25 + u]*dq;
        }
        if (hasRev)
            for (int s = 0; s < nR; ++s)
            {
                const int k = I[10 + s];
                const double dq = -kr*massActionDeriv(c, I + 10, Dr + 31, nR, s);
                for (int u = 0; u < nL; ++u) D[I[4 + u]*NMAX + k] -= Dr[13 + u]*dq;
                for (int u = 0; u < nR; ++u) D[I[10 + u]*NMAX + k] += Dr[25 + u]*dq;
            }
        if (kind > 0)
        {
            // dq/dM = dkf/dM (Cf - Cr/Kc) for Kc reversal; the explicit reverse rate has no M.
            const double dqdM = dkfdM*(Cf - (rev == 1 ? invKc*Cr : 0));
            const double* e = m.eff + n*r;
            for (int k = 0; k < n; ++k)
            {
                if (e[k] == 0) continue;
                const double dq = dqdM*e[k];
                for (int u = 0; u < nL; ++u) D[I[4 + u]*NMAX + k] -= Dr[13 + u]*dq;
                for (int u = 0; u < nR; ++u) D[I[10 + u]*NMAX + k] += Dr[25 + u]*dq;
            }
        }
        const double q = kf*Cf - kr*Cr;
        for (int s = 0; s < nL; ++s) w[I[4 + s]] -= Dr[13 + s]*q;
        for (int s = 0; s < nR; ++s) w[I[10 + s]] += Dr[25 + s]*q;
    }

    // Chain rule to (Y, T): dc_k/dY_j = rho delta_kj / W_k - c_k Wbar / W_j.
    double Hw = 0;      // sum_i H_i w_i, J/m^3/s
    for (int i = 0; i < n; ++i) Hw += hRT[i]*RR*T*w[i];
    const double rcp = rho*cpMass;
    for (int i = 0; i < n; ++i)
    {
        double Dc = 0;  // sum_k D_ik c_k
        for (int k = 0; k < n; ++k) Dc += D[i*NMAX + k]*c[k];
        work[i] = Dc;
    }
    for (int j = 0; j < n; ++j)
    {
        double dTrow = 0;
        for (int i = 0; i < n; ++i)
        {
            // d(omega_i)/dY_j
            const double dw = D[i*NMAX + j]*rho/m.W[j] - Wbar/m.W[j]*work[i];
            // f_i = W_i omega_i / rho, drho/dY_j = -rho Wbar / W_j
            A[i*NMAX + j] = m.W[i]*dw/rho + m.W[i]*w[i]*Wbar/(rho*m.W[j]);
            dTrow += hRT[i]*RR*T*dw;
        }
        // f_T = -Hw/(rho cp), d(rho cp)/dY_j = -rho cp Wbar/W_j + rho cp_j
        const double drcp = -rcp*Wbar/m.W[j] + rho*cpm[j];
        A[n*NMAX + j] = -dTrow/rcp + Hw*drcp/(rcp*rcp);
    }
    // Temperature column by a finite difference.
    const double yT = y[n];
    const double dT = 1.4901161193847656e-08*fmax(fabs(yT), 1.0);
    y[n] = yT + dT;
    rhs<NMAX>(m, p, y, work);
    y[n] = yT;
    for (int i = 0; i < N; ++i) A[i*NMAX + n] = (work[i] - F0[i])/dT;
}

// In-place LU with partial pivoting of the N x N row-major A; false if singular.
template<int NMAX>
HD bool luFactor(double* A, int* piv, int N)
{
    for (int k = 0; k < N; ++k)
    {
        int pk = k;
        double big = fabs(A[k*NMAX + k]);
        for (int i = k + 1; i < N; ++i)
        {
            const double v = fabs(A[i*NMAX + k]);
            if (v > big) { big = v; pk = i; }
        }
        if (big == 0) return false;
        piv[k] = pk;
        if (pk != k)
            for (int j = 0; j < N; ++j)
            {
                const double t = A[k*NMAX + j]; A[k*NMAX + j] = A[pk*NMAX + j]; A[pk*NMAX + j] = t;
            }
        const double inv = 1/A[k*NMAX + k];
        for (int i = k + 1; i < N; ++i)
        {
            const double l = A[i*NMAX + k]*inv;
            A[i*NMAX + k] = l;
            if (l != 0)
                for (int j = k + 1; j < N; ++j) A[i*NMAX + j] -= l*A[k*NMAX + j];
        }
    }
    return true;
}

template<int NMAX>
HD void luSolve(const double* A, const int* piv, int N, double* b)
{
    // The factorisation swapped whole rows, L included: permute b first, then substitute.
    for (int k = 0; k < N; ++k)
    {
        const int pk = piv[k];
        if (pk != k) { const double t = b[k]; b[k] = b[pk]; b[pk] = t; }
    }
    for (int k = 0; k < N; ++k)
        for (int i = k + 1; i < N; ++i) b[i] -= A[i*NMAX + k]*b[k];
    for (int i = N - 1; i >= 0; --i)
    {
        double s = b[i];
        for (int j = i + 1; j < N; ++j) s -= A[i*NMAX + j]*b[j];
        b[i] = s/A[i*NMAX + i];
    }
}

// Advance one cell from t towards dt, trying at most `budget` steps (so that a GPU launch stays
// short: Windows resets a display driver whose kernel runs for about two seconds). t, h and steps
// carry over between calls. Returns 1 at dt, 0 when the budget ran out first, -1 on failure.
template<int NMAX>
HD int integrate
(
    const Mech& m, double p, double* y, double dt, double& t, double& h, int& steps,
    double absTol, double relTol, int maxSteps, int budget, bool analytic
)
{
    const int N = m.nSp + 1;
    const double d = 1/(2 + sqrt(2.0));
    const double e32 = 6 + sqrt(2.0);
    double A[NMAX*NMAX];
    int piv[NMAX];
    double F0[NMAX], F1[NMAX], F2[NMAX], k1[NMAX], k2[NMAX], k3[NMAX], yt[NMAX];

    h = h > 0 ? h : dt;
    rhs<NMAX>(m, p, y, F0);
    bool fresh = true;
    int tried = 0;
    while (t < dt*(1 - 1e-12))
    {
        if (tried++ >= budget) return 0;
        if (++steps > maxSteps) return -1;
        bool last = false;
        double hs = h;
        if (t + hs >= dt) { hs = dt - t; last = true; }

        if (fresh && analytic)
        {
            jacobian<NMAX>(m, p, y, F0, A, F1);
        }
        else if (fresh)
        {
            // Finite-difference Jacobian into A (column j), then W = I - hs d J.
            for (int j = 0; j < N; ++j)
            {
                const double scale = j < m.nSp ? 1e-3 : 1.0;
                const double yj = y[j];
                const double dj = 1.4901161193847656e-08*fmax(fabs(yj), scale);
                y[j] = yj + dj;
                rhs<NMAX>(m, p, y, F1);
                y[j] = yj;
                for (int i = 0; i < N; ++i) A[i*NMAX + j] = (F1[i] - F0[i])/dj;
            }
        }
        double Wm[NMAX*NMAX];
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j)
                Wm[i*NMAX + j] = (i == j ? 1.0 : 0.0) - hs*d*A[i*NMAX + j];
        if (!luFactor<NMAX>(Wm, piv, N))
        {
            h = hs*0.25; fresh = false;
            if (h < 1e-300) return -1;
            continue;
        }
        for (int i = 0; i < N; ++i) k1[i] = F0[i];
        luSolve<NMAX>(Wm, piv, N, k1);
        for (int i = 0; i < N; ++i) yt[i] = y[i] + 0.5*hs*k1[i];
        rhs<NMAX>(m, p, yt, F1);
        for (int i = 0; i < N; ++i) k2[i] = F1[i] - k1[i];
        luSolve<NMAX>(Wm, piv, N, k2);
        for (int i = 0; i < N; ++i) { k2[i] += k1[i]; yt[i] = y[i] + hs*k2[i]; }
        rhs<NMAX>(m, p, yt, F2);
        for (int i = 0; i < N; ++i) k3[i] = F2[i] - e32*(k2[i] - F1[i]) - 2*(k1[i] - F0[i]);
        luSolve<NMAX>(Wm, piv, N, k3);

        double err = 0;
        for (int i = 0; i < N; ++i)
        {
            const double e = hs/6*fabs(k1[i] - 2*k2[i] + k3[i]);
            const double sc = absTol + relTol*fmax(fabs(y[i]), fabs(yt[i]));
            err = fmax(err, e/sc);
        }
        const bool finite = isfinite(err) && yt[m.nSp] > 0;
        if (finite && err <= 1)
        {
            t = last ? dt : t + hs;
            for (int i = 0; i < N; ++i) { y[i] = yt[i]; F0[i] = F2[i]; }
            const double grow = err > 0 ? 0.9*pow(err, -1.0/3) : 5.0;
            const double hNew = hs*fmin(5.0, fmax(0.2, grow));
            // A last step cut short to land on dt says little about the next one: keep the longer.
            h = (last && hs < h) ? fmax(h, hNew) : hNew;
            fresh = true;
        }
        else
        {
            const double shrink = finite ? fmax(0.2, 0.9*pow(err, -1.0/3)) : 0.1;
            h = hs*shrink;
            fresh = false;   // the Jacobian at y still holds; only W changes
            if (h < 1e-300) return -1;
        }
    }
    return 1;
}

// Rodas34 (Hairer and Wanner's RODAS3/4 pair as OpenFOAM's rodas34 has it: L-stable, stiffly
// accurate, order 4 with an embedded order-3 estimate, the same step control as OpenFOAM's
// adaptiveSolver). The system is autonomous, so the time-derivative terms vanish. Same contract as
// `integrate`: t, h and steps carry over between calls; 1 at dt, 0 out of budget, -1 failed.
namespace rodas
{
constexpr double gamma = 0.25;
constexpr double a21 = 0.1544e1, a31 = 0.9466785280815826, a32 = 0.2557011698983284;
constexpr double a41 = 0.3314825187068521e1, a42 = 0.2896124015972201e1, a43 = 0.9986419139977817;
constexpr double a51 = 0.1221224509226641e1, a52 = 0.6019134481288629e1;
constexpr double a53 = 0.1253708332932087e2, a54 = -0.6878860361058950;
constexpr double c21 = -0.56688e1, c31 = -0.2430093356833875e1, c32 = -0.2063599157091915;
constexpr double c41 = -0.1073529058151375, c42 = -0.9594562251023355e1, c43 = -0.2047028614809616e2;
constexpr double c51 = 0.7496443313967647e1, c52 = -0.1024680431464352e2;
constexpr double c53 = -0.3399990352819905e2, c54 = 0.1170890893206160e2;
constexpr double c61 = 0.8083246795921522e1, c62 = -0.7981132988064893e1;
constexpr double c63 = -0.3152159432874371e2, c64 = 0.1631930543123136e2, c65 = -0.6058818238834054e1;
constexpr double safe = 0.9, alphaInc = 0.2, alphaDec = 0.25, minScale = 0.2, maxScale = 10;
}

template<int NMAX>
HD int integrateRodas
(
    const Mech& m, double p, double* y, double dt, double& t, double& h, int& steps,
    double absTol, double relTol, int maxSteps, int budget, bool analytic
)
{
    using namespace rodas;
    const int N = m.nSp + 1;
    double J[NMAX*NMAX], W[NMAX*NMAX];
    int piv[NMAX];
    double F0[NMAX], F[NMAX], k1[NMAX], k2[NMAX], k3[NMAX], k4[NMAX], k5[NMAX], dy[NMAX], yt[NMAX];

    h = h > 0 ? h : dt;
    bool fresh = true;   // J (and F0) belong to the current y
    int tried = 0;
    while (t < dt*(1 - 1e-12))
    {
        if (tried++ >= budget) return 0;
        if (++steps > maxSteps) return -1;
        bool last = false;
        double hs = h;
        if (t + hs >= dt) { hs = dt - t; last = true; }

        if (fresh)
        {
            rhs<NMAX>(m, p, y, F0);
            if (analytic)
            {
                jacobian<NMAX>(m, p, y, F0, J, F);
            }
            else
            {
                for (int j = 0; j < N; ++j)
                {
                    const double scale = j < m.nSp ? 1e-3 : 1.0;
                    const double yj = y[j];
                    const double dj = 1.4901161193847656e-08*fmax(fabs(yj), scale);
                    y[j] = yj + dj;
                    rhs<NMAX>(m, p, y, F);
                    y[j] = yj;
                    for (int i = 0; i < N; ++i) J[i*NMAX + j] = (F[i] - F0[i])/dj;
                }
            }
            fresh = false;
        }
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j)
                W[i*NMAX + j] = (i == j ? 1/(gamma*hs) : 0.0) - J[i*NMAX + j];
        if (!luFactor<NMAX>(W, piv, N))
        {
            h = hs*minScale;
            if (h < 1e-300) return -1;
            continue;
        }

        for (int i = 0; i < N; ++i) k1[i] = F0[i];
        luSolve<NMAX>(W, piv, N, k1);

        for (int i = 0; i < N; ++i) yt[i] = y[i] + a21*k1[i];
        rhs<NMAX>(m, p, yt, F);
        for (int i = 0; i < N; ++i) k2[i] = F[i] + c21*k1[i]/hs;
        luSolve<NMAX>(W, piv, N, k2);

        for (int i = 0; i < N; ++i) yt[i] = y[i] + a31*k1[i] + a32*k2[i];
        rhs<NMAX>(m, p, yt, F);
        for (int i = 0; i < N; ++i) k3[i] = F[i] + (c31*k1[i] + c32*k2[i])/hs;
        luSolve<NMAX>(W, piv, N, k3);

        for (int i = 0; i < N; ++i) yt[i] = y[i] + a41*k1[i] + a42*k2[i] + a43*k3[i];
        rhs<NMAX>(m, p, yt, F);
        for (int i = 0; i < N; ++i) k4[i] = F[i] + (c41*k1[i] + c42*k2[i] + c43*k3[i])/hs;
        luSolve<NMAX>(W, piv, N, k4);

        for (int i = 0; i < N; ++i)
        {
            dy[i] = a51*k1[i] + a52*k2[i] + a53*k3[i] + a54*k4[i];
            yt[i] = y[i] + dy[i];
        }
        rhs<NMAX>(m, p, yt, F);
        for (int i = 0; i < N; ++i) k5[i] = F[i] + (c51*k1[i] + c52*k2[i] + c53*k3[i] + c54*k4[i])/hs;
        luSolve<NMAX>(W, piv, N, k5);

        for (int i = 0; i < N; ++i) { dy[i] += k5[i]; yt[i] = y[i] + dy[i]; }
        rhs<NMAX>(m, p, yt, F);
        // k1 is spent: the error stage goes into it
        for (int i = 0; i < N; ++i)
            k1[i] = F[i] + (c61*k1[i] + c62*k2[i] + c63*k3[i] + c64*k4[i] + c65*k5[i])/hs;
        luSolve<NMAX>(W, piv, N, k1);

        double err = 0;
        for (int i = 0; i < N; ++i)
        {
            yt[i] = y[i] + dy[i] + k1[i];
            const double sc = absTol + relTol*fmax(fabs(y[i]), fabs(yt[i]));
            err = fmax(err, fabs(k1[i])/sc);
        }
        const bool finite = isfinite(err) && yt[m.nSp] > 0;
        if (finite && err <= 1)
        {
            t = last ? dt : t + hs;
            for (int i = 0; i < N; ++i) y[i] = yt[i];
            const double hNew = err > pow(maxScale/safe, -1/alphaInc)
                ? fmin(fmax(safe*pow(err, -alphaInc), minScale), maxScale)*hs
                : safe*maxScale*hs;
            // A last step cut short to land on dt says little about the next one: keep the longer.
            h = (last && hs < h) ? fmax(h, hNew) : hNew;
            fresh = true;
        }
        else
        {
            h = hs*(finite ? fmax(safe*pow(err, -alphaDec), minScale) : minScale);
            if (h < 1e-300) return -1;
        }
    }
    return 1;
}

// state[cell]: 0 running, 1 done, -1 failed. Counts the cells still running into *running.
template<int NMAX>
__global__ void solveKernel
(
    Mech m, int nCells, const double* p, double* T, double* Y, const double* dt, double* dtChem,
    double* tCell, int* steps, int* state, double absTol, double relTol, int maxSteps, int budget,
    bool analytic, int method, int* running
)
{
    const int cell = blockIdx.x*blockDim.x + threadIdx.x;
    if (cell >= nCells || state[cell] != 0) return;
    const int n = m.nSp;
    double y[NMAX];
    for (int i = 0; i < n; ++i) y[i] = Y[(size_t)cell*n + i];
    y[n] = T[cell];
    double h = dtChem[cell], t = tCell[cell];
    int s = steps[cell];
    const int r = method == 1
        ? integrate<NMAX>(m, p[cell], y, dt[cell], t, h, s, absTol, relTol, maxSteps, budget, analytic)
        : integrateRodas<NMAX>(m, p[cell], y, dt[cell], t, h, s, absTol, relTol, maxSteps, budget, analytic);
    for (int i = 0; i < n; ++i) Y[(size_t)cell*n + i] = y[i];
    T[cell] = y[n];
    dtChem[cell] = h;
    tCell[cell] = t;
    steps[cell] = s;
    if (r != 0) state[cell] = r;
    else atomicAdd(running, 1);
}

struct Handle
{
    std::vector<double> W, nasa, reals, eff;
    std::vector<int> ints;
    Mech host{};
    Mech dev{};
    double *dW = nullptr, *dNasa = nullptr, *dReals = nullptr, *dEff = nullptr;
    int* dInts = nullptr;
    // Field buffers, grown as needed.
    int cap = 0;
    double *dP = nullptr, *dT = nullptr, *dY = nullptr, *dDt = nullptr, *dH = nullptr, *dTc = nullptr;
    int *dSteps = nullptr, *dState = nullptr;
    int* dFailed = nullptr;   // the running count of a launch
    int budget = 32;          // steps per launch, tuned to keep launches near a target time
};

std::vector<Handle*> handles;

Handle* get(int h)
{
    if (h <= 0 || h > (int)handles.size() || !handles[h - 1]) { fail("no such gpuchem handle"); return nullptr; }
    return handles[h - 1];
}

template<class T>
bool upload(T*& d, const std::vector<T>& v, const char* what)
{
    if (!cudaOk(cudaMalloc(&d, sizeof(T)*(v.empty() ? 1 : v.size())), what)) return false;
    return v.empty() || cudaOk(cudaMemcpy(d, v.data(), sizeof(T)*v.size(), cudaMemcpyHostToDevice), what);
}

void freeFields(Handle& H)
{
    cudaFree(H.dP); cudaFree(H.dT); cudaFree(H.dY); cudaFree(H.dDt); cudaFree(H.dH); cudaFree(H.dTc);
    cudaFree(H.dSteps); cudaFree(H.dState);
    H.dP = H.dT = H.dY = H.dDt = H.dH = H.dTc = nullptr;
    H.dSteps = H.dState = nullptr;
    H.cap = 0;
}

template<int NMAX>
void launch(const Handle& H, int nCells, double absTol, double relTol, int maxSteps, bool analytic,
            int method)
{
    // Local memory per thread is large; small blocks keep the occupancy sensible.
    const int block = NMAX <= 16 ? 64 : 32;
    solveKernel<NMAX><<<(nCells + block - 1)/block, block>>>
    (
        H.dev, nCells, H.dP, H.dT, H.dY, H.dDt, H.dH, H.dTc, H.dSteps, H.dState,
        absTol, relTol, maxSteps, H.budget, analytic, method, H.dFailed
    );
}

template<int NMAX>
int hostSolve
(
    const Mech& m, int nCells, const double* p, double* T, double* Y, const double* dt,
    double* dtChem, double absTol, double relTol, int maxSteps, bool analytic, int method
)
{
    int failed = 0;
    const int n = m.nSp;
    for (int cell = 0; cell < nCells; ++cell)
    {
        double y[NMAX];
        for (int i = 0; i < n; ++i) y[i] = Y[(size_t)cell*n + i];
        y[n] = T[cell];
        double h = dtChem[cell], t = 0;
        int steps = 0;
        const int r = method == 1
            ? integrate<NMAX>(m, p[cell], y, dt[cell], t, h, steps, absTol, relTol, maxSteps, maxSteps + 1, analytic)
            : integrateRodas<NMAX>(m, p[cell], y, dt[cell], t, h, steps, absTol, relTol, maxSteps, maxSteps + 1, analytic);
        if (r < 0)
            ++failed;
        for (int i = 0; i < n; ++i) Y[(size_t)cell*n + i] = y[i];
        T[cell] = y[n];
        dtChem[cell] = h;
    }
    return failed;
}

} // namespace


extern "C" {

const char* gpuchem_error(void) { return lastError.c_str(); }

int gpuchem_create
(
    int nSp, int nRx, const double* W, const double* nasa,
    const int* ints, const double* reals, const double* eff, double Pstd
)
{
    std::lock_guard<std::mutex> g(lock);
    lastError.clear();
    if (nSp < 1 || nSp + 1 > 64) { fail("gpuchem takes 1 to 63 species"); return 0; }
    if (nRx < 0) { fail("negative reaction count"); return 0; }
    for (int r = 0; r < nRx; ++r)
    {
        const int* I = ints + GPUCHEM_RXI*r;
        if (I[0] < 0 || I[0] > 3 || I[1] < 0 || I[1] > 2 || I[2] < 0 || I[2] > GPUCHEM_MAXSIDE
         || I[3] < 0 || I[3] > GPUCHEM_MAXSIDE)
        {
            fail("reaction " + std::to_string(r) + " has an unknown kind or too many species");
            return 0;
        }
        for (int s = 0; s < I[2]; ++s) if (I[4 + s] < 0 || I[4 + s] >= nSp) { fail("bad species index"); return 0; }
        for (int s = 0; s < I[3]; ++s) if (I[10 + s] < 0 || I[10 + s] >= nSp) { fail("bad species index"); return 0; }
    }
    Handle* H = new Handle;
    H->W.assign(W, W + nSp);
    H->nasa.assign(nasa, nasa + 15*nSp);
    H->ints.assign(ints, ints + GPUCHEM_RXI*nRx);
    H->reals.assign(reals, reals + GPUCHEM_RXD*nRx);
    H->eff.assign(eff, eff + (size_t)nSp*nRx);
    H->host = Mech{nSp, nRx, H->W.data(), H->nasa.data(), H->ints.data(), H->reals.data(), H->eff.data(), Pstd};
    int dev = 0;
    if (cudaGetDeviceCount(&dev) == cudaSuccess && dev > 0)
    {
        if (!upload(H->dW, H->W, "W") || !upload(H->dNasa, H->nasa, "nasa") || !upload(H->dInts, H->ints, "ints")
         || !upload(H->dReals, H->reals, "reals") || !upload(H->dEff, H->eff, "eff")
         || !cudaOk(cudaMalloc(&H->dFailed, sizeof(int)), "failed"))
        {
            delete H;
            return 0;
        }
        H->dev = Mech{nSp, nRx, H->dW, H->dNasa, H->dInts, H->dReals, H->dEff, Pstd};
    }
    handles.push_back(H);
    return (int)handles.size();
}

void gpuchem_destroy(int handle)
{
    std::lock_guard<std::mutex> g(lock);
    Handle* H = get(handle);
    if (!H) return;
    freeFields(*H);
    cudaFree(H->dW); cudaFree(H->dNasa); cudaFree(H->dInts); cudaFree(H->dReals); cudaFree(H->dEff);
    cudaFree(H->dFailed);
    delete H;
    handles[handle - 1] = nullptr;
}

int gpuchem_solve
(
    int handle, int nCells, const double* p, double* T, double* Y, const double* dt,
    double* dtChem, double absTol, double relTol, int maxSteps, int onCpu
)
{
    std::lock_guard<std::mutex> g(lock);
    lastError.clear();
    Handle* H = get(handle);
    if (!H) return -1;
    if (nCells <= 0) return 0;
    const int n = H->host.nSp, N = n + 1;
    const bool analytic = !(onCpu & 2);
    const int method = (onCpu & 4) ? 1 : 0;
    if ((onCpu & 1) || !H->dW)
    {
        if (N <= 16) return hostSolve<16>(H->host, nCells, p, T, Y, dt, dtChem, absTol, relTol, maxSteps, analytic, method);
        if (N <= 32) return hostSolve<32>(H->host, nCells, p, T, Y, dt, dtChem, absTol, relTol, maxSteps, analytic, method);
        return hostSolve<64>(H->host, nCells, p, T, Y, dt, dtChem, absTol, relTol, maxSteps, analytic, method);
    }
    if (nCells > H->cap)
    {
        freeFields(*H);
        const size_t c = (size_t)nCells;
        if (!cudaOk(cudaMalloc(&H->dP, c*8), "p") || !cudaOk(cudaMalloc(&H->dT, c*8), "T")
         || !cudaOk(cudaMalloc(&H->dY, c*n*8), "Y") || !cudaOk(cudaMalloc(&H->dDt, c*8), "dt")
         || !cudaOk(cudaMalloc(&H->dH, c*8), "dtChem") || !cudaOk(cudaMalloc(&H->dTc, c*8), "t")
         || !cudaOk(cudaMalloc(&H->dSteps, c*4), "steps") || !cudaOk(cudaMalloc(&H->dState, c*4), "state"))
        {
            freeFields(*H);
            return -1;
        }
        H->cap = nCells;
    }
    const size_t c = (size_t)nCells;
    if (!cudaOk(cudaMemcpy(H->dP, p, c*8, cudaMemcpyHostToDevice), "copy p")
     || !cudaOk(cudaMemcpy(H->dT, T, c*8, cudaMemcpyHostToDevice), "copy T")
     || !cudaOk(cudaMemcpy(H->dY, Y, c*n*8, cudaMemcpyHostToDevice), "copy Y")
     || !cudaOk(cudaMemcpy(H->dDt, dt, c*8, cudaMemcpyHostToDevice), "copy dt")
     || !cudaOk(cudaMemcpy(H->dH, dtChem, c*8, cudaMemcpyHostToDevice), "copy dtChem")
     || !cudaOk(cudaMemset(H->dTc, 0, c*8), "reset t") || !cudaOk(cudaMemset(H->dSteps, 0, c*4), "reset steps")
     || !cudaOk(cudaMemset(H->dState, 0, c*4), "reset state"))
        return -1;
    // Relaunch until every cell is done, each launch kept near targetSeconds.
    const double targetSeconds = 0.2;
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (;;)
    {
        int running = 0;
        if (!cudaOk(cudaMemset(H->dFailed, 0, sizeof(int)), "reset running")) return -1;
        cudaEventRecord(e0);
        if (N <= 16) launch<16>(*H, nCells, absTol, relTol, maxSteps, analytic, method);
        else if (N <= 32) launch<32>(*H, nCells, absTol, relTol, maxSteps, analytic, method);
        else launch<64>(*H, nCells, absTol, relTol, maxSteps, analytic, method);
        cudaEventRecord(e1);
        if (!cudaOk(cudaGetLastError(), "launch") || !cudaOk(cudaEventSynchronize(e1), "solve")) return -1;
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        if (!cudaOk(cudaMemcpy(&running, H->dFailed, sizeof(int), cudaMemcpyDeviceToHost), "running")) return -1;
        const double scale = ms > 0 ? targetSeconds*1e3/ms : 4.0;
        H->budget = (int)fmax(4.0, fmin(100000.0, H->budget*fmin(4.0, fmax(0.25, scale))));
        if (running == 0) break;
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    std::vector<int> state(nCells);
    if (!cudaOk(cudaMemcpy(T, H->dT, c*8, cudaMemcpyDeviceToHost), "copy T back")
     || !cudaOk(cudaMemcpy(Y, H->dY, c*n*8, cudaMemcpyDeviceToHost), "copy Y back")
     || !cudaOk(cudaMemcpy(dtChem, H->dH, c*8, cudaMemcpyDeviceToHost), "copy dtChem back")
     || !cudaOk(cudaMemcpy(state.data(), H->dState, c*4, cudaMemcpyDeviceToHost), "copy state"))
        return -1;
    int failed = 0;
    for (int s : state) failed += s < 0;
    return failed;
}

int gpuchem_rates(int handle, double p, double T, const double* Y, double* dYdt, double* dTdt)
{
    std::lock_guard<std::mutex> g(lock);
    Handle* H = get(handle);
    if (!H) return -1;
    const int n = H->host.nSp;
    double y[64], f[64];
    for (int i = 0; i < n; ++i) y[i] = Y[i];
    y[n] = T;
    rhs<64>(H->host, p, y, f);
    for (int i = 0; i < n; ++i) dYdt[i] = f[i];
    *dTdt = f[n];
    return 0;
}

} // extern "C"

extern "C" GPUCHEM_API int gpuchem_jacobian(int handle, double p, const double* y, double* Jan, double* Jfd)
{
    Handle* H = get(handle);
    if (!H) return -1;
    const int N = H->host.nSp + 1;
    double yy[64], F0[64], F1[64], A[64*64];
    for (int i = 0; i < N; ++i) yy[i] = y[i];
    rhs<64>(H->host, p, yy, F0);
    jacobian<64>(H->host, p, yy, F0, A, F1);
    for (int i = 0; i < N; ++i) for (int j = 0; j < N; ++j) Jan[i*N + j] = A[i*64 + j];
    for (int j = 0; j < N; ++j)
    {
        const double dj = 1e-6*fmax(fabs(yy[j]), j < N - 1 ? 1e-6 : 1.0);
        const double yj = yy[j];
        yy[j] = yj + dj; rhs<64>(H->host, p, yy, F1);
        double F2[64]; yy[j] = yj - dj; rhs<64>(H->host, p, yy, F2); yy[j] = yj;
        for (int i = 0; i < N; ++i) Jfd[i*N + j] = (F1[i] - F2[i])/(2*dj);
    }
    return 0;
}
