/*---------------------------------------------------------------------------*\
  =========                 |
  \\      /  F ield         | coupledSimpleFoam
   \\    /   O peration     | Fully coupled steady incompressible p-U solver
    \\  /    A nd           | for OpenFOAM
     \\/     M anipulation  |
-------------------------------------------------------------------------------
Copyright
    Copyright (C) 2026 dhanninacs
License
    This file is part of coupledSimpleFoam, a solver application for OpenFOAM.

    coupledSimpleFoam is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by the
    Free Software Foundation, either version 3 of the License, or (at your
    option) any later version.

    coupledSimpleFoam is distributed in the hope that it will be useful, but
    WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY
    or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License
    for more details.

    You should have received a copy of the GNU General Public License along
    with coupledSimpleFoam.  If not, see <http://www.gnu.org/licenses/>.

Description
    blockAmg: an aggregation-AMG preconditioner for systems of 4x4 blocks (the
    coupled p-U system: Ux, Uy, Uz, p per cell), for the CPU.  A port of the
    block solver in gpuSimpleFoam (gsBlockAmg.cuh):

    - Aggregation: greedy pairwise matching on a scalar strength matrix taken
      from the pressure-pressure entry of each block (relative to the row's
      diagonal block, averaged over the two directions so that one-way upwind
      couplings still pair), Options::passes per level (petscCoupledSolver
      uses three); piecewise-constant
      prolongation of whole blocks; Galerkin coarse blocks (sums of fine
      blocks).
    - K-cycle on the coarse levels: two GCR steps per coarse solve instead of
      one V-cycle, which keeps plain aggregation from degrading with depth.
    - The cycle runs in single precision, smoothing with weighted block
      Jacobi (the inverse of each 4x4 diagonal block); the coarsest level is
      inverted exactly.  The Krylov iteration around it (PETSc's) is in
      double precision.  The input is scaled to unit RMS so that the float
      inner products of the K-cycle do not underflow near convergence.
    - setup() builds the hierarchy; refresh() recomputes the values only.
    - Where no off-diagonal block couples velocity components, those blocks
      are stored as 10 floats instead of 16 (the cycle is memory-bound).

    No OpenFOAM or PETSc types: plain C++ with OpenMP.  Matrix: block CSR,
    rowPtr (n+1), col (nnz), val (16 per entry, row-major).

\*---------------------------------------------------------------------------*/

#ifndef blockAmg_H
#define blockAmg_H

#include <vector>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <chrono>

namespace cbamg
{

struct Options
{
    int sweeps = 2;            //!< block-Jacobi sweeps before and after the coarse correction
    float omega = 0.8f;        //!< block-Jacobi weight
    int passes = 2;            //!< pairwise passes per level (aggregates of about 2^passes)
    int coarseMax = 128;       //!< stop coarsening at or below this many block rows
    int maxLevels = 25;
    int coarseSweeps = 30;     //!< coarsest level above denseMax: block-Jacobi sweeps
    int denseMax = 256;        //!< block rows up to which the coarsest level is inverted
    double matchBeta = 0.5;    //!< a neighbour is a candidate at >= beta times the strongest
    int kcycleLevels = -1;     //!< K-cycle on coarse levels 1..kcycleLevels; -1: all
    int strengthComponent = 3; //!< aggregate on this block component (3: pressure)
    bool verbose = false;
    bool compact = true;       //!< 10-float off-diagonal blocks where the matrix allows
};


class Solver
{
    struct Level
    {
        int n = 0, nnz = 0;
        std::vector<int> rowPtr, col;
        std::vector<double> vd;           //!< 16 per entry
        std::vector<int> dpos;
        std::vector<float> vf, winv;
        //- Compact storage when every off-diagonal block is
        //  [ax 0 0 gx; 0 ay 0 gy; 0 0 az gz; dx dy dz r] (no velocity
        //  cross-coupling): 10 floats per entry instead of 16, the
        //  diagonal blocks in full beside them.  The cycle is
        //  memory-bound, so this is what it saves.
        bool compact = false;
        std::vector<float> vc, dg;
        std::vector<int> agg;             //!< fine row -> coarse row
        std::vector<int> map;             //!< fine entry -> coarse entry
        std::vector<int> memPtr, mem;     //!< coarse row -> its fine rows (CSR)
        std::vector<float> x, t, b, r, ke, kw;
    };

    Options opt_;
    std::vector<Level> lv_;
    std::vector<float> dense_;
    std::vector<double> tIncl_;   //!< inclusive seconds per level
    int kLevels_ = 0;

    // ---------------------------------------------------------------- setup

    static void diagPos(Level& L)
    {
        L.dpos.assign(L.n, -1);
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < L.n; i++)
        {
            for (int k = L.rowPtr[i]; k < L.rowPtr[i+1]; k++)
            {
                if (L.col[k] == i) { L.dpos[i] = k; break; }
            }
        }
    }

    //- Symmetric scalar strength s_ij = (w_ij + w_ji)/2, w_ij = |A_ij[c][c]|/|D_i[c][c]|
    std::vector<double> strength(const Level& L) const
    {
        const int c = opt_.strengthComponent;
        std::vector<double> w(L.nnz, 0.0), s(L.nnz, 0.0);
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < L.n; i++)
        {
            const int dp = L.dpos[i];
            double inv[4] = {0, 0, 0, 0};
            if (dp >= 0)
            {
                for (int p = 0; p < 4; p++)
                {
                    const double a = std::fabs(L.vd[16*size_t(dp) + 5*p]);
                    inv[p] = a > 0 ? 1/a : 0;
                }
            }
            for (int k = L.rowPtr[i]; k < L.rowPtr[i+1]; k++)
            {
                if (L.col[k] == i) continue;
                const double* a = &L.vd[16*size_t(k)];
                double v = 0;
                if (c >= 0 && c < 4) v = std::fabs(a[5*c])*inv[c];
                else for (int p = 0; p < 4; p++) v += 0.25*std::fabs(a[5*p])*inv[p];
                w[k] = v;
            }
        }
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < L.n; i++)
        {
            for (int k = L.rowPtr[i]; k < L.rowPtr[i+1]; k++)
            {
                const int j = L.col[k];
                if (j == i) continue;
                double wji = 0;
                for (int m = L.rowPtr[j]; m < L.rowPtr[j+1]; m++)
                {
                    if (L.col[m] == i) { wji = w[m]; break; }
                }
                s[k] = 0.5*(w[k] + wji);
            }
        }
        return s;
    }

    //- One greedy pairwise pass on a scalar strength matrix (rowPtr, col, s):
    //  each unaggregated row pairs with its strongest unaggregated neighbour
    //  among those at >= beta times its strongest coupling; a row left
    //  without one joins the aggregate of its strongest neighbour, else
    //  stays alone.  Returns the number of aggregates.
    int pairwise
    (
        const int n, const std::vector<int>& rp, const std::vector<int>& cl,
        const std::vector<double>& s, std::vector<int>& agg
    ) const
    {
        agg.assign(n, -1);
        int nc = 0;
        std::vector<char> late(n, 0);
        for (int i = 0; i < n; i++)
        {
            if (agg[i] >= 0) continue;
            double smax = 0;
            for (int k = rp[i]; k < rp[i+1]; k++) smax = std::max(smax, s[k]);
            int best = -1;
            double bs = 0;
            if (smax > 0)
            {
                for (int k = rp[i]; k < rp[i+1]; k++)
                {
                    const int j = cl[k];
                    if (j == i || agg[j] >= 0) continue;
                    if (s[k] >= opt_.matchBeta*smax && s[k] > bs) { bs = s[k]; best = j; }
                }
            }
            if (best >= 0)
            {
                agg[i] = agg[best] = nc++;
            }
            else
            {
                late[i] = 1;
            }
        }
        for (int i = 0; i < n; i++)
        {
            if (!late[i]) continue;
            double smax = 0;
            int best = -1;
            for (int k = rp[i]; k < rp[i+1]; k++)
            {
                const int j = cl[k];
                if (j == i || late[j] || agg[j] < 0) continue;
                if (s[k] > smax) { smax = s[k]; best = j; }
            }
            agg[i] = best >= 0 ? agg[best] : nc++;
            late[i] = 0;
        }
        return nc;
    }

    //- Coarse block-CSR structure of aggregation agg (nc rows), the fine
    //  entry -> coarse entry map, and the member lists
    static void coarsen
    (
        const int n, const std::vector<int>& rp, const std::vector<int>& cl,
        const std::vector<int>& agg, const int nc,
        std::vector<int>& memPtr, std::vector<int>& mem,
        std::vector<int>& crp, std::vector<int>& ccl, std::vector<int>& map
    )
    {
        memPtr.assign(nc + 1, 0);
        for (int i = 0; i < n; i++) memPtr[agg[i] + 1]++;
        for (int I = 0; I < nc; I++) memPtr[I+1] += memPtr[I];
        mem.assign(n, 0);
        {
            std::vector<int> fill(memPtr.begin(), memPtr.end() - 1);
            for (int i = 0; i < n; i++) mem[fill[agg[i]]++] = i;
        }
        std::vector<std::vector<int>> rows(nc);
        #pragma omp parallel for schedule(dynamic, 256)
        for (int I = 0; I < nc; I++)
        {
            std::vector<int>& r = rows[I];
            for (int q = memPtr[I]; q < memPtr[I+1]; q++)
            {
                const int i = mem[q];
                for (int k = rp[i]; k < rp[i+1]; k++) r.push_back(agg[cl[k]]);
            }
            std::sort(r.begin(), r.end());
            r.erase(std::unique(r.begin(), r.end()), r.end());
        }
        crp.assign(nc + 1, 0);
        for (int I = 0; I < nc; I++) crp[I+1] = crp[I] + int(rows[I].size());
        ccl.resize(crp[nc]);
        map.assign(rp[n], -1);
        #pragma omp parallel for schedule(dynamic, 256)
        for (int I = 0; I < nc; I++)
        {
            const std::vector<int>& r = rows[I];
            std::copy(r.begin(), r.end(), ccl.begin() + crp[I]);
            for (int q = memPtr[I]; q < memPtr[I+1]; q++)
            {
                const int i = mem[q];
                for (int k = rp[i]; k < rp[i+1]; k++)
                {
                    const int J = agg[cl[k]];
                    map[k] = crp[I] + int(std::lower_bound(r.begin(), r.end(), J) - r.begin());
                }
            }
        }
    }

    void galerkin(const int l)
    {
        const Level& F = lv_[l];
        Level& C = lv_[l+1];
        #pragma omp parallel for schedule(dynamic, 256)
        for (int I = 0; I < C.n; I++)
        {
            double* c0 = &C.vd[16*size_t(C.rowPtr[I])];
            std::fill(c0, c0 + 16*size_t(C.rowPtr[I+1] - C.rowPtr[I]), 0.0);
            for (int q = F.memPtr[I]; q < F.memPtr[I+1]; q++)
            {
                const int i = F.mem[q];
                for (int k = F.rowPtr[i]; k < F.rowPtr[i+1]; k++)
                {
                    double* c = &C.vd[16*size_t(F.map[k])];
                    const double* f = &F.vd[16*size_t(k)];
                    for (int e = 0; e < 16; e++) c[e] += f[e];
                }
            }
        }
    }

    //- A pressure row with no off-diagonal coupling (the pinned reference
    //  cell: an identity row among entries orders of magnitude smaller) gets
    //  the mean pressure diagonal instead, so that it neither dominates the
    //  float cycle nor its aggregate's coarse row.  The preconditioner only;
    //  the Krylov iteration around it uses the true matrix.
    static void fixLonely(Level& L)
    {
        std::vector<char> lonelyP(L.n, 0);
        double sumP = 0;
        long cntP = 0;
        #pragma omp parallel for schedule(static) reduction(+:sumP,cntP)
        for (int i = 0; i < L.n; i++)
        {
            if (L.dpos[i] < 0) continue;
            bool coupled = false;
            for (int k = L.rowPtr[i]; k < L.rowPtr[i+1] && !coupled; k++)
            {
                const double* a = &L.vd[16*size_t(k)];
                for (int q = 0; q < 4; q++)
                {
                    if (k == L.dpos[i] && q == 3) continue;
                    if (a[12 + q] != 0) { coupled = true; break; }
                }
            }
            if (!coupled) lonelyP[i] = 1;
            else { sumP += std::fabs(L.vd[16*size_t(L.dpos[i]) + 15]); cntP++; }
        }
        const double meanP = cntP ? sumP/cntP : 1.0;
        for (int i = 0; i < L.n; i++)
        {
            if (lonelyP[i]) L.vd[16*size_t(L.dpos[i]) + 15] = meanP;
        }
    }

    //- Float values and omega times the inverse of each diagonal block
    void prep(Level& L)
    {
        L.winv.assign(16*size_t(L.n), 0.0f);
        bool compact = opt_.compact;
        for (int i = 0; i < L.n && compact; i++)
            for (int k = L.rowPtr[i]; k < L.rowPtr[i+1]; k++)
            {
                if (k == L.dpos[i]) continue;
                const double* b = &L.vd[16*size_t(k)];
                if (b[1] != 0 || b[2] != 0 || b[4] != 0 || b[6] != 0 || b[8] != 0 || b[9] != 0) { compact = false; break; }
            }
        L.compact = compact;
        if (compact)
        {
            L.vf.clear(); L.vf.shrink_to_fit();
            L.vc.resize(10*size_t(L.nnz));
            L.dg.resize(16*size_t(L.n));
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < L.n; i++)
            {
                for (int k = L.rowPtr[i]; k < L.rowPtr[i+1]; k++)
                {
                    const double* b = &L.vd[16*size_t(k)];
                    float* c = &L.vc[10*size_t(k)];
                    if (k == L.dpos[i])
                    {
                        for (int e = 0; e < 16; e++) L.dg[16*size_t(i) + e] = float(b[e]);
                        for (int e = 0; e < 10; e++) c[e] = 0;
                        continue;
                    }
                    c[0] = float(b[0]); c[1] = float(b[5]); c[2] = float(b[10]);
                    c[3] = float(b[3]); c[4] = float(b[7]); c[5] = float(b[11]);
                    c[6] = float(b[12]); c[7] = float(b[13]); c[8] = float(b[14]); c[9] = float(b[15]);
                }
            }
        }
        else
        {
            L.vc.clear(); L.dg.clear();
            L.vf.resize(16*size_t(L.nnz));
            #pragma omp parallel for schedule(static)
            for (size_t t = 0; t < L.vd.size(); t++) L.vf[t] = float(L.vd[t]);
        }

        #pragma omp parallel for schedule(static)
        for (int i = 0; i < L.n; i++)
        {
            if (L.dpos[i] < 0) continue;
            double a[4][8];
            const double* d = &L.vd[16*size_t(L.dpos[i])];
            for (int p = 0; p < 4; p++)
            {
                for (int q = 0; q < 4; q++) { a[p][q] = d[4*p + q]; a[p][q+4] = p == q ? 1 : 0; }
            }
            bool ok = true;
            for (int c = 0; c < 4 && ok; c++)
            {
                int piv = c;
                for (int r = c + 1; r < 4; r++) if (std::fabs(a[r][c]) > std::fabs(a[piv][c])) piv = r;
                if (a[piv][c] == 0) { ok = false; break; }
                if (piv != c) for (int q = 0; q < 8; q++) std::swap(a[c][q], a[piv][q]);
                const double f = 1/a[c][c];
                for (int q = 0; q < 8; q++) a[c][q] *= f;
                for (int r = 0; r < 4; r++)
                {
                    if (r == c) continue;
                    const double m = a[r][c];
                    if (m != 0) for (int q = 0; q < 8; q++) a[r][q] -= m*a[c][q];
                }
            }
            if (!ok) continue;
            for (int p = 0; p < 4; p++)
                for (int q = 0; q < 4; q++)
                    L.winv[16*size_t(i) + 4*p + q] = float(opt_.omega*a[p][q+4]);
        }
    }

    void invertCoarsest()
    {
        const Level& C = lv_.back();
        const int n = 4*C.n;
        std::vector<double> A(size_t(n)*n, 0.0), I(size_t(n)*n, 0.0);
        for (int i = 0; i < C.n; i++)
            for (int k = C.rowPtr[i]; k < C.rowPtr[i+1]; k++)
                for (int p = 0; p < 4; p++)
                    for (int q = 0; q < 4; q++)
                        A[size_t(4*i + p)*n + 4*C.col[k] + q] = C.vd[16*size_t(k) + 4*p + q];
        double dmax = 0;
        for (int i = 0; i < n; i++) { I[size_t(i)*n + i] = 1; dmax = std::max(dmax, std::fabs(A[size_t(i)*n + i])); }
        std::vector<char> dead(n, 0);
        for (int k = 0; k < n; k++)
        {
            int piv = k;
            for (int i = k + 1; i < n; i++) if (std::fabs(A[size_t(i)*n + k]) > std::fabs(A[size_t(piv)*n + k])) piv = i;
            if (std::fabs(A[size_t(piv)*n + k]) <= 1e-13*dmax) { dead[k] = 1; continue; }
            if (piv != k)
            {
                for (int j = 0; j < n; j++)
                {
                    std::swap(A[size_t(k)*n + j], A[size_t(piv)*n + j]);
                    std::swap(I[size_t(k)*n + j], I[size_t(piv)*n + j]);
                }
            }
            const double d = 1/A[size_t(k)*n + k];
            for (int j = 0; j < n; j++) { A[size_t(k)*n + j] *= d; I[size_t(k)*n + j] *= d; }
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < n; i++)
            {
                if (i == k) continue;
                const double m = A[size_t(i)*n + k];
                if (m == 0) continue;
                for (int j = 0; j < n; j++) { A[size_t(i)*n + j] -= m*A[size_t(k)*n + j]; I[size_t(i)*n + j] -= m*I[size_t(k)*n + j]; }
            }
        }
        dense_.assign(size_t(n)*n, 0.0f);
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                dense_[size_t(i)*n + j] = (dead[i] || dead[j]) ? 0.0f : float(I[size_t(i)*n + j]);
    }

    // ---------------------------------------------------------------- cycle

    //- s = (A x)_i
    static inline void rowAx(const Level& L, const int i, const float* x, float s[4])
    {
        s[0] = s[1] = s[2] = s[3] = 0;
        if (L.compact)
        {
            const float* d = &L.dg[16*size_t(i)];
            const float* xi = x + 4*size_t(i);
            for (int p = 0; p < 4; p++)
                s[p] = d[4*p]*xi[0] + d[4*p+1]*xi[1] + d[4*p+2]*xi[2] + d[4*p+3]*xi[3];
            for (int k = L.rowPtr[i]; k < L.rowPtr[i+1]; k++)
            {
                const float* c = &L.vc[10*size_t(k)];
                const float* xj = x + 4*size_t(L.col[k]);
                s[0] += c[0]*xj[0] + c[3]*xj[3];
                s[1] += c[1]*xj[1] + c[4]*xj[3];
                s[2] += c[2]*xj[2] + c[5]*xj[3];
                s[3] += c[6]*xj[0] + c[7]*xj[1] + c[8]*xj[2] + c[9]*xj[3];
            }
            return;
        }
        for (int k = L.rowPtr[i]; k < L.rowPtr[i+1]; k++)
        {
            const float* a = &L.vf[16*size_t(k)];
            const float* xj = x + 4*size_t(L.col[k]);
            for (int p = 0; p < 4; p++)
                s[p] += a[4*p]*xj[0] + a[4*p+1]*xj[1] + a[4*p+2]*xj[2] + a[4*p+3]*xj[3];
        }
    }

    //- xo = x + W (b - A x); x == nullptr: xo = W b
    static void jacobi(const Level& L, const float* b, const float* x, float* xo)
    {
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < L.n; i++)
        {
            float r[4] = {b[4*i], b[4*i+1], b[4*i+2], b[4*i+3]};
            if (x)
            {
                float s[4];
                rowAx(L, i, x, s);
                for (int p = 0; p < 4; p++) r[p] -= s[p];
            }
            const float* w = &L.winv[16*size_t(i)];
            for (int p = 0; p < 4; p++)
            {
                const float dx = w[4*p]*r[0] + w[4*p+1]*r[1] + w[4*p+2]*r[2] + w[4*p+3]*r[3];
                xo[4*i + p] = (x ? x[4*i + p] : 0.0f) + dx;
            }
        }
    }

    //- y = A x (float)
    static void spmvF(const Level& L, const float* x, float* y)
    {
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < L.n; i++)
        {
            float s[4];
            rowAx(L, i, x, s);
            for (int p = 0; p < 4; p++) y[4*i + p] = s[p];
        }
    }

    //- bc = R (b - A x)
    static void resRestrict(const Level& F, const float* b, const float* x, float* r, float* bc, const int nc)
    {
        spmvF(F, x, r);
        #pragma omp parallel for schedule(static)
        for (int I = 0; I < nc; I++)
        {
            float s[4] = {0, 0, 0, 0};
            for (int q = F.memPtr[I]; q < F.memPtr[I+1]; q++)
            {
                const int i = F.mem[q];
                for (int p = 0; p < 4; p++) s[p] += b[4*i + p] - r[4*i + p];
            }
            for (int p = 0; p < 4; p++) bc[4*I + p] = s[p];
        }
    }

    static double dotF(const int n, const float* a, const float* b)
    {
        double s = 0;
        #pragma omp parallel for schedule(static) reduction(+:s)
        for (int i = 0; i < n; i++) s += double(a[i])*b[i];
        return s;
    }

    void vcycle(const int l)
    {
        const auto t0 = std::chrono::steady_clock::now();
        vcycleBody(l);
        if (tIncl_.size() < lv_.size()) tIncl_.assign(lv_.size(), 0.0);
        tIncl_[l] += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }

    void vcycleBody(const int l)
    {
        Level& L = lv_[l];
        const int n4 = 4*L.n;
        if (l + 1 == int(lv_.size()))
        {
            if (!dense_.empty())
            {
                #pragma omp parallel for schedule(static)
                for (int i = 0; i < n4; i++)
                {
                    const float* a = &dense_[size_t(i)*n4];
                    float s = 0;
                    for (int j = 0; j < n4; j++) s += a[j]*L.b[j];
                    L.x[i] = s;
                }
            }
            else
            {
                jacobi(L, L.b.data(), nullptr, L.x.data());
                for (int s = 1; s < opt_.coarseSweeps; s++)
                {
                    jacobi(L, L.b.data(), L.x.data(), L.t.data());
                    std::swap(L.x, L.t);
                }
            }
            return;
        }
        Level& C = lv_[l+1];
        jacobi(L, L.b.data(), nullptr, L.x.data());
        for (int s = 1; s < opt_.sweeps; s++)
        {
            jacobi(L, L.b.data(), L.x.data(), L.t.data());
            std::swap(L.x, L.t);
        }
        resRestrict(L, L.b.data(), L.x.data(), L.r.data(), C.b.data(), C.n);
        if (l + 1 <= kLevels_ && l + 2 < int(lv_.size()))
        {
            // K-cycle: two GCR steps on the coarse system with V-cycles
            const int m = 4*C.n;
            vcycle(l + 1);
            std::copy(C.x.begin(), C.x.end(), C.ke.begin());
            spmvF(C, C.x.data(), C.kw.data());
            const double s0 = dotF(m, C.kw.data(), C.kw.data());
            const double s1 = dotF(m, C.kw.data(), C.b.data());
            const float a1 = s0 > 0 ? float(s1/s0) : 0.0f;
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < m; i++) C.b[i] -= a1*C.kw[i];
            vcycle(l + 1);
            spmvF(C, C.x.data(), C.t.data());
            const double s2 = dotF(m, C.t.data(), C.kw.data());
            const double s3 = dotF(m, C.t.data(), C.b.data());
            const double s4 = dotF(m, C.t.data(), C.t.data());
            const double beta = s0 > 0 ? s2/s0 : 0;
            const double den = s4 - (s0 > 0 ? s2*s2/s0 : 0);
            const double a2 = den > 1e-6*s4 ? s3/den : 0;
            const float c1 = float(double(a1) - a2*beta), c2 = float(a2);
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < m; i++) C.x[i] = c1*C.ke[i] + c2*C.x[i];
        }
        else
        {
            vcycle(l + 1);
        }
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < L.n; i++)
        {
            const int I = L.agg[i];
            for (int p = 0; p < 4; p++) L.x[4*i + p] += C.x[4*I + p];
        }
        for (int s = 0; s < std::max(1, opt_.sweeps); s++)
        {
            jacobi(L, L.b.data(), L.x.data(), L.t.data());
            std::swap(L.x, L.t);
        }
    }

public:

    explicit Solver(const Options& o = Options()) : opt_(o) {}

    int levels() const { return int(lv_.size()); }
    int rows(const int l) const { return lv_[l].n; }
    bool ready() const { return !lv_.empty(); }
    void report() const
    {
        std::fprintf(stderr, "blockAmg: inclusive s per level:");
        for (double t : tIncl_) std::fprintf(stderr, " %.3f", t);
        std::fprintf(stderr, "\n");
    }

    int nnz0() const { return lv_.empty() ? 0 : lv_[0].nnz; }

    //- Fine row -> coarsest-level row
    std::vector<int> coarsestMap() const
    {
        std::vector<int> m(lv_[0].n);
        for (int i = 0; i < lv_[0].n; i++)
        {
            int j = i;
            for (size_t l = 0; l + 1 < lv_.size(); l++) j = lv_[l].agg[j];
            m[i] = j;
        }
        return m;
    }

    //- Fine-level values (16 per entry), to be filled before refresh()
    double* values() { return lv_.empty() ? nullptr : lv_[0].vd.data(); }

    //- Build the hierarchy of block CSR (n block rows); val may be null if
    //  values() is filled before the first refresh()
    void setup(const int n, const std::vector<int>& rowPtr, const std::vector<int>& col, const double* val)
    {
        lv_.clear();
        dense_.clear();
        Level L0;
        L0.n = n;
        L0.nnz = rowPtr[n];
        L0.rowPtr = rowPtr;
        L0.col = col;
        L0.vd.assign(16*size_t(L0.nnz), 0.0);
        if (val) std::memcpy(L0.vd.data(), val, L0.vd.size()*sizeof(double));
        lv_.push_back(std::move(L0));
        diagPos(lv_[0]);

        while (lv_.back().n > opt_.coarseMax && int(lv_.size()) < opt_.maxLevels)
        {
            Level& F = lv_.back();
            std::vector<double> s = strength(F);
            std::vector<int> rp = F.rowPtr, cl = F.col, comp;
            int nCur = F.n;
            for (int pass = 0; pass < opt_.passes; pass++)
            {
                std::vector<int> a;
                const int nNew = pairwise(nCur, rp, cl, s, a);
                if (comp.empty()) comp = a;
                else for (int i = 0; i < F.n; i++) comp[i] = a[comp[i]];
                if (pass + 1 < opt_.passes)
                {
                    std::vector<int> mp, mm, crp, ccl, map;
                    coarsen(nCur, rp, cl, a, nNew, mp, mm, crp, ccl, map);
                    std::vector<double> cs(crp[nNew], 0.0);
                    for (size_t k = 0; k < map.size(); k++) cs[map[k]] += s[k];
                    for (int I = 0; I < nNew; I++)
                        for (int k = crp[I]; k < crp[I+1]; k++)
                            if (ccl[k] == I) cs[k] = 0;
                    rp.swap(crp); cl.swap(ccl); s.swap(cs);
                }
                nCur = nNew;
            }
            const int nc = nCur;
            if (nc > 0.8*F.n || nc < 1) break;
            Level C;
            C.n = nc;
            F.agg = comp;
            coarsen(F.n, F.rowPtr, F.col, F.agg, nc, F.memPtr, F.mem, C.rowPtr, C.col, F.map);
            C.nnz = C.rowPtr[nc];
            C.vd.assign(16*size_t(C.nnz), 0.0);
            lv_.push_back(std::move(C));
            galerkin(int(lv_.size()) - 2);
            diagPos(lv_.back());
        }
        for (Level& L : lv_)
        {
            L.x.assign(4*size_t(L.n), 0.0f);
            L.t.assign(4*size_t(L.n), 0.0f);
            L.b.assign(4*size_t(L.n), 0.0f);
            L.r.assign(4*size_t(L.n), 0.0f);
        }
        for (size_t l = 1; l + 1 < lv_.size(); l++)
        {
            lv_[l].ke.assign(4*size_t(lv_[l].n), 0.0f);
            lv_[l].kw.assign(4*size_t(lv_[l].n), 0.0f);
        }
        kLevels_ = opt_.kcycleLevels >= 0 ? opt_.kcycleLevels : int(lv_.size());
        if (opt_.verbose)
        {
            std::fprintf(stderr, "blockAmg: %d levels (rows/nnz):", levels());
            for (const Level& L : lv_) std::fprintf(stderr, " %d/%d", L.n, L.nnz);
            std::fprintf(stderr, "\n");
        }
        refresh();
    }

    //- New fine values (in values()), same sparsity and aggregation
    void refresh()
    {
        fixLonely(lv_[0]);
        for (int l = 0; l + 1 < int(lv_.size()); l++) galerkin(l);
        for (Level& L : lv_) prep(L);
        if (lv_.back().n <= opt_.denseMax) invertCoarsest(); else dense_.clear();
    }

    //- z = M^-1 r (4n doubles each)
    void apply(const double* r, double* z)
    {
        Level& L = lv_[0];
        const int n4 = 4*L.n;
        double rr = 0;
        #pragma omp parallel for schedule(static) reduction(+:rr)
        for (int i = 0; i < n4; i++) rr += r[i]*r[i];
        const double nr = std::sqrt(rr);
        const double s = nr > 0 && std::isfinite(nr) ? std::sqrt(double(n4))/nr : 1.0;
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n4; i++) L.b[i] = float(s*r[i]);
        vcycle(0);
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n4; i++) z[i] = double(L.x[i])/s;
    }
};

} // namespace cbamg

#endif
