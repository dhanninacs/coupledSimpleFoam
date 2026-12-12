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
    A verbatim copy is distributed in the LICENSE file at the root of this
    repository.

Description
    PETSc (MPI) backend for the coupled p-U system.  The whole translation
    unit compiles to nothing when the build did not find PETSc.

\*---------------------------------------------------------------------------*/

#include "petscCoupledSolver.H"

#ifdef HAVE_PETSC

#include <vector>
#include <algorithm>
#include <cmath>
#include <petscksp.h>

#include "blockAmg.H"

#include "IOstreams.H"
#include "Pstream.H"
#include "error.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace
{
    bool petscInitialisedHere_ = false;

    //- The blockAMG shell preconditioner: the 4x4 blocks of the rows and
    //  columns this rank owns (block Jacobi across ranks), a cbamg::Solver
    //  on them, and where each COO triplet lands
    struct bamgContext
    {
        cbamg::Solver amg;
        std::vector<long> dst;          //!< triplet -> value slot, -1: off-rank column
        const double* vals = nullptr;   //!< the triplet values of the current solve
        int nCells = 0;
        bool structured = false;
        int setups = 0;
        double tSetup = 0, tApply = 0;
        int nApply = 0;

        // Global coarse correction (parallel): the coarsest local level of
        // every rank, one dense system on all ranks.  Block Jacobi across
        // ranks alone loses the couplings between subdomains, which
        // quadrupled the iterations on 8 ranks.
        int cg = 0;                     //!< 0 none, 1 multiplicative, 2 additive
        int me = 0, np = 1, NCg = 0;
        long rowStart = 0;
        std::vector<int> cmap, offC;
        std::vector<int> gJ;            //!< triplet -> global coarse column block
        std::vector<double> LU, rc;
        std::vector<int> piv;
        Vec work = nullptr;
        std::vector<int> cellStart;

        // R A by columns: for each local cell j, the coarse rows I it
        // feeds and the 4x4 block sum_{i in I} A_ij, so that R (r - A z)
        // needs no halo exchange (a rank sums over its own columns and the
        // coarse vector is summed over the ranks anyway)
        std::vector<int> raPtr, raI;
        std::vector<double> raV;
        std::vector<long> locK, locSlot;          //!< own-column triplets
        std::vector<long> sendK;                  //!< other-column triplets, by owner
        std::vector<int> sendCnt, sendDsp, recvCnt, recvDsp;
        std::vector<long> recvSlot;
        std::vector<double> sendBuf, recvBuf;

        explicit bamgContext(const cbamg::Options& o, const int cgMode) : amg(o), cg(cgMode) {}

        ~bamgContext()
        {
            if (work) VecDestroy(&work);
        }

        void coarseStructure(const Foam::coupledLinearSystem& sys)
        {
            MPI_Comm_rank(PETSC_COMM_WORLD, &me);
            MPI_Comm_size(PETSC_COMM_WORLD, &np);
            cmap = amg.coarsestMap();
            const int ncl = amg.rows(amg.levels() - 1);
            std::vector<int> nc(np), ncell(np);
            MPI_Allgather(&ncl, 1, MPI_INT, nc.data(), 1, MPI_INT, PETSC_COMM_WORLD);
            MPI_Allgather(&nCells, 1, MPI_INT, ncell.data(), 1, MPI_INT, PETSC_COMM_WORLD);
            offC.assign(np + 1, 0);
            std::vector<int> cellStart(np + 1, 0);
            for (int q = 0; q < np; q++) { offC[q+1] = offC[q] + nc[q]; cellStart[q+1] = cellStart[q] + ncell[q]; }
            NCg = offC[np];
            std::vector<int> all(cellStart[np]);
            MPI_Allgatherv(cmap.data(), nCells, MPI_INT, all.data(), ncell.data(), cellStart.data(), MPI_INT, PETSC_COMM_WORLD);
            const long ne = sys.nEntries();
            gJ.assign(ne, -1);
            for (long k = 0; k < ne; k++)
            {
                const long c = sys.col(k);
                const long cell = c/4;
                const int q = int(std::upper_bound(cellStart.begin(), cellStart.end(), int(cell)) - cellStart.begin()) - 1;
                gJ[k] = offC[q] + all[cellStart[q] + int(cell - cellStart[q])];
            }
            rowStart = sys.rowStart();
            this->cellStart = cellStart;

            // R A by columns
            const long nl = 4L*nCells;
            std::vector<std::vector<int>> out(np);
            std::vector<std::vector<long>> outK(np);
            std::vector<int> locKey;
            locK.clear();
            for (long k = 0; k < ne; k++)
            {
                const long rr = sys.row(k) - rowStart;
                if (rr < 0 || rr >= nl) continue;
                const int I = offC[me] + cmap[rr/4];
                const long c = sys.col(k);
                const int q = int(std::upper_bound(cellStart.begin(), cellStart.end(), int(c/4)) - cellStart.begin()) - 1;
                const int jl = int(c/4) - cellStart[q];
                const int off = int(4*(rr%4) + c%4);
                if (q == me) { locK.push_back(k); locKey.push_back(jl); locKey.push_back(I); locKey.push_back(off); }
                else { out[q].push_back(jl); out[q].push_back(I); out[q].push_back(off); outK[q].push_back(k); }
            }
            sendCnt.assign(np, 0); recvCnt.assign(np, 0); sendDsp.assign(np + 1, 0); recvDsp.assign(np + 1, 0);
            for (int q = 0; q < np; q++) sendCnt[q] = int(outK[q].size());
            MPI_Alltoall(sendCnt.data(), 1, MPI_INT, recvCnt.data(), 1, MPI_INT, PETSC_COMM_WORLD);
            for (int q = 0; q < np; q++) { sendDsp[q+1] = sendDsp[q] + sendCnt[q]; recvDsp[q+1] = recvDsp[q] + recvCnt[q]; }
            sendK.clear();
            std::vector<int> sbuf, rbuf(3*size_t(recvDsp[np]));
            for (int q = 0; q < np; q++) { sendK.insert(sendK.end(), outK[q].begin(), outK[q].end()); sbuf.insert(sbuf.end(), out[q].begin(), out[q].end()); }
            {
                std::vector<int> c3(np), d3(np), rc3(np), rd3(np);
                for (int q = 0; q < np; q++) { c3[q] = 3*sendCnt[q]; d3[q] = 3*sendDsp[q]; rc3[q] = 3*recvCnt[q]; rd3[q] = 3*recvDsp[q]; }
                MPI_Alltoallv(sbuf.data(), c3.data(), d3.data(), MPI_INT, rbuf.data(), rc3.data(), rd3.data(), MPI_INT, PETSC_COMM_WORLD);
            }
            std::vector<std::vector<int>> rows(nCells);
            for (size_t m = 0; m < locK.size(); m++) rows[locKey[3*m]].push_back(locKey[3*m+1]);
            for (int m = 0; m < recvDsp[np]; m++) rows[rbuf[3*m]].push_back(rbuf[3*m+1]);
            raPtr.assign(nCells + 1, 0);
            for (int j = 0; j < nCells; j++)
            {
                std::sort(rows[j].begin(), rows[j].end());
                rows[j].erase(std::unique(rows[j].begin(), rows[j].end()), rows[j].end());
                raPtr[j+1] = raPtr[j] + int(rows[j].size());
            }
            raI.resize(raPtr[nCells]);
            for (int j = 0; j < nCells; j++) std::copy(rows[j].begin(), rows[j].end(), raI.begin() + raPtr[j]);
            auto slot = [&](const int jl, const int I, const int off)
            {
                const int e = raPtr[jl] + int(std::lower_bound(raI.begin() + raPtr[jl], raI.begin() + raPtr[jl+1], I) - (raI.begin() + raPtr[jl]));
                return 16L*e + off;
            };
            locSlot.resize(locK.size());
            for (size_t m = 0; m < locK.size(); m++) locSlot[m] = slot(locKey[3*m], locKey[3*m+1], locKey[3*m+2]);
            recvSlot.resize(recvDsp[np]);
            for (int m = 0; m < recvDsp[np]; m++) recvSlot[m] = slot(rbuf[3*m], rbuf[3*m+1], rbuf[3*m+2]);
            raV.assign(16*size_t(raPtr[nCells]), 0.0);
            sendBuf.resize(sendK.size());
            recvBuf.resize(recvDsp[np]);
        }

        void raRefresh()
        {
            std::fill(raV.begin(), raV.end(), 0.0);
            for (size_t m = 0; m < locK.size(); m++) raV[locSlot[m]] += vals[locK[m]];
            for (size_t m = 0; m < sendK.size(); m++) sendBuf[m] = vals[sendK[m]];
            MPI_Alltoallv(sendBuf.data(), sendCnt.data(), sendDsp.data(), MPI_DOUBLE, recvBuf.data(), recvCnt.data(), recvDsp.data(), MPI_DOUBLE, PETSC_COMM_WORLD);
            for (size_t m = 0; m < recvSlot.size(); m++) raV[recvSlot[m]] += recvBuf[m];
        }

        //- Assemble the global coarse matrix (each rank its rows, summed)
        //  and factor it on every rank
        void coarseRefresh()
        {
            const int N = 4*NCg;
            LU.assign(size_t(N)*N, 0.0);
            const long ne = long(gJ.size());
            const long nl = 4L*nCells;
            for (long k = 0; k < ne; k++)
            {
                const long r = rowIdx[k] - rowStart;
                if (r < 0 || r >= nl) continue;
                const int I = offC[me] + cmap[r/4];
                LU[size_t(4*I + r%4)*N + 4*gJ[k] + colIdx[k]%4] += vals[k];
            }
            MPI_Allreduce(MPI_IN_PLACE, LU.data(), N*N, MPI_DOUBLE, MPI_SUM, PETSC_COMM_WORLD);
            raRefresh();
            piv.assign(N, -1);
            double dmax = 0;
            for (int i = 0; i < N; i++) dmax = std::max(dmax, std::fabs(LU[size_t(i)*N + i]));
            for (int k = 0; k < N; k++)
            {
                int p = k;
                for (int i = k + 1; i < N; i++) if (std::fabs(LU[size_t(i)*N + k]) > std::fabs(LU[size_t(p)*N + k])) p = i;
                piv[k] = p;
                if (p != k) for (int j = 0; j < N; j++) std::swap(LU[size_t(k)*N + j], LU[size_t(p)*N + j]);
                const double d = LU[size_t(k)*N + k];
                if (std::fabs(d) <= 1e-14*dmax) { LU[size_t(k)*N + k] = 0; continue; }
                for (int i = k + 1; i < N; i++)
                {
                    double& m = LU[size_t(i)*N + k];
                    if (m == 0) continue;
                    m /= d;
                    const double* rk = &LU[size_t(k)*N];
                    double* ri = &LU[size_t(i)*N];
                    for (int j = k + 1; j < N; j++) ri[j] -= m*rk[j];
                }
            }
            rc.assign(N, 0.0);
        }

        //- rc = A_c^-1 rc (rc already summed over the ranks)
        void coarseSolve()
        {
            const int N = 4*NCg;
            for (int k = 0; k < N; k++) if (piv[k] != k) std::swap(rc[k], rc[piv[k]]);
            for (int i = 0; i < N; i++)
            {
                double s = rc[i];
                const double* ri = &LU[size_t(i)*N];
                for (int j = 0; j < i; j++) s -= ri[j]*rc[j];
                rc[i] = s;
            }
            for (int i = N - 1; i >= 0; i--)
            {
                double s = rc[i];
                const double* ri = &LU[size_t(i)*N];
                for (int j = i + 1; j < N; j++) s -= ri[j]*rc[j];
                rc[i] = ri[i] != 0 ? s/ri[i] : 0.0;
            }
        }

        std::vector<long> rowIdx, colIdx;

        void structure(const Foam::coupledLinearSystem& sys)
        {
            const long rs = sys.rowStart();
            const long nl = sys.nLocalRows();
            nCells = int(nl/4);
            const long ne = sys.nEntries();
            std::vector<std::vector<int>> cols(nCells);
            for (int i = 0; i < nCells; i++) cols[i].push_back(i);
            for (long k = 0; k < ne; k++)
            {
                const long r = sys.row(k) - rs, c = sys.col(k) - rs;
                if (r < 0 || r >= nl || c < 0 || c >= nl) continue;
                cols[r/4].push_back(int(c/4));
            }
            std::vector<int> rowPtr(nCells + 1, 0), col;
            for (int i = 0; i < nCells; i++)
            {
                std::vector<int>& v = cols[i];
                std::sort(v.begin(), v.end());
                v.erase(std::unique(v.begin(), v.end()), v.end());
                rowPtr[i+1] = rowPtr[i] + int(v.size());
            }
            col.reserve(rowPtr[nCells]);
            for (int i = 0; i < nCells; i++) col.insert(col.end(), cols[i].begin(), cols[i].end());
            dst.assign(ne, -1);
            for (long k = 0; k < ne; k++)
            {
                const long r = sys.row(k) - rs, c = sys.col(k) - rs;
                if (r < 0 || r >= nl || c < 0 || c >= nl) continue;
                const int i = int(r/4), j = int(c/4);
                const int e = rowPtr[i] + int(std::lower_bound(col.begin() + rowPtr[i], col.begin() + rowPtr[i+1], j) - (col.begin() + rowPtr[i]));
                dst[k] = 16*long(e) + 4*(r%4) + (c%4);
            }
            std::vector<double> v(16*size_t(rowPtr[nCells]), 0.0);
            fill(v.data());
            amg.setup(nCells, rowPtr, col, v.data());
            if (cg)
            {
                rowIdx.resize(ne);
                colIdx.resize(ne);
                for (long k = 0; k < ne; k++) { rowIdx[k] = sys.row(k); colIdx[k] = sys.col(k); }
                coarseStructure(sys);
            }
            structured = true;
        }

        void fill(double* v) const
        {
            const long ne = long(dst.size());
            for (long k = 0; k < ne; k++)
            {
                if (dst[k] >= 0) v[dst[k]] += vals[k];
            }
        }
    };

    PetscErrorCode bamgSetUp(PC pc)
    {
        void* p = nullptr;
        PCShellGetContext(pc, &p);
        bamgContext& c = *static_cast<bamgContext*>(p);
        const double t0 = MPI_Wtime();
        if (c.structured)
        {
            double* v = c.amg.values();
            const size_t m = 16*size_t(c.amg.nnz0());
            std::fill(v, v + m, 0.0);
            c.fill(v);
            c.amg.refresh();
            if (c.cg) c.coarseRefresh();
        }
        c.setups++;
        c.tSetup += MPI_Wtime() - t0;
        return 0;
    }

    PetscErrorCode bamgApply(PC pc, Vec x, Vec y)
    {
        void* p = nullptr;
        PCShellGetContext(pc, &p);
        bamgContext& c = *static_cast<bamgContext*>(p);
        const double t0 = MPI_Wtime();
        const PetscScalar* xa;
        PetscScalar* ya;
        VecGetArrayRead(x, &xa);
        VecGetArrayWrite(y, &ya);
        c.amg.apply(xa, ya);
        VecRestoreArrayWrite(y, &ya);
        if (c.cg)
        {
            const long nl = 4L*c.nCells;
            const PetscScalar* ra = xa;
            if (c.cg == 1)
            {
                // R (r - A z) = R r - (R A) z, R A held by columns
                std::fill(c.rc.begin(), c.rc.end(), 0.0);
                const PetscScalar* za;
                VecGetArrayRead(y, &za);
                for (int j = 0; j < c.nCells; j++)
                {
                    const int I0 = c.offC[c.me] + c.cmap[j];
                    for (int p = 0; p < 4; p++) c.rc[4*I0 + p] += xa[4*j + p];
                    const double* z = za + 4*size_t(j);
                    for (int e = c.raPtr[j]; e < c.raPtr[j+1]; e++)
                    {
                        const double* B = &c.raV[16*size_t(e)];
                        double* t = &c.rc[4*size_t(c.raI[e])];
                        for (int p = 0; p < 4; p++)
                            t[p] -= B[4*p]*z[0] + B[4*p+1]*z[1] + B[4*p+2]*z[2] + B[4*p+3]*z[3];
                    }
                }
                VecRestoreArrayRead(y, &za);
            }
            else
            {
                std::fill(c.rc.begin(), c.rc.end(), 0.0);
                for (long i = 0; i < nl; i++) c.rc[4*(c.offC[c.me] + c.cmap[i/4]) + i%4] += ra[i];
            }
            MPI_Allreduce(MPI_IN_PLACE, c.rc.data(), int(c.rc.size()), MPI_DOUBLE, MPI_SUM, PETSC_COMM_WORLD);
            c.coarseSolve();
            VecGetArray(y, &ya);
            for (long i = 0; i < nl; i++) ya[i] += c.rc[4*(c.offC[c.me] + c.cmap[i/4]) + i%4];
            VecRestoreArray(y, &ya);
        }
        VecRestoreArrayRead(x, &xa);
        c.tApply += MPI_Wtime() - t0;
        c.nApply++;
        return 0;
    }
}

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

Foam::petscCoupledSolver::petscCoupledSolver(const dictionary& dict)
:
    name_("PETSc"),
    // Tight by default: the coupled outer loop is a Picard iteration, so the
    // linear system must be solved essentially exactly for the iteration
    // count to match the serial direct (Eigen SparseLU) reference.
    tolerance_(dict.lookupOrDefault<scalar>("tolerance", 1e-30)),
    relTolerance_(dict.lookupOrDefault<scalar>("relTol", 1e-12)),
    maxIter_(dict.lookupOrDefault<label>("maxLinearIter", 5000)),
    petscOptions_
    (
        dict.lookupOrDefault<string>
        (
            "petscOptions",
            // Fieldsplit-Schur with hypre BoomerAMG on the Schur block: the
            // only family that is both fast and robust on every mesh
            // topology tested (ASM/ILU does not scale to 3-D unstructured
            // meshes; Schur+GAMG diverges on the interrupted-fin channel).
            // Upper factorisation with the a11 Schur preconditioner, FBCGS
            // and BoomerAMG tuned for 3-D (HMIS, ext+i, P_max 4,
            // aggressive coarsening on the first level): on 64k-cell
            // cavity and heated-duct cases 9.0 s and 3.6 s, against 99 s and
            // 14.7 s for the previous default (full factorisation, selfp,
            // FGMRES, BoomerAMG defaults) with the same outer iterations.
            string
            (
                "-ksp_type fbcgs "
                "-pc_type fieldsplit -pc_fieldsplit_type schur "
                "-pc_fieldsplit_schur_fact_type upper "
                "-pc_fieldsplit_schur_precondition a11 "
                "-pc_fieldsplit_0_fields 0,1,2 -pc_fieldsplit_1_fields 3 "
                "-fieldsplit_0_ksp_type preonly "
                "-fieldsplit_0_pc_type bjacobi -fieldsplit_0_sub_pc_type ilu "
                "-fieldsplit_1_ksp_type preonly "
                "-fieldsplit_1_pc_type hypre "
                "-fieldsplit_1_pc_hypre_type boomeramg "
                "-fieldsplit_1_pc_hypre_boomeramg_strong_threshold 0.5 "
                "-fieldsplit_1_pc_hypre_boomeramg_coarsen_type HMIS "
                "-fieldsplit_1_pc_hypre_boomeramg_interp_type ext+i "
                "-fieldsplit_1_pc_hypre_boomeramg_P_max 4 "
                "-fieldsplit_1_pc_hypre_boomeramg_truncfactor 0.3 "
                "-fieldsplit_1_pc_hypre_boomeramg_agg_nl 1 "
                "-fieldsplit_1_pc_hypre_boomeramg_relax_type_all SOR/Jacobi"
            )
        )
    ),
    matPtr_(nullptr),
    rhsPtr_(nullptr),
    solPtr_(nullptr),
    kspPtr_(nullptr),
    built_(false),
    nCoo_(-1),
    reusePC_(dict.lookupOrDefault<bool>("reusePreconditioner", false)),
    pcReuseInterval_(dict.lookupOrDefault<label>("pcReuseInterval", 1)),
    nSolves_(0),
    lastFreshIts_(-1),
    adaptiveRelTol_(false),
    // blockAMG unless the case gives its own petscOptions (which are
    // written for a PETSc preconditioner, fieldsplit by default)
    preconditioner_
    (
        dict.lookupOrDefault<word>
        (
            "preconditioner",
            dict.found("petscOptions") ? "fieldsplit" : "blockAMG"
        )
    ),
    bamgPtr_(nullptr),
    bamgSpare_(nullptr)
{
    if (preconditioner_ != "fieldsplit" && preconditioner_ != "blockAMG")
    {
        FatalErrorInFunction
            << "preconditioner " << preconditioner_ << " unknown; "
            << "valid: fieldsplit (petscOptions decide), blockAMG"
            << exit(FatalError);
    }

    const word fallback(dict.lookupOrDefault<word>("fallbackPreconditioner", "none"));
    if (fallback != "none" && fallback != "blockAMG")
    {
        FatalErrorInFunction
            << "fallbackPreconditioner " << fallback << " unknown; valid: none, blockAMG"
            << exit(FatalError);
    }
    if
    (
        preconditioner_ == "blockAMG"
     || (preconditioner_ == "fieldsplit" && fallback == "blockAMG")
    )
    {
        cbamg::Options o;
        o.sweeps = dict.lookupOrDefault<label>("amgSweeps", 1);
        o.omega = float(dict.lookupOrDefault<scalar>("amgOmega", o.omega));
        o.passes = dict.lookupOrDefault<label>("amgPasses", 3);
        o.kcycleLevels = dict.lookupOrDefault<label>("amgKcycleLevels", o.kcycleLevels);
        o.compact = dict.lookupOrDefault<bool>("amgCompact", o.compact);
        o.verbose = dict.lookupOrDefault<bool>("amgVerbose", false) && Pstream::master();
        // in parallel each rank coarsens its rows to a few block rows, which
        // become its share of the global coarse system
        // (the global system is factored densely on every rank, so its
        // size, about the ranks times this, is kept near 500 block rows)
        o.coarseMax = dict.lookupOrDefault<label>
        (
            "amgCoarseMax",
            Pstream::parRun() ? std::max(8, 512/Pstream::nProcs()) : o.coarseMax
        );
        const word gc(dict.lookupOrDefault<word>("amgGlobalCoarse", Pstream::parRun() ? "multiplicative" : "none"));
        if (gc != "none" && gc != "multiplicative" && gc != "additive")
        {
            FatalErrorInFunction
                << "amgGlobalCoarse " << gc << " unknown; valid: none, multiplicative, additive"
                << exit(FatalError);
        }
        void* c = new bamgContext(o, gc == "multiplicative" ? 1 : gc == "additive" ? 2 : 0);
        if (preconditioner_ == "blockAMG") bamgPtr_ = c; else bamgSpare_ = c;
    }

    if (pcReuseInterval_ < 1)
    {
        FatalErrorInFunction
            << "pcReuseInterval must be >= 1 (got " << pcReuseInterval_
            << "); 1 rebuilds the preconditioner every outer iteration"
            << exit(FatalError);
    }

    // The two preconditioner-reuse policies overlap; reusePreconditioner is
    // the older and stronger one (freeze after the first build), so it wins
    // and the periodic policy is not applied on top of it.
    if (reusePC_ && pcReuseInterval_ > 1)
    {
        WarningInFunction
            << "both reusePreconditioner (freeze after the first build) and "
            << "pcReuseInterval " << pcReuseInterval_ << " are set; "
            << "reusePreconditioner wins and pcReuseInterval is ignored"
            << endl;
    }

    PetscBool inited = PETSC_FALSE;
    PetscInitialized(&inited);

    if (!inited)
    {
        // GPU: -use_gpu_aware_mpi is read by PetscInitialize itself, so it
        // cannot be supplied through petscOptions (which is inserted after).
        // Most system MPI installations are not CUDA-aware, including the
        // OpenMPI that OpenFOAM is commonly built against, so default it
        // off; a CPU-only PETSc simply ignores the option.  Set it back to
        // 1 through PETSC_OPTIONS on a CUDA-aware MPI stack.
        // PetscOptionsSetValue is explicitly allowed before
        // PetscInitialize.
        PetscOptionsSetValue(nullptr, "-use_gpu_aware_mpi", "0");

        // PETSc refuses PETSC_COMM_WORLD assignment before MPI_Init, so only
        // hand it OpenFOAM's communicator when OpenFOAM has already started
        // MPI (parallel run).  In serial PETSc initialises MPI itself.
        int mpiInited = 0;
        MPI_Initialized(&mpiInited);

        if (mpiInited)
        {
            PETSC_COMM_WORLD = MPI_COMM_WORLD;
        }

        const PetscErrorCode ierr = PetscInitializeNoArguments();

        if (ierr)
        {
            FatalErrorInFunction
                << "PetscInitialize failed with error code " << label(ierr)
                << exit(FatalError);
        }

        petscInitialisedHere_ = true;
    }

    if (petscOptions_.size())
    {
        PetscOptionsInsertString(nullptr, petscOptions_.c_str());
    }
}


bool Foam::petscHold()
{
    PetscBool inited = PETSC_FALSE;
    PetscInitialized(&inited);
    if (inited)
    {
        return false;
    }
    PetscOptionsSetValue(nullptr, "-use_gpu_aware_mpi", "0");
    int mpiInited = 0;
    MPI_Initialized(&mpiInited);
    if (mpiInited)
    {
        PETSC_COMM_WORLD = MPI_COMM_WORLD;
    }
    if (PetscInitializeNoArguments())
    {
        FatalErrorInFunction << "PetscInitialize failed" << exit(FatalError);
    }
    return true;
}


void Foam::petscRelease(const bool own)
{
    if (own)
    {
        PetscFinalize();
    }
}


Foam::petscCoupledSolver::~petscCoupledSolver()
{
    delete static_cast<bamgContext*>(bamgPtr_);
    bamgPtr_ = nullptr;
    delete static_cast<bamgContext*>(bamgSpare_);
    bamgSpare_ = nullptr;

    if (built_)
    {
        Mat A = static_cast<Mat>(matPtr_);
        Vec b = static_cast<Vec>(rhsPtr_);
        Vec s = static_cast<Vec>(solPtr_);
        KSP ksp = static_cast<KSP>(kspPtr_);

        KSPDestroy(&ksp);
        VecDestroy(&s);
        VecDestroy(&b);
        MatDestroy(&A);

        built_ = false;
    }

    if (petscInitialisedHere_)
    {
        PetscFinalize();
        petscInitialisedHere_ = false;
    }
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

Foam::label Foam::petscCoupledSolver::solve
(
    const coupledLinearSystem& sys,
    scalarField& x
)
{
    const PetscInt nLocal = static_cast<PetscInt>(sys.nLocalRows());
    const PetscInt nGlobal = static_cast<PetscInt>(sys.nGlobalRows());

    Mat A;
    Vec b;
    Vec s;
    KSP ksp;

    if (!built_)
    {
        MatCreate(PETSC_COMM_WORLD, &A);
        MatSetSizes(A, nLocal, nLocal, nGlobal, nGlobal);

        MatSetType(A, Pstream::parRun() ? MATMPIAIJ : MATSEQAIJ);

        // The unknowns are interleaved [u,v,w,p] per cell, i.e. a genuine
        // block size of 4.  Telling PETSc lets PCFIELDSPLIT build the
        // velocity/pressure index sets from options alone:
        //   -pc_type fieldsplit -pc_fieldsplit_type schur
        //   -pc_fieldsplit_0_fields 0,1,2 -pc_fieldsplit_1_fields 3
        MatSetBlockSize(A, static_cast<PetscInt>(sys.blockSize()));

        // MatSetFromOptions comes AFTER MatSetType, so the type set above is
        // only a default: -mat_type aijcusparse (GPU) or -mat_type baij etc.
        // in petscOptions replaces it.  Same for -vec_type cuda below.
        MatSetFromOptions(A);

        // COO assembly path: register the (static) sparsity pattern once.
        // PETSc copies the index arrays and sums duplicate (i,j) pairs
        // natively; per-iteration assembly is then a single
        // MatSetValuesCOO call over the value array.
        {
            nCoo_ = sys.nEntries();
            std::vector<PetscInt> ci(nCoo_);
            std::vector<PetscInt> cj(nCoo_);
            for (label k = 0; k < nCoo_; k++)
            {
                ci[k] = static_cast<PetscInt>(sys.row(k));
                cj[k] = static_cast<PetscInt>(sys.col(k));
            }
            MatSetPreallocationCOO
            (
                A,
                static_cast<PetscCount>(nCoo_),
                ci.data(),
                cj.data()
            );
        }

        VecCreate(PETSC_COMM_WORLD, &b);
        VecSetSizes(b, nLocal, nGlobal);
        VecSetBlockSize(b, static_cast<PetscInt>(sys.blockSize()));
        VecSetFromOptions(b);
        VecDuplicate(b, &s);

        KSPCreate(PETSC_COMM_WORLD, &ksp);

        if (bamgPtr_)
        {
            // Its own options prefix, so the fieldsplit options of the
            // default petscOptions do not apply; -bamg_ksp_... still can.
            // FGMRES: the K-cycle makes the preconditioner vary.
            KSPSetOptionsPrefix(ksp, "bamg_");
            KSPSetType(ksp, KSPFGMRES);
            KSPGMRESSetRestart(ksp, 30);
        }

        KSPSetFromOptions(ksp);

        if (bamgPtr_)
        {
            PC pc;
            KSPGetPC(ksp, &pc);
            PCSetType(pc, PCSHELL);
            PCShellSetContext(pc, bamgPtr_);
            PCShellSetSetUp(pc, bamgSetUp);
            PCShellSetApply(pc, bamgApply);
            PCShellSetName(pc, "blockAMG");
        }

        if (reusePC_)
        {
            // Build the preconditioner on the first solve, then freeze it
            // for all subsequent outer iterations (Picard updates change
            // the operator slowly, so a stale preconditioner stays useful).
            KSPSetReusePreconditioner(ksp, PETSC_TRUE);
        }

        matPtr_ = static_cast<void*>(A);
        rhsPtr_ = static_cast<void*>(b);
        solPtr_ = static_cast<void*>(s);
        kspPtr_ = static_cast<void*>(ksp);

        built_ = true;
    }
    else
    {
        A = static_cast<Mat>(matPtr_);
        b = static_cast<Vec>(rhsPtr_);
        s = static_cast<Vec>(solPtr_);
        ksp = static_cast<KSP>(kspPtr_);
    }

    if (sys.nEntries() != nCoo_)
    {
        FatalErrorInFunction
            << "Sparsity pattern changed between outer iterations ("
            << sys.nEntries() << " triplets now, " << nCoo_
            << " registered with MatSetPreallocationCOO)"
            << exit(FatalError);
    }

    // Foam::scalar and PetscScalar must both be double for the direct
    // value-array handoff (real, double-precision PETSc build)
    static_assert
    (
        sizeof(scalar) == sizeof(PetscScalar),
        "scalar/PetscScalar size mismatch - COO handoff invalid"
    );

    MatSetValuesCOO
    (
        A,
        reinterpret_cast<const PetscScalar*>(sys.valData()),
        INSERT_VALUES
    );

    // RHS and initial guess: local rows are contiguous in the PETSc
    // layout, so write the arrays directly.
    //
    // GPU: VecGetArrayWrite, not VecGetArray.  Every local entry is
    // overwritten below, so the device->host fetch that VecGetArray performs
    // is pure waste on a VECCUDA - two full vector copies per outer
    // iteration.  Semantics are identical on a host Vec.
    {
        PetscScalar* bArr;
        PetscScalar* sArr;
        VecGetArrayWrite(b, &bArr);
        VecGetArrayWrite(s, &sArr);
        const scalarField& rhsF = sys.rhs();
        for (PetscInt i = 0; i < nLocal; i++)
        {
            bArr[i] = rhsF[i];
            sArr[i] = x[i];
        }
        VecRestoreArrayWrite(b, &bArr);
        VecRestoreArrayWrite(s, &sArr);
    }

    KSPSetOperators(ksp, A, A);
    KSPSetTolerances
    (
        ksp,
        relTolerance_,
        tolerance_,
        PETSC_DEFAULT,
        static_cast<PetscInt>(maxIter_)
    );
    KSPSetInitialGuessNonzero(ksp, PETSC_TRUE);
    KSPSetFromOptions(ksp);

    if (adaptiveRelTol_)
    {
        // WHAT rtol IS MEASURED AGAINST, and why this call is not optional.
        //
        // PETSc's default convergence test is ||r_k|| <= rtol*||b||.  This
        // outer loop is a Picard iteration that warm-starts every solve from
        // the previous solution, so ||b - A x_0|| is already far below ||b||
        // once the run is under way: at a loose rtol the test is satisfied
        // before the first Krylov step and KSPSolve returns having done
        // nothing at all.  The outer residual then stops moving entirely -
        // measured on stripChannel, every solve after the first returned
        // "No Iterations 0" and the run sat at a residual of 0.87 for 100
        // outer iterations.  It is the same mechanism behind the plateau that
        // doc/USAGE.md 4.1 reports for a fixed loose relTol.
        //
        // An Eisenstat-Walker forcing term is defined against the residual of
        // the CURRENT iterate - the inexact-Newton condition is
        // ||b - A x_new|| <= eta*||b - A x_old|| - so the schedule only means
        // what it says under the initial-residual-relative test that this
        // call selects.  It is scoped to the adaptive path: with
        // adaptiveTolerance off, setRelTol is never called, this branch never
        // runs, and the fixed relTol keeps its original ||b||-relative
        // meaning and its original numbers.
        //
        // Must follow KSPSetFromOptions, which is what installs the default
        // convergence test this modifies.  A no-op if the user has replaced
        // that test through petscOptions.
        KSPConvergedDefaultSetUIRNorm(ksp);
    }

    // Periodic preconditioner refresh.  Build on solves 0, N, 2N, ... (outer
    // iterations 1, N+1, 2N+1, ...) and reuse in between.  The flag is
    // explicitly turned back OFF on a rebuild iteration: freezing the
    // preconditioner for the whole run is measured counterproductive
    // (doc/USAGE.md 4.6), the point here is periodic refresh.  Set after
    // KSPSetFromOptions so that an explicit -ksp_reuse_preconditioner in
    // petscOptions cannot silently fight the dictionary key.
    //
    // reusePreconditioner (freeze after the first build) is applied once at
    // setup and takes precedence, so this branch stays out of its way.
    bool reusedPC = reusePC_ && nSolves_ > 0;
    if (!reusePC_ && pcReuseInterval_ > 1)
    {
        const bool rebuild = (nSolves_ % pcReuseInterval_ == 0);

        KSPSetReusePreconditioner(ksp, rebuild ? PETSC_FALSE : PETSC_TRUE);
        reusedPC = !rebuild;
    }

    nSolves_++;

    // The initial guess, kept for a retry with a fresh preconditioner.  A
    // reused preconditioner that has gone stale shows it at once, so its
    // solve gets at most 10x the iterations of the last fresh build (no
    // fewer than 100) before the rebuild below
    Vec s0 = nullptr;
    if (reusedPC)
    {
        VecDuplicate(s, &s0);
        VecCopy(s, s0);
        if (lastFreshIts_ >= 0)
        {
            const label cap = min(maxIter_, max(label(100), 10*lastFreshIts_));
            PetscReal rt, at, dt;
            PetscInt mi;
            KSPGetTolerances(ksp, &rt, &at, &dt, &mi);
            KSPSetTolerances(ksp, rt, at, dt, static_cast<PetscInt>(cap));
        }
    }

    if (bamgPtr_)
    {
        bamgContext& c = *static_cast<bamgContext*>(bamgPtr_);
        c.vals = reinterpret_cast<const double*>(sys.valData());
        if (!c.structured)
        {
            const double t0 = MPI_Wtime();
            c.structure(sys);
            c.tSetup += MPI_Wtime() - t0;
            Info<< "blockAMG: " << c.amg.levels() << " levels, "
                << c.nCells << " block rows on this rank";
            if (c.cg)
            {
                Info<< ", global coarse system " << c.NCg << " block rows ("
                    << (c.cg == 1 ? "multiplicative" : "additive") << ")";
            }
            Info<< endl;
        }
    }

    // The initial guess, kept while a fallback preconditioner is ready
    Vec sInit = nullptr;
    if (bamgSpare_)
    {
        VecDuplicate(s, &sInit);
        VecCopy(s, sInit);
    }

    KSPSolve(ksp, b, s);

    if (bamgPtr_ && std::getenv("CSF_BAMG_TIMING"))
    {
        const bamgContext& c = *static_cast<const bamgContext*>(bamgPtr_);
        Info<< "blockAMG: setups " << c.setups << " (" << c.tSetup
            << " s), applications " << c.nApply << " (" << c.tApply
            << " s)" << endl;
        if (Pstream::master()) c.amg.report();
    }

    KSPConvergedReason reason;
    KSPGetConvergedReason(ksp, &reason);

    PetscInt its = 0;
    KSPGetIterationNumber(ksp, &its);

    // A preconditioner kept from an earlier matrix can fail where a fresh
    // one does not (early outer iterations, while the flow is still far from
    // its solution).  Rebuild it and solve again from the same initial guess;
    // the next reuse window starts from this build.
    if (reason < 0 && reusedPC)
    {
        Info<< "PETSc: solve with the reused preconditioner failed (reason "
            << label(reason) << " after " << label(its) << " iterations);"
            << " rebuilding it and solving again" << endl;
        VecCopy(s0, s);
        KSPSetReusePreconditioner(ksp, PETSC_FALSE);
        {
            PetscReal rt, at, dt;
            PetscInt mi;
            KSPGetTolerances(ksp, &rt, &at, &dt, &mi);
            KSPSetTolerances(ksp, rt, at, dt, static_cast<PetscInt>(maxIter_));
        }
        KSPSolve(ksp, b, s);
        if (reusePC_)
        {
            KSPSetReusePreconditioner(ksp, PETSC_TRUE);
        }
        nSolves_ = 1;
        PetscInt its2 = 0;
        KSPGetIterationNumber(ksp, &its2);
        KSPGetConvergedReason(ksp, &reason);
        its += its2;
        lastFreshIts_ = its2;
    }
    else if (!reusedPC)
    {
        lastFreshIts_ = its;
    }
    if (s0)
    {
        VecDestroy(&s0);
    }

    // fallbackPreconditioner blockAMG: a failed fieldsplit solve hands the
    // run to the block AMG, which solves again from the same initial guess.
    // (Transient OpenFOAM heatedDuct, a snappyHexMesh mesh: the Schur
    // field split diverged from the first step at dt 0.01, the block AMG
    // took 12-19 iterations.)
    if (reason < 0 && bamgSpare_ && sInit)
    {
        Info<< "PETSc: the fieldsplit solve failed (reason " << label(reason)
            << " after " << label(its) << " iterations); switching to"
            << " blockAMG for the rest of the run" << endl;
        KSPDestroy(&ksp);
        bamgPtr_ = bamgSpare_;
        bamgSpare_ = nullptr;
        KSPCreate(PETSC_COMM_WORLD, &ksp);
        KSPSetOptionsPrefix(ksp, "bamg_");
        KSPSetType(ksp, KSPFGMRES);
        KSPGMRESSetRestart(ksp, 30);
        KSPSetFromOptions(ksp);
        {
            PC pc;
            KSPGetPC(ksp, &pc);
            PCSetType(pc, PCSHELL);
            PCShellSetContext(pc, bamgPtr_);
            PCShellSetSetUp(pc, bamgSetUp);
            PCShellSetApply(pc, bamgApply);
            PCShellSetName(pc, "blockAMG");
        }
        kspPtr_ = static_cast<void*>(ksp);
        KSPSetOperators(ksp, A, A);
        KSPSetTolerances
        (
            ksp, relTolerance_, tolerance_, PETSC_DEFAULT,
            static_cast<PetscInt>(maxIter_)
        );
        KSPSetInitialGuessNonzero(ksp, PETSC_TRUE);
        if (adaptiveRelTol_)
        {
            KSPConvergedDefaultSetUIRNorm(ksp);
        }
        bamgContext& c = *static_cast<bamgContext*>(bamgPtr_);
        c.vals = reinterpret_cast<const double*>(sys.valData());
        c.structure(sys);
        Info<< "blockAMG: " << c.amg.levels() << " levels, "
            << c.nCells << " block rows on this rank" << endl;
        VecCopy(sInit, s);
        KSPSolve(ksp, b, s);
        PetscInt its2 = 0;
        KSPGetIterationNumber(ksp, &its2);
        KSPGetConvergedReason(ksp, &reason);
        its += its2;
        nSolves_ = 1;
        lastFreshIts_ = its2;
    }
    if (sInit)
    {
        VecDestroy(&sInit);
    }

    if (reason < 0)
    {
        WarningInFunction
            << "PETSc KSP diverged, reason " << label(reason)
            << " after " << label(its) << " iterations" << endl;
    }

    const PetscScalar* sArray;
    VecGetArrayRead(s, &sArray);
    for (PetscInt i = 0; i < nLocal; i++)
    {
        x[i] = sArray[i];
    }
    VecRestoreArrayRead(s, &sArray);

    return static_cast<label>(its);
}

#endif // HAVE_PETSC

// ************************************************************************* //
