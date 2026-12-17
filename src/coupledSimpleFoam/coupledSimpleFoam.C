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

Application
    coupledSimpleFoam

Description
    Steady-state solver for incompressible laminar or RANS-turbulent flow that
    solves the momentum and continuity equations as ONE fully coupled linear
    system (block size 4, unknowns interleaved per cell as [u, v, w, p]).
    Turbulence is treated in the standard production way: segregated and
    lagged one outer iteration behind the coupled p-U solve.

    Assembly (executable specification: the independent 2-D reference
    implementation in tools/reference_prototype/coupled_vs_simple.py,
    function run_coupled):

    1.  Momentum blocks from an UNRELAXED
            fvVectorMatrix UEqn
            (
                fvm::div(phi, U) + momentumTransport->divDevSigma(U)
             == fvModels.source(U)
            )
        with fvConstraints.constrain(UEqn) applied, i.e. exactly the operator
        that the stock incompressibleFluid solver module builds (minus
        ddt/MRF), using diag()/upper()/lower()
        with lduAddr().lowerAddr()/upperAddr(), plus internalCoeffs() on the
        diagonal and boundaryCoeffs() on the RHS (or as the off-diagonal link
        to the remote cell on coupled patches).

    2.  Implicit Green-Gauss pressure gradient in the momentum rows, built
        with the mesh interpolation weights and mesh.Sf():
            row(u_P) += Sf.x*(w p_P + (1-w) p_N),  row(u_N) -= same
        Boundary patches use the p field's own valueInternalCoeffs() /
        valueBoundaryCoeffs(), so fixedValue-p goes to the RHS and
        zeroGradient-p lands on the diagonal p column of the owner cell.

    3.  Continuity row = sum of the Rhie-Chow face fluxes:
            phi_f = (w U_P + (1-w) U_N) & Sf
                  - Df_f |Sf| Delta_f (p_N - p_P)          [implicit]
                  + Df_f (grad(p)_f & Seff_f)              [lagged -> RHS]
        with Df = interpolate(V/aP) and Delta = nonOrthDeltaCoeffs.  The
        non-orthogonal correction stays explicit, as in the standard pEqn.
        Patches where U fixes the value contribute their known flux to the
        RHS only; walls contribute nothing.

    4.  Optional pseudo-transient continuation (V/dtau on the diagonal,
        V/dtau*U_old on the RHS), default off. Optional transient p-U
        (COUPLED/transient, Euler or backward with outer correctors), off
        by default.

    5.  After the solve, phi is rebuilt with exactly the same expression and
        the same lagged gradient, so the discrete continuity rows are
        satisfied to machine precision.

    6.  With phi current, viscosity->correct() and momentumTransport->correct()
        run the segregated turbulence update: the k/epsilon/omega/nuTilda
        transport equations are solved with the fvSolution "solvers" and
        "relaxationFactors" entries, exactly as SIMPLE does, and their
        residual lines appear in the log in the standard format.

    7.  Optionally (COUPLED/solveEnergy, default off) a temperature equation
            fvm::div(phi, T) - fvm::laplacian(alphaEff, T)
        with alphaEff = nu/Pr + nut/Prt is solved segregated on that same
        conservative flux, in the same way and with the same relaxation and
        residual-control machinery as the turbulence equations.  For constant
        properties and no buoyancy T is a PASSIVE scalar: it never feeds back
        into the momentum rows, so with the switch off - or on - the coupled
        p-U assembly above is bit-for-bit the same.

    The linear system is assembled backend-agnostically as COO triplets with
    GLOBAL row/column indices (4*globalCell + component), so the same
    assembly feeds the serial Eigen backend and the MPI PETSc backend.

\*---------------------------------------------------------------------------*/

#include <cmath>
#include <chrono>
#include <string>
#include <functional>

// OpenFOAM 14 no longer ships the fvCFD.H umbrella header
#include "argList.H"
#include "Time.H"
#include "fvMesh.H"
#include "volFields.H"
#include "surfaceFields.H"
#include "fvm.H"
#include "fvc.H"
#include "fvMatrices.H"
#include "IOdictionary.H"
#include "dimensionedScalar.H"
#include "Switch.H"
#include "zeroGradientFvPatchFields.H"
#include "globalIndex.H"
#include "syncTools.H"
#include "OSspecific.H"
#include "symmetryFvPatch.H"
#include "cyclicFvPatch.H"
#include "symmetryPlaneFvPatch.H"
#include "wedgeFvPatch.H"
#include "wallFvPatch.H"
#include "slipFvPatchFields.H"
#include "viscosityModel.H"
#include "incompressibleMomentumTransportModel.H"
#include "convergenceControl.H"
#include "Residuals.H"
#include "fvModels.H"
#include "fvConstraints.H"
#include "dlLibraryTable.H"
#include "fvCellZone.H"
#include "coupledLinearSystem.H"
#include "petscCoupledSolver.H"
#include "conjugateEnergy.H"
#include "multiRegionCase.H"
#include "uniformDimensionedFields.H"
#include "amgxCommon.H"
#include <cstdlib>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef __linux__
#include <unistd.h>
#endif

using namespace Foam;

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace
{

//- What the flow solve of one of several fluid regions hands to the
//  temperature solve
struct fluidFlowResult
{
    explicit fluidFlowResult(const Foam::scalar t)
    :
        finalTime(t),
        iterations(0),
        converged(false),
        rhoCp(1)
    {}
    const Foam::scalar finalTime;
    Foam::label iterations;
    bool converged;
    Foam::scalar rhoCp;
    Foam::autoPtr<Foam::surfaceScalarField> phi;
    Foam::autoPtr<Foam::volScalarField> alphaEff;

    // A transient run with several fluids: solveRegion sets the region up,
    // fills these in and calls next(), which sets up the next fluid or, after
    // the last, runs the common time loop calling step() of every fluid; the
    // regions' state lives in their solveRegion frames until it returns.
    std::function<void()> next;
    std::function<void()> step;
    std::function<void()> writeExtra;
    std::function<Foam::tmp<Foam::volScalarField>()> alphaEffFn;
    const Foam::surfaceScalarField* phiPtr = nullptr;
};


//- The OpenMP threads of each rank when OMP_NUM_THREADS is not set.  The
//  OpenMP default is a thread per hardware thread in every rank, so N ranks
//  on a node start N times too many threads, and threads that spin while
//  they wait then compete for the cores: stripChannel on 4 ranks took 414 s
//  instead of 3 s with another job on the machine.  The default here is the
//  processors this rank may use (its affinity mask, so a rank bound to one
//  core gets one thread) shared among the ranks on the node, and no more
//  than one thread per minCellsPerThread cells of the rank's mesh, below
//  which the threads cost more than they save.  OMP_NUM_THREADS, when set,
//  is left alone.
void setThreads(const label nCells)
{
    #ifdef _OPENMP
    static bool done = false;
    if (done)
    {
        return;
    }
    done = true;
    if (std::getenv("OMP_NUM_THREADS"))
    {
        Info<< "OpenMP: " << omp_get_max_threads()
            << " threads per rank (OMP_NUM_THREADS)" << nl << endl;
        return;
    }
    // ranks on this node, from the MPI launcher (OpenMPI, MPICH/Hydra,
    // MVAPICH2, Intel MPI) or SLURM; a parallel run without any of them is
    // taken to be on one node
    label local = 1;
    if (Pstream::parRun())
    {
        local = Pstream::nProcs();
        for
        (
            const char* v :
            {
                "OMPI_COMM_WORLD_LOCAL_SIZE", "MPI_LOCALNRANKS",
                "MV2_COMM_WORLD_LOCAL_SIZE", "PMI_LOCAL_SIZE",
                "SLURM_NTASKS_PER_NODE"
            }
        )
        {
            const char* e = std::getenv(v);
            if (e && std::atoi(e) > 0)
            {
                local = std::atoi(e);
                break;
            }
        }
    }
    const label minCellsPerThread = 10000;
    // a rank the launcher bound to some of the node's processors (srun
    // --cpus-per-task, mpirun --map-by slot:PE=N) owns all of them
    const label avail = omp_get_num_procs();
    bool bound = false;
    #ifdef __linux__
    bound = avail < label(sysconf(_SC_NPROCESSORS_ONLN));
    #endif
    const label byProcs = bound ? avail : max(label(1), avail/local);
    const label byCells = max(label(1), nCells/minCellsPerThread);
    const label n = min(byProcs, byCells);
    omp_set_num_threads(n);
    Info<< "OpenMP: " << n << " threads per rank (OMP_NUM_THREADS unset: "
        << avail
        << (
               bound
             ? std::string(" processors bound to this rank, ")
             : " processors for " + std::to_string(local) + " rank(s) on this node, "
           ).c_str()
        << nCells << " cells, at most one thread per " << minCellsPerThread
        << ")" << nl << endl;
    #endif
}


//- The whole solve of one fluid region (with its solids, when
//  COUPLED/solidRegions names them).  flowOnly: one of several fluid regions,
//  flow only, written at flowOnly->finalTime.
void solveRegion
(
    Foam::argList& args,
    Foam::Time& runTime,
    Foam::fvMesh& mesh,
    Foam::multiRegionCase& multiRegion,
    fluidFlowResult* flowOnly
)
{
    setThreads(mesh.nCells());

    // ------------------------------------------------------------ controls
    // Read before the fields, because COUPLED/solveEnergy decides whether the
    // temperature field is constructed at all.
    dictionary coupledDict
    (
        mesh.solution().found("COUPLED")
      ? mesh.solution().subDict("COUPLED")
      : dictionary::null
    );

    // A foamMultiRun case: energy on, its solids, and rhoCp and Pr from the
    // fluid's physical properties, unless COUPLED sets them
    multiRegion.setDefaults(coupledDict);
    if (flowOnly)
    {
        // One of several fluid regions: its flow only. With constant
        // properties and no buoyancy the flow does not depend on T; the
        // temperature of every region is solved afterwards as one system.
        coupledDict.set("solveEnergy", Switch(false));
        coupledDict.remove("solidRegions");
    }

    // ---------------------------------------------- case-aware defaults
    // Entries the case leaves out are chosen from the case, so a COUPLED
    // dictionary with only nOuterIterations runs the fast recipe:
    //   linearSolver       PETSc when built in and the run is parallel or the
    //                      mesh is larger than the direct solver's limit,
    //                      else SparseLU.  The limit is 1000 cells on 2D
    //                      meshes and 500 on 3D ones, where the two cross
    //                      (2D cavity: 0.37 s against 0.33 s at 1024 cells).
    //                      Above it the factorisation's fill-in loses fast,
    //                      in 3D above all: SparseLU took 232 s on the
    //                      12288-cell finnedDuct that PETSc runs in 2.0 s
    //   pseudoTransient    yes for steady runs on PETSc or AmgX
    //                      (pseudoCo default 10)
    //   adaptiveTolerance  yes on PETSc or AmgX for steady runs; transient
    //                      runs get relTol 1e-4 per outer corrector instead
    //   preconditioner     fieldsplit for transient runs on PETSc
    //   pcReuseInterval    8 on PETSc
    // An entry the case sets is never overridden.  The chosen values are
    // written to the log.
    {
        const label nGlobal = returnReduce(mesh.nCells(), sumOp<label>());
        DynamicList<word> chosen;

        if (!coupledDict.found("linearSolver"))
        {
            word b("SparseLU");
            #ifdef HAVE_PETSC
            const label directLimit = mesh.nSolutionD() == 3 ? 500 : 1000;
            if (Pstream::parRun() || nGlobal > directLimit) { b = "PETSc"; }
            #endif
            coupledDict.add("linearSolver", b);
            chosen.append("linearSolver " + b);
        }

        // An iterative backend solves each outer iteration only to the
        // adaptive tolerance, and without pseudo-time damping the Picard
        // iteration then stalls on recirculating flows (a 64k-cell lid-driven
        // cube: no damping stalls, pseudoCo 50 takes 171 outer iterations,
        // pseudoCo 10 takes 55).  The direct SparseLU backend solves exactly
        // and converges fastest undamped (stripChannel: 25 against 35), so
        // both defaults follow the backend.
        const word b(coupledDict.lookup("linearSolver"));
        const bool iterative = (b == "PETSc" || b == "AmgX");

        if
        (
            iterative
         && !coupledDict.found("pseudoTransient")
         && !coupledDict.lookupOrDefault<Switch>("transient", Switch(false))
        )
        {
            coupledDict.add("pseudoTransient", Switch(true));
            chosen.append("pseudoTransient yes");
        }

        // A transient run solves each outer corrector to a fixed relative
        // tolerance: the steady schedule loosens the solves as the outer
        // residual falls, which within a time step lets the pressure residual
        // grow (the Schaefer-Turek cylinder: relTol 0.1, one iteration).
        const bool isTransient =
            coupledDict.lookupOrDefault<Switch>("transient", Switch(false));
        if (iterative && !coupledDict.found("adaptiveTolerance"))
        {
            coupledDict.add("adaptiveTolerance", Switch(!isTransient));
            chosen.append
            (
                word(isTransient ? "adaptiveTolerance no" : "adaptiveTolerance yes")
            );
        }
        if
        (
            iterative && isTransient
         && !coupledDict.lookupOrDefault<Switch>("adaptiveTolerance", Switch(false))
         && !coupledDict.found("relTol")
        )
        {
            coupledDict.add("relTol", 1e-4);
            chosen.append("relTol 1e-4");
        }
        // The block AMG is built for steady systems; with V/dt on the
        // momentum diagonal it needs about 30x the iterations of the
        // field-split Schur preconditioner (transient pitzDaily, dt 5e-5:
        // 149 against 5 per solve, 12x the wall time).
        if
        (
            b == "PETSc" && isTransient
         && !coupledDict.found("preconditioner")
         && !coupledDict.found("petscOptions")
        )
        {
            coupledDict.add("preconditioner", word("fieldsplit"));
            chosen.append("preconditioner fieldsplit");
            if (!coupledDict.found("fallbackPreconditioner"))
            {
                coupledDict.add("fallbackPreconditioner", word("blockAMG"));
                chosen.append("fallbackPreconditioner blockAMG");
            }
        }

        // Rebuilding the PETSc preconditioner every outer iteration costs
        // more than the extra Krylov iterations of reusing it: 64k-cell
        // heated duct 21.5 s rebuilt each iteration, 14.7 s reused for 8.
        if (b == "PETSc" && !coupledDict.found("pcReuseInterval"))
        {
            coupledDict.add("pcReuseInterval", label(8));
            chosen.append("pcReuseInterval 8");
        }

        if (chosen.size())
        {
            Info<< "COUPLED defaults chosen for this case (" << nGlobal
                << " cells):";
            forAll(chosen, i) { Info<< " " << chosen[i] << ";"; }
            Info<< nl << endl;
        }
    }

    #include "createFields.H"

    // Conjugate heat transfer: the solid regions named in COUPLED/solidRegions
    // and the fluid's temperature solved as one system (conjugateEnergy.H).
    autoPtr<conjugateEnergy> conjugate;
    if (solveEnergy && coupledDict.found("solidRegions"))
    {
        conjugate.reset(new conjugateEnergy(mesh, TPtr(), coupledDict));
    }

    const label nOuterIterations =
        coupledDict.lookupOrDefault<label>("nOuterIterations", 100);

    const Switch pseudoTransient
    (
        coupledDict.lookupOrDefault<Switch>("pseudoTransient", Switch(false))
    );
    const scalar pseudoCo =
        coupledDict.lookupOrDefault<scalar>("pseudoCo", 10.0);

    // Transient p-U: the time derivative's V/dt part on the momentum diagonal
    // (and in the Rhie-Chow D_f), its old-time part on the right-hand side.
    const Switch transient
    (
        coupledDict.lookupOrDefault<Switch>("transient", Switch(false))
    );
    // The time scheme is the case's ddtSchemes entry for U (Euler or
    // backward); nOuterCorrectors re-assembles convection with the latest
    // velocity within a time step (Picard), as PIMPLE's outer correctors do.
    // Turbulence and energy are corrected once per step, after the last
    // corrector (PIMPLE's turbOnFinalIterOnly default), with the time
    // derivative their own equations carry.
    word ddtSchemeName("steadyState");
    label nOuterCorrectors = 1;
    bool ddtCorr = true;        // OpenFOAM's transient flux correction
    scalar transientRelTol = 1e-4;  // per corrector, of its initial residual
    scalar ddtPhiCoeff = -1;    // < 0: OpenFOAM's 1 - min(|phiCorr|/|phi|, 1)
    if (transient)
    {
        {
            ITstream& is = mesh.schemes().ddt("ddt(U)");
            ddtSchemeName = word(is);
        }
        if (ddtSchemeName != "Euler" && ddtSchemeName != "backward")
        {
            FatalErrorInFunction
                << "transient p-U implements the Euler and backward ddt"
                << " schemes, not " << ddtSchemeName
                << exit(FatalError);
        }
        if (conjugate.valid())
        {
            conjugate->setTransient(ddtSchemeName == "backward");
        }
        nOuterCorrectors =
            coupledDict.lookupOrDefault<label>("nOuterCorrectors", 1);
        ddtCorr = coupledDict.lookupOrDefault<Switch>("ddtCorr", Switch(true));
        transientRelTol = coupledDict.lookupOrDefault<scalar>("relTol", 1e-4);
        ddtPhiCoeff = coupledDict.lookupOrDefault<scalar>("ddtPhiCoeff", -1);
        if (nOuterCorrectors < 1)
        {
            FatalIOErrorInFunction(coupledDict)
                << "nOuterCorrectors must be >= 1" << exit(FatalIOError);
        }
        // Turbulence (and a segregated T) is solved once per time step, so a
        // relaxation factor below 1 slows its evolution in time
        for (const char* name : {"k", "epsilon", "omega", "nuTilda", "T"})
        {
            if
            (
                mesh.foundObject<volScalarField>(name)
             && mesh.solution().relaxEquation(name)
             && mesh.solution().equationRelaxationFactor(name) < 1
            )
            {
                WarningInFunction
                    << "region " << mesh.name() << ": relaxationFactors relax "
                    << name << " by "
                    << mesh.solution().equationRelaxationFactor(name)
                    << " in a transient run. It is solved once per time step,"
                    << " so the result is not time-accurate; use 1 (the Final"
                    << " entries are not read)." << endl;
            }
        }
        // keep two old time levels of U and phi (and of T) from the first step
        U.oldTime().oldTime();
        phi.oldTime().oldTime();
        if (solveEnergy)
        {
            TPtr().oldTime().oldTime();
        }
        Info<< "COUPLED transient: ddt " << ddtSchemeName
            << ", nOuterCorrectors " << nOuterCorrectors
            << ", ddtCorr " << (ddtCorr ? "yes" : "no");
        if (ddtCorr && ddtPhiCoeff >= 0)
        {
            Info<< " (ddtPhiCoeff " << ddtPhiCoeff << ")";
        }
        Info<< nl << endl;
    }


    // Scale factor on the Rhie-Chow D_f = V/aP.  1 is the natural coupled
    // value (no relaxation exists in a coupled solve).  Segregated SIMPLE
    // implicitly uses alpha_U*V/aP because rAU = 1/UEqn.A() is taken from
    // the RELAXED momentum matrix, so setting this to the reference run's
    // momentum relaxation factor reproduces the segregated discretisation
    // exactly - useful for verification, not for production.
    const scalar rcFactor =
        coupledDict.lookupOrDefault<scalar>("rhieChowFactor", 1.0);

    // ------------------------------- adaptive inner tolerance (Eisenstat-
    // Walker).  The inner Krylov solve does not need to be accurate while
    // the outer Picard iteration is still far from the solution: the forcing
    // term below is loose early and tightens as the NONLINEAR residual falls,
    // which is what avoids both failure modes documented in USAGE 4.1 - a
    // fixed loose tolerance plateaus the outer loop, a fixed tight one makes
    // every outer iteration unaffordable.  Off by default, so an existing
    // case is bit-for-bit unaffected: with the switch off no tolerance is
    // ever pushed to the backend and the dictionary relTol stands alone.
    const Switch adaptiveTolerance
    (
        coupledDict.lookupOrDefault<Switch>("adaptiveTolerance", Switch(false))
    );
    const scalar relTolMax =
        coupledDict.lookupOrDefault<scalar>("relTolMax", 1e-1);
    const scalar relTolMin =
        coupledDict.lookupOrDefault<scalar>("relTolMin", 1e-8);
    const scalar adaptiveGamma =
        coupledDict.lookupOrDefault<scalar>("adaptiveGamma", 0.9);
    const scalar adaptiveAlpha =
        coupledDict.lookupOrDefault<scalar>("adaptiveAlpha", 1.5);

    if (adaptiveTolerance)
    {
        if (relTolMin > relTolMax)
        {
            FatalErrorInFunction
                << "relTolMin (" << relTolMin << ") exceeds relTolMax ("
                << relTolMax << ")" << exit(FatalError);
        }

        Info<< "Adaptive inner tolerance (Eisenstat-Walker): relTol in ["
            << relTolMin << ", " << relTolMax << "], gamma "
            << adaptiveGamma << ", alpha " << adaptiveAlpha << nl << endl;
    }

    scalar resControlU = 1e-5;
    scalar resControlP = 1e-4;

    // Any residualControl key that is not U or p is taken to be a segregated
    // field - a turbulence field solved by momentumTransport->correct(), or T
    // when solveEnergy is on.  Its initial residual is read back from
    // OpenFOAM's own per-time-step residual store through convergenceControl,
    // which is what SIMPLE/PIMPLE use, so the criterion means exactly the same
    // thing as in the segregated solver.  Fields that are never solved are
    // simply not checked (again as in convergenceControl::criteriaSatisfied),
    // which is why a stale `T 1e-6` left in a case with solveEnergy off is
    // inert rather than a run that can never converge.
    DynamicList<word> extraResName;
    DynamicList<scalar> extraResTol;

    if (coupledDict.found("residualControl"))
    {
        const dictionary& rc = coupledDict.subDict("residualControl");
        resControlU = rc.lookupOrDefault<scalar>("U", 1e-5);
        resControlP = rc.lookupOrDefault<scalar>("p", 1e-4);

        const wordList rcKeys(rc.toc());
        forAll(rcKeys, i)
        {
            if (rcKeys[i] == "U" || rcKeys[i] == "p")
            {
                continue;
            }

            extraResName.append(rcKeys[i]);
            extraResTol.append(rc.lookup<scalar>(rcKeys[i]));
        }
    }

    // -1 => not measured yet (field not solved, or first outer iteration)
    scalarField extraRes(extraResName.size(), -1.0);

    if (extraResName.size())
    {
        Info<< "Additional (segregated) residual controls:";
        forAll(extraResName, i)
        {
            Info<< ' ' << extraResName[i] << ' ' << extraResTol[i];
        }
        Info<< nl << endl;
    }

    // ---------------------------------------------------- global indexing
    const globalIndex globalCells(mesh.nCells());

    const label blockSize = 4;
    const label rowStart = blockSize*globalCells.toGlobal(0);
    const label nLocalRows = blockSize*mesh.nCells();
    const label nGlobalRows = blockSize*globalCells.size();

    labelList gCell(mesh.nCells());
    forAll(gCell, celli)
    {
        gCell[celli] = globalCells.toGlobal(celli);
    }

    // Global cell index on the far side of every boundary face (valid for
    // coupled - processor / cyclic - patches; own cell elsewhere)
    labelList nbrGCell;
    syncTools::swapBoundaryCellList(mesh, gCell, nbrGCell);

    // Impermeable constraint patches (symmetry planes, wedges, slip walls)
    // carry EXACTLY zero mass flux.  Their per-component transform
    // coefficients cannot express that on tilted (snappyHexMesh) faces -
    // the diagonal-only representation leaks mass through the plane - so
    // the continuity row and the flux reconstruction treat them like
    // walls.
    auto zeroFluxPatch = [&](const label patchi) -> bool
    {
        const fvPatch& zfp = mesh.boundary()[patchi];
        return
            isA<symmetryFvPatch>(zfp)
         || isA<symmetryPlaneFvPatch>(zfp)
         || isA<wedgeFvPatch>(zfp)
         || isA<slipFvPatchVectorField>(U.boundaryField()[patchi]);
    };

    // --------------------------------------------------- pressure level
    bool pFixedByPatch = false;
    word pFixedPatchName = word::null;
    forAll(p.boundaryField(), patchi)
    {
        if (p.boundaryField()[patchi].fixesValue())
        {
            pFixedByPatch = true;
            pFixedPatchName = mesh.boundary()[patchi].name();
            break;
        }
    }
    {
        label flag = pFixedByPatch ? 1 : 0;
        reduce(flag, maxOp<label>());
        pFixedByPatch = (flag == 1);
    }

    const label pRefCell = coupledDict.lookupOrDefault<label>("pRefCell", 0);
    const scalar pRefValue =
        coupledDict.lookupOrDefault<scalar>("pRefValue", 0.0);

    // pRefCell is a GLOBAL cell index (cell 0 lives on rank 0)
    const label pinRow = blockSize*pRefCell + (blockSize - 1);
    const bool pinPressure = !pFixedByPatch;

    if (pinPressure)
    {
        Info<< "Pressure level: pinned at global cell " << pRefCell
            << " to p = " << pRefValue << nl << endl;
    }
    else
    {
        Info<< "Pressure level: set by fixedValue patch "
            << pFixedPatchName << nl << endl;
    }

    // ------------------------------------------------- empty directions
    const Vector<label> solD(mesh.solutionD());
    bool solveComp[3];
    for (label c = 0; c < 3; c++)
    {
        solveComp[c] = (solD[c] != -1);
    }

    // ------------------------------------------- face geometry constants
    // Seff_f is the effective area vector of the lagged Rhie-Chow term:
    //     Seff = |Sf| * Delta * d      (== Sf on an orthogonal mesh)
    // so that  implicit orthogonal Laplacian + lagged (grad(p).Seff) is the
    // consistent split of the full Rhie-Chow pressure term.
    surfaceVectorField Seff
    (
        IOobject("Seff", runTime.name(), mesh),
        mesh,
        dimensionedVector("Seff", dimArea, vector::zero)
    );
    {
        const surfaceScalarField& magSf = mesh.magSf();
        const surfaceScalarField& nodc = mesh.nonOrthDeltaCoeffs();
        const volVectorField& CC = mesh.C();
        const labelUList& own = mesh.owner();
        const labelUList& nei = mesh.neighbour();

        forAll(own, facei)
        {
            Seff[facei] =
                magSf[facei]*nodc[facei]*(CC[nei[facei]] - CC[own[facei]]);
        }

        forAll(mesh.boundary(), patchi)
        {
            const fvPatch& fvp = mesh.boundary()[patchi];
            const vectorField d(fvp.delta());

            if (fvp.coupled())
            {
                Seff.boundaryFieldRef()[patchi] =
                    magSf.boundaryField()[patchi]
                   *nodc.boundaryField()[patchi]*d;
            }
            else
            {
                Seff.boundaryFieldRef()[patchi] =
                    magSf.boundaryField()[patchi]*fvp.deltaCoeffs()*d;
            }
        }
    }

    // --------------------------------------------------- linear algebra
    coupledLinearSystem sys(blockSize, rowStart, nLocalRows, nGlobalRows);
    autoPtr<coupledSolver> lsolver(coupledSolver::New(coupledDict));

    Info<< "Coupled p-U system: " << nGlobalRows << " unknowns, backend "
        << lsolver->name() << nl << endl;

    scalarField xOld(nLocalRows, 0.0);
    scalarField xNew(nLocalRows, 0.0);
    scalarField Ax(nLocalRows, 0.0);
    scalarField AxRef(nLocalRows, 0.0);
    Map<scalar> xRemote;

    scalar cumulativeContErr = 0.0;

    // Pack the current fields into the local solution vector
    auto packX = [&](scalarField& xv)
    {
        forAll(U, celli)
        {
            xv[blockSize*celli + 0] = U[celli].x();
            xv[blockSize*celli + 1] = U[celli].y();
            xv[blockSize*celli + 2] = U[celli].z();
            xv[blockSize*celli + 3] = p[celli];
        }
    };

    // Values of the cells owned by other ranks, keyed by global row index
    auto buildRemote = [&]()
    {
        xRemote.clear();

        List<vector> nbrU;
        List<scalar> nbrP;
        syncTools::swapBoundaryCellList(mesh, U.primitiveField(), nbrU);
        syncTools::swapBoundaryCellList(mesh, p.primitiveField(), nbrP);

        forAll(mesh.boundary(), patchi)
        {
            const fvPatch& fvp = mesh.boundary()[patchi];

            if (!fvp.coupled() || fvp.size() == 0)
            {
                continue;
            }

            const label bStart = fvp.start() - mesh.nInternalFaces();

            forAll(fvp, i)
            {
                const label g = nbrGCell[bStart + i];

                if (sys.ownRow(blockSize*g))
                {
                    continue;
                }

                xRemote.set(blockSize*g + 0, nbrU[bStart + i].x());
                xRemote.set(blockSize*g + 1, nbrU[bStart + i].y());
                xRemote.set(blockSize*g + 2, nbrU[bStart + i].z());
                xRemote.set(blockSize*g + 3, nbrP[bStart + i]);
            }
        }
    };

    // A velocity component that carries next to none of the flow (the cross-stream
    // component of a periodic or symmetric case) has a normalisation factor made of
    // round-off, so its OpenFOAM-normalised residual stays O(1) and residualControl
    // never fires although the flow is converged. Each velocity component's factor is
    // floored at residualFloor times the largest velocity component's factor.
    const scalar residualFloor =
        coupledDict.lookupOrDefault<scalar>("residualFloor", 1e-3);

    // OpenFOAM-style normalised residual, per block component
    auto blockResiduals = [&](const scalarField& xv, FixedList<scalar, 4>& res)
    {
        // Per-cell sums with OpenMP reductions: plain scalars, one per block
        // component (blockSize is 4).
        const label nC = mesh.nCells();
        const scalar* xp = xv.cdata();

        FixedList<scalar, 4> xRef(0.0);
        {
            scalar s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            #pragma omp parallel for schedule(static) reduction(+:s0,s1,s2,s3)
            for (label celli = 0; celli < nC; celli++)
            {
                const scalar* xc = xp + blockSize*celli;
                s0 += xc[0];
                s1 += xc[1];
                s2 += xc[2];
                s3 += xc[3];
            }
            const scalar s[4] = {s0, s1, s2, s3};
            for (label c = 0; c < blockSize; c++)
            {
                scalar sc = s[c];
                reduce(sc, sumOp<scalar>());
                xRef[c] = sc/max(scalar(globalCells.size()), 1.0);
            }
        }

        sys.multiplyBoth(xv, xRemote, xRef, Ax, AxRef);

        FixedList<scalar, 4> num(0.0);
        FixedList<scalar, 4> den(0.0);
        {
            const scalar* bp = sys.rhs().cdata();
            const scalar* ap = Ax.cdata();
            const scalar* rp = AxRef.cdata();
            scalar n0 = 0, n1 = 0, n2 = 0, n3 = 0;
            scalar d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            #pragma omp parallel for schedule(static) \
                reduction(+:n0,n1,n2,n3,d0,d1,d2,d3)
            for (label celli = 0; celli < nC; celli++)
            {
                const label i = blockSize*celli;
                n0 += mag(bp[i] - ap[i]);
                n1 += mag(bp[i+1] - ap[i+1]);
                n2 += mag(bp[i+2] - ap[i+2]);
                n3 += mag(bp[i+3] - ap[i+3]);
                d0 += mag(ap[i] - rp[i]) + mag(bp[i] - rp[i]);
                d1 += mag(ap[i+1] - rp[i+1]) + mag(bp[i+1] - rp[i+1]);
                d2 += mag(ap[i+2] - rp[i+2]) + mag(bp[i+2] - rp[i+2]);
                d3 += mag(ap[i+3] - rp[i+3]) + mag(bp[i+3] - rp[i+3]);
            }
            num[0] = n0; num[1] = n1; num[2] = n2; num[3] = n3;
            den[0] = d0; den[1] = d1; den[2] = d2; den[3] = d3;
        }

        for (label c = 0; c < blockSize; c++)
        {
            reduce(num[c], sumOp<scalar>());
            reduce(den[c], sumOp<scalar>());
        }
        const scalar denU = max(max(den[0], den[1]), den[2]);
        for (label c = 0; c < blockSize; c++)
        {
            const scalar d = c < 3 ? max(den[c], residualFloor*denU) : den[c];
            res[c] = num[c]/max(d, vSmall);
        }
    };

    // Register coupled p-U residuals in OpenFOAM's per-time-step
    // Residuals<Type> store so function objects such as `residuals` see them
    // alongside the segregated turbulence and energy equations.
    auto recordCoupledResiduals = [&]
    (
        const FixedList<scalar, 4>& r0,
        const FixedList<scalar, 4>& r1,
        const label nIter,
        const bool isConverged
    )
    {
        Residuals<vector>::append
        (
            mesh,
            SolverPerformance<vector>
            (
                lsolver->name(),
                U.name(),
                vector(r0[0], r0[1], r0[2]),
                vector(r1[0], r1[1], r1[2]),
                Vector<label>(nIter, nIter, nIter),
                isConverged,
                false
            )
        );

        Residuals<scalar>::append
        (
            mesh,
            SolverPerformance<scalar>
            (
                lsolver->name(),
                p.name(),
                r0[3],
                r1[3],
                nIter,
                isConverged,
                false
            )
        );
    };

    const word cmptName[4] = {"Ux", "Uy", "Uz", "p"};

    Info<< "\nStarting coupled iteration loop\n" << endl;

    label iter = 0;
    bool converged = false;

    // Eisenstat-Walker state: the nonlinear residual and the forcing term of
    // the previous outer iteration.  Negative means "not measured yet".
    scalar ewResPrev = -1.0;
    scalar ewEtaPrev = -1.0;

    // ------------------------------------------- implicit limitMag on U
    // A limitMag constraint on U that only clips U after the coupled solve
    // never reaches the pressure or the flux, and the next solve undoes the
    // clip, so the outer iterations cannot converge while it is active.
    // With limitMagImplicit (default on) every such constraint also becomes
    // an implicit drag kLim*V on the momentum diagonal of its cells.  kLim is
    // an integral controller, updated once per outer iteration from the
    // UNCLIPPED solution:
    //     kLim <- max(0, kLim + limitMagGain*(aP/V)*(|U|/max - 1))
    // so at a fixed point each cell either carries no drag and |U| <= max,
    // or carries drag and |U| = max, and pressure, flux and velocity are one
    // consistent coupled solution.  Cells below the limit never get a drag,
    // so an inactive limitMag changes nothing.  The post-solve clip stays as
    // a backstop.  On the 2-D porous blockage with the limit below the
    // natural maximum, gain 0.3 converged in 188 outer iterations, 0.2 in 263,
    // and 0.5 oscillated: lower the gain if a case oscillates.
    const bool limitMagImplicit =
        coupledDict.lookupOrDefault<Switch>("limitMagImplicit", true);
    const scalar limitMagGain =
        coupledDict.lookupOrDefault<scalar>("limitMagGain", 0.3);

    scalarField limitUmax(mesh.nCells(), great);
    bool hasLimitMag = false;

    if (limitMagImplicit)
    {
        // The dictionary the fvConstraints mesh object has read: the case's
        // system/fvConstraints, also in a parallel run, where each processor
        // directory has no system/ of its own.
        const dictionary& fvcDict =
            static_cast<const IOdictionary&>(fvConstraints);

        forAllConstIter(dictionary, fvcDict, iter)
        {
            if (!iter().isDict())
            {
                continue;
            }

            const dictionary& d = iter().dict();

            if
            (
                d.lookupOrDefault<word>("type", word::null) != "limitMag"
            )
            {
                continue;
            }

            const dictionary& coeffs = d.optionalSubDict("limitMagCoeffs");

            if (coeffs.lookup<word>("field") != U.name())
            {
                continue;
            }

            const scalar Umax = coeffs.lookup<scalar>("max");

            fvCellZone zone(mesh, coeffs);
            zone.regenerate();
            const labelList& cells = zone.zone();

            forAll(cells, i)
            {
                limitUmax[cells[i]] = min(limitUmax[cells[i]], Umax);
            }

            hasLimitMag = true;

            Info<< "limitMag " << iter().keyword() << ": implicit on "
                << returnReduce(cells.size(), sumOp<label>())
                << " cells, max " << Umax
                << ", gain " << limitMagGain << endl;
        }
    }

    scalarField kLim(hasLimitMag ? mesh.nCells() : 0, 0.0);
    scalarField limitRatio(hasLimitMag ? mesh.nCells() : 0, 0.0);

    if (hasLimitMag)
    {
        forAll(limitRatio, celli)
        {
            limitRatio[celli] = mag(U[celli])/limitUmax[celli];
        }
    }

    const bool timing = coupledDict.lookupOrDefault<bool>("timing", false);
    auto timerLast = std::chrono::steady_clock::now();
    std::string timerLine;
    auto sectionTimer = [&](const char* name)
    {
        const auto now = std::chrono::steady_clock::now();
        if (timing)
        {
            timerLine += std::string(" ") + name + " "
                + std::to_string(std::chrono::duration<double>(now - timerLast).count());
        }
        timerLast = now;
    };

    // In a transient, Time::run() starts, executes and ends the function
    // objects; calling them here as well ran each one twice per step
    if (!transient)
    {
        runTime.functionObjects().start();
    }

    label corr = 0;     // outer corrector within the time step (transient)

    // One of several fluids in a transient: the multi-fluid driver owns the
    // time loop and calls this region's steps
    const bool driven = flowOnly && transient;
    if (flowOnly && bool(flowOnly->next) != transient)
    {
        FatalErrorInFunction
            << "region " << mesh.name() << ": with several fluid regions,"
            << " COUPLED/transient must be the same in every fluid region"
            << exit(FatalError);
    }

    // One outer iteration (steady) or outer corrector (transient); false
    // when the run is over
    auto stepBody = [&]() -> bool
    {
        if (driven)
        {
            if (corr >= nOuterCorrectors)
            {
                corr = 0;
            }
        }
        else if (transient)
        {
            if (corr == 0 || corr >= nOuterCorrectors)
            {
                if (!runTime.run())
                {
                    return false;
                }
                corr = 0;
            }
        }
        else if (iter >= nOuterIterations)
        {
            return false;
        }
        iter++;
        sectionTimer("energy+rest");
        if (timing && !timerLine.empty())
        {
            Info<< "timing:" << timerLine.c_str() << endl;
        }
        timerLine.clear();
        timerLast = std::chrono::steady_clock::now();
        if (!driven && (!transient || corr == 0))
        {
            runTime++;

            Info<< "Time = " << runTime.userTimeName() << nl << endl;
        }
        if (transient)
        {
            corr++;
            if (nOuterCorrectors > 1)
            {
                Info<< "outer corrector " << corr << nl << endl;
            }
        }
        // the last outer corrector of the step (every iteration when steady):
        // turbulence, energy, writing and function objects run on it
        const bool finalCorr = !transient || corr == nOuterCorrectors;

        // ------------------------------------------- momentum operator
        // Identical to the stock incompressibleFluid momentum predictor
        // (applications/modules/incompressibleFluid/momentumPredictor.C)
        // without ddt (steady) and MRF, and crucially UNRELAXED - a coupled
        // solve has no equation relaxation.  fvModels momentum sources
        // (porosityForce, semiImplicitSource, ...) and fvConstraints matrix
        // constraints enter exactly as they do there; everything below reads
        // the matrix through diag()/upper()/lower()/source(), so an implicit
        // source lands on the coupled diagonal (and in aP, hence in the
        // Rhie-Chow D_f, as in rAU = 1/UEqn.A()) and an explicit one on the
        // right-hand side.  For a laminar
        // (Stokes) model divDevSigma expands to
        //     fvm::divc(-nuEff_f*(Sf & dev2(T(grad(U)))), U)
        //   - fvm::laplacian(nuEff_f, U)
        // i.e. exactly the old "-fvm::laplacian(nuf,U) + divDevTauCorrection"
        // pair; for a RAS model nuEff = nu + nut and the whole turbulence
        // machinery (wall functions included) comes with it.
        fvModels.correct();

        fvVectorMatrix UEqn
        (
            fvm::div(phi, U)
          + momentumTransport->divDevSigma(U)
         ==
            fvModels.source(U)
        );

        fvConstraints.constrain(UEqn);

        // Implicit limitMag drag (see its set-up before the outer loop):
        // update kLim from the last unclipped solution, then add kLim*V to
        // the momentum diagonal, so it also enters aP and the Rhie-Chow D_f.
        if (hasLimitMag)
        {
            scalarField& diag = UEqn.diag();
            const scalarField& V = mesh.V();

            label nActive = 0;
            scalar maxRatio = 0;
            scalar maxDragFrac = 0;

            forAll(kLim, celli)
            {
                if (limitUmax[celli] >= great)
                {
                    continue;
                }

                const scalar aPbyV = diag[celli]/V[celli];

                kLim[celli] = max
                (
                    kLim[celli]
                  + limitMagGain*aPbyV*(limitRatio[celli] - 1),
                    scalar(0)
                );

                maxRatio = max(maxRatio, limitRatio[celli]);

                if (kLim[celli] > 0)
                {
                    nActive++;
                    maxDragFrac = max(maxDragFrac, kLim[celli]/aPbyV);
                    diag[celli] += kLim[celli]*V[celli];
                }
            }

            Info<< "limitMag implicit: active cells "
                << returnReduce(nActive, sumOp<label>())
                << ", max |U|/limit " << returnReduce(maxRatio, maxOp<scalar>())
                << ", max drag/aP "
                << returnReduce(maxDragFrac, maxOp<scalar>()) << endl;
        }

        // --------------------------- component-wise coupled diagonal aP
        vectorField aP(mesh.nCells(), vector::zero);
        {
            const scalarField& diag = UEqn.diag();
            forAll(aP, celli)
            {
                aP[celli] = vector(diag[celli], diag[celli], diag[celli]);
            }

            forAll(mesh.boundary(), patchi)
            {
                const labelUList& fc = mesh.boundary()[patchi].faceCells();
                const vectorField& ic = UEqn.internalCoeffs()[patchi];

                forAll(fc, i)
                {
                    aP[fc[i]] += ic[i];
                }
            }
        }

        // ------------------------------- pseudo-transient continuation
        scalarField dtauDiag(mesh.nCells(), 0.0);
        vectorField ddtSrc;     // transient: the old-time part of ddt(U)*V
        scalar cN = 1, cO = 1, cOO = 0;
        if (transient)
        {
            // Euler, or backward with OpenFOAM's coefficients
            // (backwardDdtScheme, variable deltaT), which falls back to Euler
            // on a step whose two old levels are the same time (the first)
            const scalar dt = runTime.deltaTValue();
            const volVectorField& U0 = U.oldTime();
            const volVectorField& U00 = U0.oldTime();
            if
            (
                ddtSchemeName == "backward"
             && U00.timeIndex() != U0.timeIndex()
            )
            {
                const scalar dt0 = runTime.deltaT0Value();
                cOO = dt*dt/(dt0*(dt + dt0));
                cN = 1 + dt/(dt + dt0);
                cO = cN + cOO;
            }
            ddtSrc.setSize(mesh.nCells());
            forAll(dtauDiag, celli)
            {
                const scalar Vdt = mesh.V()[celli]/dt;
                dtauDiag[celli] = cN*Vdt;
                ddtSrc[celli] =
                    Vdt*(cO*U0.primitiveField()[celli] - cOO*U00.primitiveField()[celli]);
                aP[celli] += vector(1, 1, 1)*dtauDiag[celli];
            }
        }
        else if (pseudoTransient)
        {
            scalar Uref = coupledDict.lookupOrDefault<scalar>("pseudoUref", 0);

            if (Uref <= 0)
            {
                Uref = small;

                forAll(U, celli)
                {
                    Uref = max(Uref, mag(U[celli]));
                }

                forAll(U.boundaryField(), patchi)
                {
                    const fvPatchVectorField& pU = U.boundaryField()[patchi];
                    forAll(pU, i)
                    {
                        Uref = max(Uref, mag(pU[i]));
                    }
                }

                reduce(Uref, maxOp<scalar>());
            }

            forAll(dtauDiag, celli)
            {
                const scalar h = std::cbrt(mesh.V()[celli]);
                const scalar Umag =
                    max(mag(U[celli]), 0.05*Uref);
                const scalar dtau = pseudoCo*h/Umag;

                dtauDiag[celli] = mesh.V()[celli]/dtau;
                aP[celli] += vector(1, 1, 1)*dtauDiag[celli];
            }
        }

        // ------------------------------------------------ Rhie-Chow D_f
        // Pseudo-time damping is left out of D_f: it vanishes from the
        // momentum rows at convergence, and in D_f it would make the
        // converged answer depend on pseudoCo (stripChannel pressure drop
        // 0.79304 at pseudoCo 10 against 0.79285 undamped, unchanged by
        // tighter residuals).  A true transient keeps V/dt in D_f.
        forAll(rAU, celli)
        {
            const scalar aPc =
                cmptAv(aP[celli])
              - ((pseudoTransient && !transient) ? dtauDiag[celli] : 0.0);
            rAU[celli] = rcFactor*mesh.V()[celli]/aPc;
        }
        rAU.correctBoundaryConditions();

        const surfaceScalarField Df("Df", fvc::interpolate(rAU));

        // ------------------------------------- lagged pressure gradient
        const volVectorField gradP(fvc::grad(p));
        const surfaceVectorField gradPf(fvc::interpolate(gradP));

        // ------------------------------- transient flux correction
        // OpenFOAM's ddtCorr (ddtScheme::fvcDdtPhiCorr, as in PIMPLE's
        // phiHbyA += interpolate(rAU)*ddtCorr(U, phi)): with V/dt in D_f, the
        // flux would otherwise depend on dt, and a converged steady state
        // would drift when run as a transient.  Explicit: Df times
        // coeff/dt*(cO*(phi0 - flux(U0)) - cOO*(phi00 - flux(U00))), with
        // OpenFOAM's coupling coefficient 1 - min(|phiCorr|/|phi0|, 1), zero on
        // patches where U is fixed.  It enters the continuity rows and the
        // rebuilt flux exactly like the lagged Rhie-Chow term.
        surfaceScalarField ddtFlux
        (
            IOobject("ddtFlux", runTime.name(), mesh),
            mesh,
            dimensionedScalar(phi.dimensions(), 0)
        );
        if (transient && ddtCorr)
        {
            const surfaceScalarField& phi0 = phi.oldTime();
            surfaceScalarField phiCorr
            (
                cO*(phi0 - fvc::flux(U.oldTime()))
            );
            if (cOO != 0)
            {
                phiCorr -=
                    cOO*(phi0.oldTime() - fvc::flux(U.oldTime().oldTime()));
            }
            surfaceScalarField coeff
            (
                1.0
              - min
                (
                    mag(phiCorr)
                   /(mag(phi0) + dimensionedScalar(phi.dimensions(), small)),
                    scalar(1)
                )
            );
            if (ddtPhiCoeff >= 0)
            {
                coeff = dimensionedScalar(dimless, ddtPhiCoeff);
            }
            forAll(U.boundaryField(), patchi)
            {
                if (U.boundaryField()[patchi].fixesValue())
                {
                    coeff.boundaryFieldRef()[patchi] = 0;
                }
            }
            const scalar rDt = 1.0/runTime.deltaTValue();
            ddtFlux.primitiveFieldRef() =
                rDt*Df.primitiveField()*coeff.primitiveField()
               *phiCorr.primitiveField();
            forAll(ddtFlux.boundaryField(), patchi)
            {
                ddtFlux.boundaryFieldRef()[patchi] =
                    rDt*Df.boundaryField()[patchi]
                   *coeff.boundaryField()[patchi]
                   *phiCorr.boundaryField()[patchi];
            }
        }

        sectionTimer("operators");
        // ==================================================== ASSEMBLY
        sys.clear();
        sys.reserve
        (
            blockSize*blockSize*(mesh.nCells() + 2*mesh.nInternalFaces())
        );

        {
            const surfaceScalarField& w = mesh.weights();
            const surfaceVectorField& Sf = mesh.Sf();
            const surfaceScalarField& magSf = mesh.magSf();
            const surfaceScalarField& nodc = mesh.nonOrthDeltaCoeffs();
            const labelUList& own = mesh.owner();
            const labelUList& nei = mesh.neighbour();
            const scalarField& upper = UEqn.upper();
            const scalarField& lower = UEqn.lower();
            const vectorField& Usrc = UEqn.source();

            // ---- momentum diagonal + source, cell loop.
            //      NB: only the RAW lduMatrix diagonal goes in here; the
            //      per-patch internalCoeffs are added in the patch loop
            //      below (aP is the sum of the two and is used for Df only).
            const scalarField& diag = UEqn.diag();

            // The cell and internal-face loops below have a fixed number of
            // entries per item, so each reserves its block with extend() and
            // fills it in parallel at the index add() would have used: the
            // triplets, and so every backend's matrix, are bit-for-bit what
            // the serial loops produced.  Right-hand-side updates that two
            // faces can share stay in a serial loop, in face order.
            label solvedC[3];
            label nS = 0;
            for (label c = 0; c < 3; c++)
            {
                if (solveComp[c]) solvedC[nS++] = c;
            }

            const label nCells = mesh.nCells();
            const label nIntFaces = own.size();
            const scalar* dtp = dtauDiag.cdata();

            {
                const label k0 = sys.extend(3*nCells);
                scalarField& rhs = sys.rhs();
                const label rs = sys.rowStart();

                #pragma omp parallel for schedule(static)
                for (label celli = 0; celli < nCells; celli++)
                {
                    const label r0 = blockSize*gCell[celli];
                    label k = k0 + 3*celli;

                    for (label c = 0; c < 3; c++)
                    {
                        if (!solveComp[c])
                        {
                            // empty direction: U_c = 0
                            sys.set(k++, r0 + c, r0 + c, 1.0);
                            continue;
                        }

                        sys.set(k++, r0 + c, r0 + c, diag[celli] + dtp[celli]);
                        rhs[r0 + c - rs] += Usrc[celli][c];

                        if (transient)
                        {
                            rhs[r0 + c - rs] += ddtSrc[celli][c];
                        }
                        else if (pseudoTransient)
                        {
                            rhs[r0 + c - rs] += dtp[celli]*U[celli][c];
                        }
                    }
                }
            }

            // ---- momentum off-diagonals, internal faces
            {
                const label k0 = sys.extend(2*nS*nIntFaces);

                #pragma omp parallel for schedule(static)
                for (label facei = 0; facei < nIntFaces; facei++)
                {
                    const label rO = blockSize*gCell[own[facei]];
                    const label rN = blockSize*gCell[nei[facei]];
                    label k = k0 + 2*nS*facei;

                    for (label j = 0; j < nS; j++)
                    {
                        const label c = solvedC[j];
                        sys.set(k++, rO + c, rN + c, upper[facei]);
                        sys.set(k++, rN + c, rO + c, lower[facei]);
                    }
                }
            }

            // ---- implicit pressure gradient, internal faces
            //      row(u_P) += Sf.c*(w p_P + (1-w) p_N); row(u_N) -= same
            {
                // Off-diagonal blocks only.  Each cell's own block is summed
                // over its faces below and written once: written per face,
                // those duplicates were 40% of all entries, each copied,
                // sorted and summed again downstream.
                const label k0 = sys.extend(2*nS*nIntFaces);

                #pragma omp parallel for schedule(static)
                for (label facei = 0; facei < nIntFaces; facei++)
                {
                    const label rO = blockSize*gCell[own[facei]];
                    const label rN = blockSize*gCell[nei[facei]];
                    const scalar wf = w[facei];
                    const vector& Sff = Sf[facei];
                    label k = k0 + 2*nS*facei;

                    for (label j = 0; j < nS; j++)
                    {
                        const label c = solvedC[j];
                        sys.set(k++, rO + c, rN + 3,  Sff[c]*(1.0 - wf));
                        sys.set(k++, rN + c, rO + 3, -Sff[c]*wf);
                    }
                }
            }

            // ---- continuity rows, internal faces
            {
                const label k0 = sys.extend((2*nS + 2)*nIntFaces);

                #pragma omp parallel for schedule(static)
                for (label facei = 0; facei < nIntFaces; facei++)
                {
                    const label rO = blockSize*gCell[own[facei]];
                    const label rN = blockSize*gCell[nei[facei]];
                    const scalar wf = w[facei];
                    const vector& Sff = Sf[facei];
                    label k = k0 + (2*nS + 2)*facei;

                    const scalar Cf = Df[facei]*magSf[facei]*nodc[facei];

                    for (label j = 0; j < nS; j++)
                    {
                        const label c = solvedC[j];
                        sys.set(k++, rO + 3, rN + c,  (1.0 - wf)*Sff[c]);
                        sys.set(k++, rN + 3, rO + c, -wf*Sff[c]);
                    }

                    sys.set(k++, rO + 3, rN + 3, -Cf);
                    sys.set(k++, rN + 3, rO + 3, -Cf);
                }

                // Each cell's own block from its internal faces, summed per
                // cell (no write conflicts between threads) and written
                // once: the velocity-pressure and pressure-velocity entries
                // of each solved component and the Rhie-Chow pressure
                // diagonal.
                const cellList& cellFaces = mesh.cells();
                const label kc = sys.extend((2*nS + 1)*nCells);

                #pragma omp parallel for schedule(static)
                for (label celli = 0; celli < nCells; celli++)
                {
                    vector up(Zero);    // velocity rows, pressure column
                    vector pu(Zero);    // pressure row, velocity columns
                    scalar pp = 0;

                    for (const label facei : cellFaces[celli])
                    {
                        if (facei >= nIntFaces) continue;
                        const scalar wf = w[facei];
                        const vector& Sff = Sf[facei];
                        if (own[facei] == celli)
                        {
                            up += Sff*wf;
                            pu += wf*Sff;
                        }
                        else
                        {
                            up -= Sff*(1.0 - wf);
                            pu -= (1.0 - wf)*Sff;
                        }
                        pp += Df[facei]*magSf[facei]*nodc[facei];
                    }

                    const label r0 = blockSize*gCell[celli];
                    label k = kc + (2*nS + 1)*celli;
                    for (label j = 0; j < nS; j++)
                    {
                        const label c = solvedC[j];
                        sys.set(k++, r0 + c, r0 + 3, up[c]);
                        sys.set(k++, r0 + 3, r0 + c, pu[c]);
                    }
                    sys.set(k++, r0 + 3, r0 + 3, pp);
                }

                // lagged Rhie-Chow source: two faces may share a row
                forAll(own, facei)
                {
                    const label rO = blockSize*gCell[own[facei]];
                    const label rN = blockSize*gCell[nei[facei]];
                    const scalar gl =
                        Df[facei]*(gradPf[facei] & Seff[facei])
                      + ddtFlux[facei];

                    sys.addRhs(rO + 3, -gl);
                    sys.addRhs(rN + 3,  gl);
                }
            }

            // ---- boundary patches
            forAll(mesh.boundary(), patchi)
            {
                const fvPatch& fvp = mesh.boundary()[patchi];

                if (fvp.size() == 0)
                {
                    continue;
                }

                const labelUList& fc = fvp.faceCells();
                const vectorField& pSf = Sf.boundaryField()[patchi];
                const scalarField& pMagSf = magSf.boundaryField()[patchi];
                const scalarField& pDf = Df.boundaryField()[patchi];
                const scalarField& pw = w.boundaryField()[patchi];
                const vectorField& pSeff = Seff.boundaryField()[patchi];

                const vectorField& ic = UEqn.internalCoeffs()[patchi];
                const vectorField& bc = UEqn.boundaryCoeffs()[patchi];

                const label bStart =
                    fvp.start() - mesh.nInternalFaces();

                if (fvp.coupled())
                {
                    // ---------------- processor / cyclic: like an internal
                    // face whose neighbour lives elsewhere
                    const scalarField& pNodc =
                        nodc.boundaryField()[patchi];
                    const vectorField& pGradPf =
                        gradPf.boundaryField()[patchi];

                    forAll(fc, i)
                    {
                        const label rO = blockSize*gCell[fc[i]];
                        const label rR = blockSize*nbrGCell[bStart + i];
                        const scalar wf = pw[i];
                        const vector& Sff = pSf[i];

                        // momentum: internalCoeffs -> diagonal,
                        //           -boundaryCoeffs -> remote column
                        for (label c = 0; c < 3; c++)
                        {
                            if (!solveComp[c]) continue;

                            sys.add(rO + c, rO + c, ic[i][c]);
                            sys.add(rO + c, rR + c, -bc[i][c]);

                            // implicit pressure gradient
                            sys.add(rO + c, rO + 3, Sff[c]*wf);
                            sys.add(rO + c, rR + 3, Sff[c]*(1.0 - wf));

                            // continuity: velocity part
                            sys.add(rO + 3, rO + c, wf*Sff[c]);
                            sys.add(rO + 3, rR + c, (1.0 - wf)*Sff[c]);
                        }

                        const scalar Cf = pDf[i]*pMagSf[i]*pNodc[i];
                        sys.add(rO + 3, rO + 3,  Cf);
                        sys.add(rO + 3, rR + 3, -Cf);

                        sys.addRhs
                        (
                            rO + 3,
                           -pDf[i]*(pGradPf[i] & pSeff[i])
                          - ddtFlux.boundaryField()[patchi][i]
                        );
                    }
                }
                else
                {
                    // ---------------- genuine boundary
                    const tmp<scalarField> tpIC
                    (
                        p.boundaryField()[patchi].valueInternalCoeffs(pw)
                    );
                    const tmp<scalarField> tpBC
                    (
                        p.boundaryField()[patchi].valueBoundaryCoeffs(pw)
                    );
                    const scalarField& pIC = tpIC();
                    const scalarField& pBC = tpBC();

                    const tmp<vectorField> tuIC
                    (
                        U.boundaryField()[patchi].valueInternalCoeffs(pw)
                    );
                    const tmp<vectorField> tuBC
                    (
                        U.boundaryField()[patchi].valueBoundaryCoeffs(pw)
                    );
                    const vectorField& uIC = tuIC();
                    const vectorField& uBC = tuBC();

                    // Rhie-Chow pressure terms are active only where the
                    // velocity is NOT prescribed (inlets and no-slip walls
                    // carry an exactly known flux)
                    const bool rcActive =
                        !U.boundaryField()[patchi].fixesValue();

                    const tmp<scalarField> tpgIC
                    (
                        p.boundaryField()[patchi].gradientInternalCoeffs()
                    );
                    const tmp<scalarField> tpgBC
                    (
                        p.boundaryField()[patchi].gradientBoundaryCoeffs()
                    );
                    const scalarField& pgIC = tpgIC();
                    const scalarField& pgBC = tpgBC();

                    const bool zeroFlux = zeroFluxPatch(patchi);

                    forAll(fc, i)
                    {
                        const label celli = fc[i];
                        const label rO = blockSize*gCell[celli];
                        const vector& Sff = pSf[i];

                        for (label c = 0; c < 3; c++)
                        {
                            if (!solveComp[c]) continue;

                            // momentum boundary contributions
                            sys.add(rO + c, rO + c, ic[i][c]);
                            sys.addRhs(rO + c, bc[i][c]);

                            // implicit pressure gradient
                            sys.add(rO + c, rO + 3, Sff[c]*pIC[i]);
                            sys.addRhs(rO + c, -Sff[c]*pBC[i]);

                            // continuity: velocity part (identically zero
                            // through impermeable constraint patches)
                            if (!zeroFlux)
                            {
                                sys.add(rO + 3, rO + c, Sff[c]*uIC[i][c]);
                                sys.addRhs(rO + 3, -Sff[c]*uBC[i][c]);
                            }
                        }

                        if (rcActive && !zeroFlux)
                        {
                            // flux_p = -Df |Sf| (pgIC p_P + pgBC)
                            sys.add
                            (
                                rO + 3,
                                rO + 3,
                               -pDf[i]*pMagSf[i]*pgIC[i]
                            );
                            sys.addRhs
                            (
                                rO + 3,
                                pDf[i]*pMagSf[i]*pgBC[i]
                            );

                            // lagged Rhie-Chow term (and ddtCorr)
                            sys.addRhs
                            (
                                rO + 3,
                               -pDf[i]*(gradP[celli] & pSeff[i])
                              - ddtFlux.boundaryField()[patchi][i]
                            );
                        }
                    }
                }
            }
        }

        if (pinPressure)
        {
            sys.setRowIdentity(pinRow, pRefValue);
        }

        sectionTimer("assembly");
        // ================================================== RESIDUALS
        packX(xOld);
        buildRemote();

        FixedList<scalar, 4> res0(0.0);
        blockResiduals(xOld, res0);

        converged =
        (
            iter > 1
         && res0[0] < resControlU
         && res0[1] < resControlU
         && res0[2] < resControlU
         && res0[3] < resControlP
        );

        // Segregated (turbulence) fields, measured at the end of the previous
        // outer iteration.  A negative entry means "never solved" -> not
        // checked, exactly as convergenceControl treats an absent field.
        forAll(extraRes, i)
        {
            if (extraRes[i] >= 0 && extraRes[i] >= extraResTol[i])
            {
                converged = false;
            }
        }

        if (!transient && converged)
        {
            recordCoupledResiduals(res0, res0, 0, true);

            for (label c = 0; c < blockSize; c++)
            {
                Info<< lsolver->name() << ":  Solving for " << cmptName[c]
                    << ", Initial residual = " << res0[c]
                    << ", Final residual = " << res0[c]
                    << ", No Iterations 0" << endl;
            }

            Info<< nl << "COUPLED solution converged in " << iter
                << " iterations" << nl << endl;

            if (!flowOnly)
            {
                runTime.writeNow();
                writeMultiRegionPressure();
            }
            runTime.functionObjects().execute();

            Info<< "ExecutionTime = " << runTime.elapsedCpuTime() << " s"
                << "  ClockTime = " << runTime.elapsedClockTime() << " s"
                << nl << endl;

            return false;
        }

        sectionTimer("residuals");

        // A transient solves each corrector to relTol of ITS OWN initial
        // residual.  PETSc's default test is relative to ||b||, which in a
        // transient holds V/dt*U_old: with the solve warm-started from the
        // previous corrector it passes before the first iteration, and the
        // pressure is not solved at all (pitzDaily at dt 5e-5: one iteration
        // per solve, the p residual unchanged).  setRelTol also selects the
        // initial-residual test.
        if (transient && !adaptiveTolerance)
        {
            lsolver->setRelTol(transientRelTol);
        }
        // ================================ adaptive inner tolerance (E-W)
        // The nonlinear residual driving the forcing term is the SAME
        // normalised block residual the convergence test above uses, reduced
        // to one number by taking the worst block - no second measure is
        // introduced, so the schedule is tied to exactly the quantity the run
        // is judged on.  Nothing here runs, and nothing is pushed to the
        // backend, unless adaptiveTolerance is on.
        if (adaptiveTolerance)
        {
            const scalar ewRes =
                max(max(res0[0], res0[1]), max(res0[2], res0[3]));

            scalar eta = relTolMax;

            if (iter > 1 && ewResPrev > 0 && ewEtaPrev > 0)
            {
                // std::pow, not pow: Foam::pow(dimensionedScalar, ...) makes
                // the unqualified call ambiguous, exactly as Foam::cbrt does
                // in the pseudo-transient block above.
                eta = adaptiveGamma*std::pow(ewRes/ewResPrev, adaptiveAlpha);

                // Standard safeguard against over-loosening: do not let the
                // forcing term drop faster than the previous one squared-ish
                // when that previous term was still large.
                const scalar ewSafe =
                    adaptiveGamma*std::pow(ewEtaPrev, adaptiveAlpha);

                if (ewSafe > 0.1)
                {
                    eta = max(eta, ewSafe);
                }
            }

            eta = min(relTolMax, max(relTolMin, eta));

            lsolver->setRelTol(eta);

            // Separate line, deliberately not in the "Solving for" format, so
            // foamLog and PyFoam residual parsing is untouched.
            Info<< "adaptive inner tolerance: relTol = " << eta
                << ", nonlinear residual = " << ewRes
                << ", previous = " << ewResPrev << endl;

            ewResPrev = ewRes;
            ewEtaPrev = eta;
        }

        sectionTimer("tolerance");
        // ====================================================== SOLVE
        xNew = xOld;
        const label nLinIter = lsolver->solve(sys, xNew);

        forAll(U, celli)
        {
            U[celli] = vector
            (
                xNew[blockSize*celli + 0],
                xNew[blockSize*celli + 1],
                xNew[blockSize*celli + 2]
            );
            p[celli] = xNew[blockSize*celli + 3];
        }
        U.correctBoundaryConditions();
        p.correctBoundaryConditions();

        buildRemote();

        FixedList<scalar, 4> res1(0.0);
        blockResiduals(xNew, res1);
        recordCoupledResiduals(res0, res1, nLinIter, false);

        for (label c = 0; c < blockSize; c++)
        {
            Info<< lsolver->name() << ":  Solving for " << cmptName[c]
                << ", Initial residual = " << res0[c]
                << ", Final residual = " << res1[c]
                << ", No Iterations " << nLinIter << endl;
        }

        sectionTimer("solve+residuals");
        // ================================ conservative Rhie-Chow flux
        // Uses the SAME Df and the SAME lagged gradient as the assembly,
        // so div(phi) == 0 to machine precision in every cell.
        {
            const surfaceScalarField& w = mesh.weights();
            const surfaceVectorField& Sf = mesh.Sf();
            const surfaceScalarField& magSf = mesh.magSf();
            const surfaceScalarField& nodc = mesh.nonOrthDeltaCoeffs();
            const labelUList& own = mesh.owner();
            const labelUList& nei = mesh.neighbour();

            forAll(own, facei)
            {
                const label o = own[facei];
                const label n = nei[facei];
                const scalar wf = w[facei];

                const vector Uf(wf*U[o] + (1.0 - wf)*U[n]);
                const scalar Cf = Df[facei]*magSf[facei]*nodc[facei];

                phi[facei] =
                    (Uf & Sf[facei])
                  - Cf*(p[n] - p[o])
                  + Df[facei]*(gradPf[facei] & Seff[facei])
                  + ddtFlux[facei];
            }

            List<vector> nbrU;
            List<scalar> nbrP;
            syncTools::swapBoundaryCellList(mesh, U.primitiveField(), nbrU);
            syncTools::swapBoundaryCellList(mesh, p.primitiveField(), nbrP);

            forAll(mesh.boundary(), patchi)
            {
                const fvPatch& fvp = mesh.boundary()[patchi];

                if (fvp.size() == 0)
                {
                    continue;
                }

                fvsPatchScalarField& pphi = phi.boundaryFieldRef()[patchi];

                const labelUList& fc = fvp.faceCells();
                const vectorField& pSf = Sf.boundaryField()[patchi];
                const scalarField& pMagSf = magSf.boundaryField()[patchi];
                const scalarField& pDf = Df.boundaryField()[patchi];
                const scalarField& pw = w.boundaryField()[patchi];
                const vectorField& pSeff = Seff.boundaryField()[patchi];
                const label bStart =
                    fvp.start() - mesh.nInternalFaces();

                if (fvp.coupled())
                {
                    const scalarField& pNodc = nodc.boundaryField()[patchi];
                    const vectorField& pGradPf =
                        gradPf.boundaryField()[patchi];

                    forAll(fc, i)
                    {
                        const scalar wf = pw[i];
                        const vector Uf
                        (
                            wf*U[fc[i]] + (1.0 - wf)*nbrU[bStart + i]
                        );
                        const scalar Cf = pDf[i]*pMagSf[i]*pNodc[i];

                        pphi[i] =
                            (Uf & pSf[i])
                          - Cf*(nbrP[bStart + i] - p[fc[i]])
                          + pDf[i]*(pGradPf[i] & pSeff[i])
                          + ddtFlux.boundaryField()[patchi][i];
                    }
                }
                else
                {
                    const tmp<vectorField> tuIC
                    (
                        U.boundaryField()[patchi].valueInternalCoeffs(pw)
                    );
                    const tmp<vectorField> tuBC
                    (
                        U.boundaryField()[patchi].valueBoundaryCoeffs(pw)
                    );
                    const vectorField& uIC = tuIC();
                    const vectorField& uBC = tuBC();

                    const bool rcActive =
                        !U.boundaryField()[patchi].fixesValue();

                    const tmp<scalarField> tpgIC
                    (
                        p.boundaryField()[patchi].gradientInternalCoeffs()
                    );
                    const tmp<scalarField> tpgBC
                    (
                        p.boundaryField()[patchi].gradientBoundaryCoeffs()
                    );
                    const scalarField& pgIC = tpgIC();
                    const scalarField& pgBC = tpgBC();

                    const bool zeroFlux = zeroFluxPatch(patchi);

                    forAll(fc, i)
                    {
                        const label celli = fc[i];

                        if (zeroFlux)
                        {
                            pphi[i] = 0.0;
                            continue;
                        }

                        scalar f = 0.0;

                        for (label c = 0; c < 3; c++)
                        {
                            f += pSf[i][c]*(uIC[i][c]*U[celli][c] + uBC[i][c]);
                        }

                        if (rcActive)
                        {
                            f -=
                                pDf[i]*pMagSf[i]
                               *(pgIC[i]*p[celli] + pgBC[i]);
                            f += pDf[i]*(gradP[celli] & pSeff[i]);
                            f += ddtFlux.boundaryField()[patchi][i];
                        }

                        pphi[i] = f;
                    }
                }
            }
        }

        sectionTimer("flux");
        // ======================================== continuity reporting
        {
            scalarField divPhi(mesh.nCells(), 0.0);
            const labelUList& own = mesh.owner();
            const labelUList& nei = mesh.neighbour();

            forAll(own, facei)
            {
                divPhi[own[facei]] += phi[facei];
                divPhi[nei[facei]] -= phi[facei];
            }

            forAll(mesh.boundary(), patchi)
            {
                const labelUList& fc = mesh.boundary()[patchi].faceCells();
                const fvsPatchScalarField& pphi =
                    phi.boundaryField()[patchi];

                forAll(fc, i)
                {
                    divPhi[fc[i]] += pphi[i];
                }
            }

            scalar sumLocal = 0.0;
            scalar sumLocalNoPin = 0.0;
            scalar sumGlobal = 0.0;
            scalar maxLocal = 0.0;

            for (label celli = 0; celli < mesh.nCells(); celli++)
            {
                sumLocal += mag(divPhi[celli]);
                sumGlobal += divPhi[celli];
                maxLocal = max(maxLocal, mag(divPhi[celli]));

                if (!(pinPressure && gCell[celli] == pRefCell))
                {
                    sumLocalNoPin += mag(divPhi[celli]);
                }
            }

            reduce(sumLocal, sumOp<scalar>());
            reduce(sumLocalNoPin, sumOp<scalar>());
            reduce(sumGlobal, sumOp<scalar>());
            reduce(maxLocal, maxOp<scalar>());

            scalar refFlux = 0.0;
            forAll(phi.primitiveField(), facei)
            {
                refFlux += mag(phi[facei]);
            }
            forAll(mesh.boundary(), patchi)
            {
                const fvsPatchScalarField& pphi =
                    phi.boundaryField()[patchi];
                forAll(pphi, i)
                {
                    refFlux += mag(pphi[i]);
                }
            }
            reduce(refFlux, sumOp<scalar>());
            refFlux = max(refFlux, vSmall);

            cumulativeContErr += sumGlobal;

            Info<< "time step continuity errors : sum local = " << sumLocal
                << ", global = " << sumGlobal
                << ", cumulative = " << cumulativeContErr << endl;

            Info<< "coupled assembly check: sum|div(phi)| = " << sumLocal
                << " (excl. pRef cell " << sumLocalNoPin << ")"
                << ", max|div(phi)| = " << maxLocal
                << ", normalised = " << sumLocalNoPin/refFlux << endl;
        }

        // ================================== field constraints (limitMag...)
        // As after the stock momentum predictor and pressure corrector:
        // applied to U only.  phi is left as the conservative coupled flux
        // just built, so continuity stays exact; the constrained U is what
        // the turbulence update, the next outer iteration and the written
        // field see.  The implicit limitMag drag is driven by the solution
        // BEFORE this clip.
        if (hasLimitMag)
        {
            forAll(limitRatio, celli)
            {
                limitRatio[celli] = mag(U[celli])/limitUmax[celli];
            }
        }

        if (fvConstraints.constrain(U))
        {
            U.correctBoundaryConditions();
        }

        sectionTimer("continuity");
        // ================================ segregated turbulence update
        // phi has just been rebuilt from the coupled solution, so the
        // transport equations see the same conservative flux the coupled
        // system produced - the turbulence model must never run on a stale
        // flux.  correct() solves k/epsilon/omega/... with the fvSolution
        // "solvers" and "relaxationFactors" entries and prints the standard
        // "Solving for k, Initial residual = ..." lines, so the log stays
        // foamLog/PyFoam parseable.  For a laminar (Stokes) model both calls
        // are no-ops, which is why the laminar path is bit-for-bit unchanged.
        if (finalCorr)
        {
            if (viscosity.valid())
            {
                viscosity->correct();
            }
            momentumTransport->correct();
        }

        sectionTimer("turbulence");
        // ================================== segregated energy transport
        // Solved on the SAME conservative Rhie-Chow flux the coupled system
        // produced, and after the turbulence update so that nut is the one
        // just corrected on that flux.  The equation, the relaxation lookup
        // and the residual bookkeeping are the ones a segregated solver uses,
        // so `foamRun -solver incompressibleFluid` plus the stock
        // scalarTransport functionObject solves the identical discrete
        // equation - which is what doc/VALIDATION.md 7 measures.
        //
        // T is a PASSIVE scalar: constant properties, no buoyancy, no
        // viscous heating, so nothing computed here re-enters the momentum
        // rows and the coupled assembly is untouched.  doc/USAGE.md 9 states
        // the limits that follow.
        if (solveEnergy && finalCorr)
        {
            volScalarField& T = TPtr();

            // Simple gradient-diffusion hypothesis.  Identical to the D of
            // the scalarTransport functionObject with alphal = 1/Pr and
            // alphat = 1/Prt, which is what makes that function object an
            // exact segregated reference.  nut() is a zero field for a
            // laminar model, leaving alphaEff = nu/Pr.
            const volScalarField alphaEff
            (
                "alphaEff",
                momentumTransport->nu()/Pr + momentumTransport->nut()/Prt
            );

            // No-op unless relaxationFactors/equations carries a T entry:
            // with no entry fvMatrix::relaxationFactor() returns 0 and
            // relax() returns immediately.  Same mechanism, same key and
            // same behaviour as the turbulence equations, rather than a
            // private relaxation control.
            if (conjugate.valid())
            {
                // Fluid and solids in one system; same fluid equation,
                // which conjugateEnergy builds itself - the segregated TEqn
                // is not formed here (it was, unused, before: the whole
                // fluid operator twice per outer iteration).
                conjugate->solve(phi, alphaEff);
            }
            else
            {
                fvScalarMatrix TEqn
                (
                    fvm::div(phi, T, multiRegionCase::TdivScheme(mesh))
                  - fvm::laplacian(alphaEff, T)
                );
                if (transient)
                {
                    TEqn += fvm::ddt(T);
                }

                TEqn.relax();

                TEqn.solve();
            }

            // Discrete energy balance, the temperature counterpart of the
            // continuity check above and a permanent verification print.
            // Summing the assembled equation over every cell telescopes the
            // internal faces away and leaves exactly the boundary fluxes, so
            // on a converged solution the net convective outflow of T must
            // equal the net diffusive influx.  Both sums are taken with the
            // boundary conditions' own coefficient functions, so they are the
            // fluxes the matrix used and not a reconstruction of them (the
            // explicit non-orthogonal correction of the laplacian is the one
            // term outside this identity, exactly as for the pressure).
            scalar hOut = 0.0;      // sum_b phi_b T_b       [K m^3/s]
            scalar qBoundary = 0.0; // sum_b alphaEff |Sf| snGrad(T)
            scalar qWall = 0.0;     // the same, wall patches only

            forAll(mesh.boundary(), patchi)
            {
                const fvPatch& fvp = mesh.boundary()[patchi];

                if (fvp.size() == 0 || fvp.coupled())
                {
                    continue;
                }

                const fvPatchScalarField& pT = T.boundaryField()[patchi];
                const scalarField& pAlpha =
                    alphaEff.boundaryField()[patchi];
                const scalarField& pMagSf =
                    mesh.magSf().boundaryField()[patchi];
                const fvsPatchScalarField& pphi =
                    phi.boundaryField()[patchi];
                const labelUList& fc = fvp.faceCells();

                const tmp<scalarField> tgIC(pT.gradientInternalCoeffs());
                const tmp<scalarField> tgBC(pT.gradientBoundaryCoeffs());
                const scalarField& gIC = tgIC();
                const scalarField& gBC = tgBC();

                const bool isWall = isA<wallFvPatch>(fvp);

                forAll(fc, i)
                {
                    const scalar q =
                        pAlpha[i]*pMagSf[i]*(gIC[i]*T[fc[i]] + gBC[i]);

                    hOut += pphi[i]*pT[i];
                    qBoundary += q;

                    if (isWall)
                    {
                        qWall += q;
                    }
                }
            }

            reduce(hOut, sumOp<scalar>());
            reduce(qBoundary, sumOp<scalar>());
            reduce(qWall, sumOp<scalar>());

            const scalar imbalance = hOut - qBoundary;
            const scalar qScale =
                max(max(mag(hOut), mag(qBoundary)), vSmall);

            Info<< "coupled energy check: wall heat flux = " << qWall
                << ", enthalpy outflow = " << hOut
                << ", boundary diffusion = " << qBoundary
                << ", imbalance = " << 100.0*imbalance/qScale << " %"
                << endl;
        }

        // Read back the initial residuals of the segregated fields for the
        // next outer iteration's convergence test
        if (extraResName.size())
        {
            const DynamicList<word> resFields
            (
                convergenceControl::getFieldNames(mesh)
            );

            forAll(extraResName, i)
            {
                bool haveField = false;
                forAll(resFields, j)
                {
                    if (resFields[j] == extraResName[i])
                    {
                        haveField = true;
                        break;
                    }
                }

                if (!haveField)
                {
                    continue;
                }

                scalar r0 = -1.0;
                scalar r = -1.0;
                convergenceControl::getInitialResiduals
                (
                    mesh,
                    extraResName[i],
                    0,
                    r0,
                    r
                );
                extraRes[i] = r0;
            }
        }

        if (flowOnly)
        {
            // written once, at the end (multi-fluid driver)
        }
        else if (!transient && iter == nOuterIterations)
        {
            runTime.writeNow();
            writeMultiRegionPressure();
        }
        else if (finalCorr)
        {
            runTime.write();
            writeMultiRegionPressure();
        }

        if (!transient)
        {
            runTime.functionObjects().execute();
        }

        if (!driven)
        {
            Info<< "ExecutionTime = " << runTime.elapsedCpuTime() << " s"
                << "  ClockTime = " << runTime.elapsedClockTime() << " s"
                << nl << endl;
        }
        return true;
    };

    if (driven)
    {
        flowOnly->phiPtr = &phi;
        flowOnly->alphaEffFn = [&]()
        {
            return tmp<volScalarField>
            (
                new volScalarField
                (
                    IOobject
                    (
                        "alphaEff", runTime.name(), mesh,
                        IOobject::NO_READ, IOobject::NO_WRITE, false
                    ),
                    momentumTransport->nu()/Pr + momentumTransport->nut()/Prt
                )
            );
        };
        flowOnly->step = [&]()
        {
            do
            {
                stepBody();
            } while (corr < nOuterCorrectors);
        };
        flowOnly->writeExtra = [&]() { writeMultiRegionPressure(); };
        flowOnly->next();
        converged = true;
    }
    else
    {
        while (stepBody()) {}
    }

    if (!transient && !converged)
    {
        Info<< nl << "COUPLED did NOT converge within " << nOuterIterations
            << " outer iterations" << nl << endl;
        if (iter == 0 && !flowOnly)
        {
            runTime.writeNow();
            writeMultiRegionPressure();
        }
    }

    if (driven)
    {
        if (multiRegion.thermoFluid && mesh.foundObject<volScalarField>("nut"))
        {
            multiRegion.writeAlphat(mesh, momentumTransport->nut()());
        }
    }
    else if (flowOnly)
    {
        // Write this fluid's flow at the common final time, and hand its
        // flux and effective diffusivity to the temperature solve
        runTime.setTime(flowOnly->finalTime, runTime.timeIndex());
        runTime.writeNow();
        writeMultiRegionPressure();
        if (multiRegion.thermoFluid && mesh.foundObject<volScalarField>("nut"))
        {
            multiRegion.writeAlphat(mesh, momentumTransport->nut()());
        }
        flowOnly->iterations = iter;
        flowOnly->converged = converged;
        flowOnly->rhoCp = coupledDict.lookupOrDefault<scalar>("rhoCp", 1.0);
        flowOnly->phi.reset
        (
            new surfaceScalarField
            (
                IOobject
                (
                    "phi", runTime.name(), mesh,
                    IOobject::NO_READ, IOobject::NO_WRITE, false
                ),
                phi
            )
        );
        flowOnly->alphaEff.reset
        (
            new volScalarField
            (
                IOobject
                (
                    "alphaEff", runTime.name(), mesh,
                    IOobject::NO_READ, IOobject::NO_WRITE, false
                ),
                momentumTransport->nu()/Pr + momentumTransport->nut()/Prt
            )
        );
    }

    if (!transient)
    {
        runTime.functionObjects().end();
    }

    if (conjugate.valid())
    {
        conjugate->cyclicCheck();
    }

    // Cyclic flux check: the face fluxes on the two sides of each cyclic pair
    // must be equal and opposite, or mass (and, in a conjugate case, the heat
    // it carries) is not conserved across the pair. Reported, not enforced.
    forAll(mesh.boundary(), patchi)
    {
        const fvPatch& fvp = mesh.boundary()[patchi];
        if (!isA<cyclicFvPatch>(fvp) || fvp.size() == 0) continue;
        const cyclicFvPatch& cyc = refCast<const cyclicFvPatch>(fvp);
        if (!cyc.owner()) continue;
        const scalarField& a = phi.boundaryField()[patchi];
        const scalarField& b = phi.boundaryField()[cyc.nbrPatchIndex()];
        scalar maxMismatch = 0, maxFlux = 0, net = 0;
        forAll(a, i)
        {
            maxMismatch = max(maxMismatch, mag(a[i] + b[i]));
            maxFlux = max(maxFlux, mag(a[i]));
            net += a[i];
        }
        reduce(maxMismatch, maxOp<scalar>());
        reduce(maxFlux, maxOp<scalar>());
        reduce(net, sumOp<scalar>());
        Info<< "cyclic flux check: " << fvp.name() << " <-> "
            << mesh.boundary()[cyc.nbrPatchIndex()].name()
            << ": net flux " << net << ", max |phi + phi_nbr| = " << maxMismatch
            << " (max |phi| " << maxFlux << ")" << endl;
    }

}


//- A foamMultiRun case with several fluid regions: each fluid's flow in
//  turn, then the temperature of every region as one system
void solveMultiFluid
(
    Foam::argList& args,
    Foam::Time& runTime,
    Foam::multiRegionCase& multiRegion
)
{
    // Printed by every build (with or without PETSc), so a launcher can tell
    // this program from one without the fix by its text.
    Info<< "PETSc (when built in) held for every fluid region" << nl << endl;

    const wordList names(multiRegion.fluids);
    const label nF = names.size();

    Info<< "Several fluid regions " << names << ": the flow of each is solved"
        << " in turn (constant properties, no buoyancy: the flow does not"
        << " depend on T), then the temperature of every region as one"
        << " system. Results are written at endTime ("
        << runTime.endTime().value() << ")." << nl << endl;

    const scalar startTime = runTime.value();
    const label startIndex = runTime.timeIndex();
    const scalar finalTime = runTime.endTime().value();

    PtrList<fvMesh> meshes(nF);
    PtrList<volScalarField> Ts(nF);
    PtrList<fluidFlowResult> flows(nF);
    forAll(names, f)
    {
        Info<< "Create mesh " << names[f] << " for time = "
            << runTime.name() << nl << endl;
        meshes.set
        (
            f,
            new fvMesh
            (
                IOobject(names[f], runTime.name(), runTime, IOobject::MUST_READ)
            )
        );
        Ts.set
        (
            f,
            new volScalarField
            (
                IOobject
                (
                    "T", runTime.name(), meshes[f],
                    IOobject::MUST_READ, IOobject::AUTO_WRITE
                ),
                meshes[f]
            )
        );
    }

    // The temperature system first: it reads the solid regions, which the
    // fluids' mapped interface patches look up during the flow solve
    dictionary energyDict
    (
        meshes[0].solution().found("COUPLED")
      ? meshes[0].solution().subDict("COUPLED")
      : dictionary::null
    );
    if (!energyDict.found("solidRegions"))
    {
        energyDict.add("solidRegions", multiRegion.solids);
    }
    scalarList rhoCps(nF, 1.0);
    forAll(names, f)
    {
        multiRegion.selectFluid(runTime, names[f]);
        rhoCps[f] = multiRegion.thermoFluid ? multiRegion.rho*multiRegion.Cp : 1.0;
        if (meshes[f].solution().found("COUPLED"))
        {
            rhoCps[f] = meshes[f].solution().subDict("COUPLED")
                .lookupOrDefault<scalar>("rhoCp", rhoCps[f]);
        }
    }
    UPtrList<fvMesh> fluidMeshes(nF);
    UPtrList<volScalarField> fluidTs(nF);
    forAll(names, f)
    {
        fluidMeshes.set(f, &meshes[f]);
        fluidTs.set(f, &Ts[f]);
    }
#ifdef HAVE_PETSC
    // PETSc stays up until every fluid's solver and the temperature system
    // are gone (declared before them, so destroyed after them)
    struct petscScope
    {
        const bool own;
        petscScope() : own(petscHold()) {}
        ~petscScope() { petscRelease(own); }
    } petscKeep;
#endif
    conjugateEnergy energy(fluidMeshes, fluidTs, rhoCps, energyDict);

    if (energyDict.lookupOrDefault<Switch>("transient", Switch(false)))
    {
        // Transient: every fluid's flow advances one time step, then the
        // temperature of every region, on the fluxes at the new time
        const word ddtName(meshes[0].schemes().ddt("ddt(U)"));
        forAll(meshes, f)
        {
            const word name(meshes[f].schemes().ddt("ddt(U)"));
            if (name != ddtName)
            {
                FatalErrorInFunction
                    << "fluid region " << names[f] << " has ddtScheme " << name
                    << " and " << names[0] << " has " << ddtName
                    << ": the temperature of every region is one system and"
                    << " needs one scheme" << exit(FatalError);
            }
        }
        energy.setTransient(ddtName == "backward");
        Info<< "Transient with several fluid regions: each time step solves"
            << " the flow of every fluid, then the temperature of every"
            << " region as one system" << nl << endl;

        auto timeLoop = [&]()
        {
            while (runTime.run())
            {
                runTime++;
                Info<< "Time = " << runTime.userTimeName() << nl << endl;
                forAll(names, f)
                {
                    Info<< "fluid region " << names[f] << ":" << nl << endl;
                    flows[f].step();
                }
                PtrList<volScalarField> aEff(nF);
                UPtrList<const surfaceScalarField> phis(nF);
                UPtrList<const volScalarField> alphaEffs(nF);
                forAll(names, f)
                {
                    aEff.set(f, flows[f].alphaEffFn().ptr());
                    phis.set(f, flows[f].phiPtr);
                    alphaEffs.set(f, &aEff[f]);
                }
                energy.solve(phis, alphaEffs);
                runTime.write();
                forAll(names, f)
                {
                    flows[f].writeExtra();
                }
                if (!runTime.running())
                {
                    energy.reportInterfaceHeat(alphaEffs);
                }
                Info<< "ExecutionTime = " << runTime.elapsedCpuTime() << " s"
                    << "  ClockTime = " << runTime.elapsedClockTime() << " s"
                    << nl << endl;
            }
        };

        // Each fluid is set up inside the previous one's solveRegion, so all
        // their fields and solvers are alive while the time loop runs
        std::function<void(label)> setup = [&](const label f)
        {
            if (f == nF)
            {
                timeLoop();
                return;
            }
            Info<< "======== fluid region " << names[f] << ": set-up" << nl << endl;
            multiRegion.selectFluid(runTime, names[f]);
            flows.set(f, new fluidFlowResult(finalTime));
            flows[f].next = [&setup, f]() { setup(f + 1); };
            solveRegion(args, runTime, meshes[f], multiRegion, &flows[f]);
        };
        setup(0);
        energy.cyclicCheck();
        return;
    }

    label maxIter = 0;
    forAll(names, f)
    {
        Info<< "======== fluid region " << names[f] << ": flow" << nl << endl;
        multiRegion.selectFluid(runTime, names[f]);
        runTime.setTime(startTime, startIndex);
        flows.set(f, new fluidFlowResult(finalTime));
        solveRegion(args, runTime, meshes[f], multiRegion, &flows[f]);
        flows[f].phi->checkIn();
        maxIter = max(maxIter, flows[f].iterations);
        Info<< "fluid region " << names[f] << ": flow "
            << (flows[f].converged ? "converged" : "NOT converged") << " in "
            << flows[f].iterations << " iterations" << nl << endl;
    }

    Info<< "======== temperature of all regions" << nl << endl;
    runTime.setTime(finalTime, startIndex + maxIter);

    UPtrList<const surfaceScalarField> phis(nF);
    UPtrList<const volScalarField> alphaEffs(nF);
    forAll(names, f)
    {
        phis.set(f, &flows[f].phi());
        alphaEffs.set(f, &flows[f].alphaEff());
    }

    // The system is linear in T once the fluxes are fixed; repeat only for
    // what each solve leaves behind (inletOutlet switching, non-orthogonal
    // correction), until the initial residual is below the T target
    scalar target = 1e-8;
    if (energyDict.found("residualControl"))
    {
        target = energyDict.subDict("residualControl")
            .lookupOrDefault<scalar>("T", target);
    }
    const label nEnergy =
        energyDict.lookupOrDefault<label>("nEnergyIterations", 20);
    label i = 0;
    for (i = 1; i <= nEnergy; i++)
    {
        const scalar res0 = energy.solve(phis, alphaEffs);
        if (res0 < target)
        {
            break;
        }
    }
    Info<< nl << "temperature of all regions: "
        << (i <= nEnergy ? "converged" : "NOT converged") << " in "
        << min(i, nEnergy) << " solve(s) (initial residual target " << target
        << ")" << endl;
    energy.reportInterfaceHeat(alphaEffs);
    energy.cyclicCheck();

    runTime.writeNow();
}

} // End anonymous namespace


int main(int argc, char *argv[])
{
    #ifdef HAVE_AMGX
    // Start CUDA (through AmgX) before anything else happens in the process:
    // before OpenFOAM installs its signal handlers, reads the mesh or starts
    // OpenMP threads, and while the address space is still empty. On one
    // Windows Server 2025 host (driver 582.16) the driver's cuInit faulted
    // when AmgX started it at the first linear solve (FoamWin issue #1).
    // COUPLED_AMGX_LAZY=1 keeps the old start, at the first AmgX solve.
    const char* lazy = std::getenv("COUPLED_AMGX_LAZY");
    const bool amgxEarly = !(lazy && lazy[0] && lazy[0] != '0');
    if (amgxEarly)
    {
        Foam::amgxCommon::acquire();
    }
    #endif

    #include "addRegionOption.H"
    #include "setRootCase.H"
    #include "createTime.H"
    // The mesh of -region <name> (the fluid region of a conjugate case); else,
    // for a case laid out for foamMultiRun (regionSolvers in controlDict), its
    // fluid region with its solids (multiRegionCase.H); else the default region.
    Foam::multiRegionCase multiRegion;
    Foam::word regionName(Foam::polyMesh::defaultRegion);
    if (args.optionReadIfPresent("region", regionName))
    {
        Info<< "Create mesh " << regionName << " for time = "
            << runTime.name() << nl << endl;
    }
    else if (multiRegion.read(runTime) && multiRegion.fluids.size() > 1)
    {
        solveMultiFluid(args, runTime, multiRegion);
    }
    else if (multiRegion.active)
    {
        regionName = multiRegion.fluid;
        Info<< "Create mesh " << regionName << " for time = "
            << runTime.name() << nl << endl;
    }
    else
    {
        Info<< "Create mesh for time = " << runTime.name() << nl << endl;
    }
    if (!(multiRegion.active && multiRegion.fluids.size() > 1))
    {
    Foam::fvMesh mesh
    (
        Foam::IOobject(regionName, runTime.name(), runTime, Foam::IOobject::MUST_READ)
    );
    solveRegion(args, runTime, mesh, multiRegion, nullptr);
    }

    Info<< "End\n" << endl;

    #ifdef HAVE_AMGX
    // Drop the start-up reference; the last owner of AmgX handles (destroyed
    // as main's objects go out of scope) finalizes the library.
    if (amgxEarly)
    {
        Foam::amgxCommon::release();
    }
    #endif

    return 0;
}


// ************************************************************************* //
