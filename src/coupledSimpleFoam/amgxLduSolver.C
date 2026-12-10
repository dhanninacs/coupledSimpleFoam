/*---------------------------------------------------------------------------*\
  coupledSimpleFoam - Copyright (C) 2026 dhanninacs - GPL-3.0-or-later
\*---------------------------------------------------------------------------*/

#include "amgxLduSolver.H"

#ifdef HAVE_AMGX

#include <algorithm>
#include <sstream>
#include <string>
#include <vector>
#include <map>
#include <cmath>
#include <chrono>

#include "amgxCommon.H"
#include "addToRunTimeSelectionTable.H"
#include "regIOobject.H"
#include "objectRegistry.H"
#include "Time.H"
#include "globalIndex.H"
#include "HashSet.H"
#include "PstreamReduceOps.H"
#include "processorLduInterfaceField.H"
#include "cyclicLduInterfaceField.H"

namespace Foam
{
    defineTypeNameAndDebug(amgxLduSolver, 0);

    lduMatrix::solver::addsymMatrixConstructorToTable<amgxLduSolver>
        addamgxLduSolverSymMatrixConstructorToTable_;

    lduMatrix::solver::addasymMatrixConstructorToTable<amgxLduSolver>
        addamgxLduSolverAsymMatrixConstructorToTable_;
}


namespace
{
    const char* const defaultScalarConfig =
        "config_version=2, exception_handling=1, "
        "solver(main)=@SOLVER@, "
        "main:convergence=RELATIVE_INI_CORE, main:norm=L2, "
        "main:monitor_residual=1, main:print_solve_stats=0, "
        "main:preconditioner(amg)=AMG, "
        "amg:algorithm=AGGREGATION, amg:selector=SIZE_2, "
        "@SMOOTHER@, amg:max_iters=1, "
        "amg:cycle=V, amg:max_levels=50, "
        "amg:coarse_solver=DENSE_LU_SOLVER, amg:dense_lu_num_rows=64, "
        "amg:min_coarse_rows=32";

    //- The default configuration with the Krylov solver and AMG smoother
    std::string defaultConfig(const Foam::word& solver, const Foam::word& smoother)
    {
        if (solver != "PBICGSTAB" && solver != "PCG")
        {
            FatalErrorInFunction
                << "amgxSolver " << solver << " is not one of PBICGSTAB, PCG"
                << Foam::exit(Foam::FatalError);
        }
        std::string cfg(defaultScalarConfig);
        cfg.replace(cfg.find("@SOLVER@"), 8, solver);
        cfg.replace(cfg.find("@SMOOTHER@"), 10, Foam::amgxCommon::smootherConfig(smoother));
        return cfg;
    }
}


namespace Foam
{

//- One field's cached AmgX state.
//
//  Every rank keeps the CSR pattern of its own rows, with columns in the
//  global cell numbering (processor order), and the position each of its ldu
//  and interface coefficients lands at.  Coupled interfaces (processor faces,
//  and cyclics in a serial run) are ordinary off-diagonal entries of that
//  matrix.  The master rank of the matrix's communicator gathers the rows of
//  all ranks, which concatenate to the global CSR matrix, and is the only rank
//  that talks to AmgX: it solves the whole system on its GPU and scatters the
//  solution back.  In a serial run nothing is gathered.
//
//  It is a regIOobject held by the mesh's registry, so it is destroyed with
//  the mesh at the end of the run (before any exit handler) and releases its
//  handles and its reference on the AmgX library then.
class amgxFieldState
:
    public regIOobject
{
public:

    TypeName("amgxFieldState");

    // This rank's rows

        int n = 0;
        int nFaces = 0;
        //- The addressing the pattern was built from: a topology change (a
        //  refiner, a mesh-to-mesh map) gives the matrix new addressing.
        const void* addressing = nullptr;
        std::vector<int> interfaceSizes;
        std::vector<int> rowPtr;
        std::vector<int> colIdx;     // global columns
        std::vector<int> diagPos;
        std::vector<int> upperPos;   // entry (l[f], u[f])
        std::vector<int> lowerPos;   // entry (u[f], l[f])
        std::vector<std::vector<int>> interfacePos;  // per interface, per face
        scalarList values;

    // Communication

        label comm = 0;
        bool parallel = false;
        bool master = true;
        labelList procIDs;
        labelList cellOffsets;
        labelList nnzOffsets;

    // The global system, on the master only

        int nGlobal = 0;
        int nnzGlobal = 0;
        std::vector<int> gRowPtr;
        labelList gColIdx;
        scalarList gValues;
        scalarList gB;
        scalarList gX;
        AMGX_resources_handle rsrc = nullptr;
        AMGX_matrix_handle A = nullptr;
        AMGX_vector_handle b = nullptr;
        AMGX_vector_handle x = nullptr;
        bool uploaded = false;
        AMGX_Mode mode = AMGX_mode_dDDI;

        //- Solvers kept between solves, one per inner-tolerance decade (the
        //  tolerance lives in the AmgX config): built once, then refreshed
        //  with resetup on the new coefficients, and rebuilt in full every
        //  setupInterval solves.
        struct keptSolver
        {
            AMGX_config_handle cfg = nullptr;
            AMGX_solver_handle slv = nullptr;
            int sinceSetup = 0;
        };
        std::map<int, keptSolver> solvers;

    // Optional timing (amgxTiming yes): seconds per phase, all solves

        double tGather = 0, tUpload = 0, tSetup = 0, tSolve = 0,
            tScatter = 0, tCheck = 0;
        label nTimed = 0;

    //- Construct the pattern; collective over the matrix's communicator
    amgxFieldState
    (
        const IOobject& io,
        const lduMatrix& m,
        const lduInterfaceFieldPtrsList& interfaces
    );

    virtual ~amgxFieldState()
    {
        if (master)
        {
            for (auto& kv : solvers)
            {
                if (kv.second.slv) AMGX_solver_destroy(kv.second.slv);
                if (kv.second.cfg) AMGX_config_destroy(kv.second.cfg);
            }
            if (x) AMGX_vector_destroy(x);
            if (b) AMGX_vector_destroy(b);
            if (A) AMGX_matrix_destroy(A);
            amgxCommon::release();
        }
    }

    virtual bool writeData(Ostream&) const
    {
        return true;
    }

    //- Whether the matrix no longer matches this pattern (this rank only)
    bool stale
    (
        const lduMatrix& m,
        const lduInterfaceFieldPtrsList& interfaces
    ) const
    {
        const lduAddressing& addr = m.lduAddr();
        if
        (
            n != static_cast<int>(addr.size())
         || nFaces != static_cast<int>(addr.lowerAddr().size())
         || addressing != static_cast<const void*>(&addr)
         || interfaceSizes.size() != size_t(interfaces.size())
        )
        {
            return true;
        }
        forAll(interfaces, i)
        {
            const int sz =
                interfaces.set(i)
              ? static_cast<int>(interfaces[i].interface().faceCells().size())
              : -1;
            if (sz != interfaceSizes[i])
            {
                return true;
            }
        }
        return false;
    }

    //- Gather a field of this rank's rows (cells) to the master
    void gatherCells(const UList<scalar>& fld, scalarList& all) const
    {
        globalIndex::gather(cellOffsets, comm, procIDs, fld, all);
    }
};

defineTypeNameAndDebug(amgxFieldState, 0);

} // End namespace Foam


Foam::amgxFieldState::amgxFieldState
(
    const IOobject& io,
    const lduMatrix& m,
    const lduInterfaceFieldPtrsList& interfaces
)
:
    regIOobject(io)
{
    const lduAddressing& addr = m.lduAddr();
    comm = m.mesh().comm();
    parallel = Pstream::parRun();
    master = !parallel || Pstream::master(comm);
    procIDs.setSize(parallel ? Pstream::nProcs(comm) : 1);
    forAll(procIDs, p)
    {
        procIDs[p] = p;
    }

    n = static_cast<int>(addr.size());
    const labelUList& l = addr.lowerAddr();
    const labelUList& u = addr.upperAddr();
    nFaces = static_cast<int>(l.size());
    addressing = static_cast<const void*>(&addr);

    // Global cell numbers, in processor order
    globalIndex cells(n, Pstream::msgType(), comm, parallel);
    cellOffsets = cells.offsets();
    nGlobal = static_cast<int>(cells.size());
    const label myProc = parallel ? Pstream::myProcNo(comm) : 0;
    labelList globalCells(n);
    forAll(globalCells, i)
    {
        globalCells[i] = cells.toGlobal(myProc, i);
    }

    // The global numbers of the cells across each coupled interface, as
    // OpenFOAM's GAMG agglomeration exchanges them
    interfaceSizes.assign(interfaces.size(), -1);
    PtrList<labelList> nbrCells(interfaces.size());
    forAll(interfaces, i)
    {
        if (interfaces.set(i))
        {
            interfaces[i].interface().initInternalFieldTransfer
            (
                Pstream::commsTypes::nonBlocking,
                globalCells
            );
        }
    }
    if (parallel)
    {
        Pstream::waitRequests();
    }
    forAll(interfaces, i)
    {
        if (interfaces.set(i))
        {
            nbrCells.set
            (
                i,
                new labelList
                (
                    interfaces[i].interface().internalFieldTransfer
                    (
                        Pstream::commsTypes::nonBlocking,
                        globalCells
                    )
                )
            );
            interfaceSizes[i] =
                static_cast<int>(interfaces[i].interface().faceCells().size());
        }
    }

    // Every coefficient with its row and global column; several may share
    // a column (a cell meeting the same neighbour through two faces) and are
    // then summed into one entry.
    struct entry
    {
        int col;
        int kind;   // 0 diagonal, 1 upper, 2 lower, 3 interface
        int iface;
        int index;
        bool operator<(const entry& e) const
        {
            return col < e.col;
        }
    };
    std::vector<int> count(n, 1);
    for (int f = 0; f < nFaces; f++)
    {
        count[l[f]]++;
        count[u[f]]++;
    }
    forAll(interfaces, i)
    {
        if (interfaces.set(i))
        {
            for (const label c : interfaces[i].interface().faceCells())
            {
                count[c]++;
            }
        }
    }
    std::vector<int> start(n + 1, 0);
    for (int i = 0; i < n; i++)
    {
        start[i + 1] = start[i] + count[i];
    }
    std::vector<entry> entries(start[n]);
    std::vector<int> fill(start.begin(), start.end() - 1);
    for (int i = 0; i < n; i++)
    {
        entries[fill[i]++] = {static_cast<int>(globalCells[i]), 0, -1, i};
    }
    for (int f = 0; f < nFaces; f++)
    {
        entries[fill[l[f]]++] =
            {static_cast<int>(globalCells[u[f]]), 1, -1, f};
        entries[fill[u[f]]++] =
            {static_cast<int>(globalCells[l[f]]), 2, -1, f};
    }
    interfacePos.assign(interfaces.size(), std::vector<int>());
    forAll(interfaces, i)
    {
        if (interfaces.set(i))
        {
            const labelUList& fc = interfaces[i].interface().faceCells();
            interfacePos[i].resize(fc.size());
            forAll(fc, f)
            {
                entries[fill[fc[f]]++] =
                    {static_cast<int>(nbrCells[i][f]), 3, i, f};
            }
        }
    }

    diagPos.resize(n);
    upperPos.resize(nFaces);
    lowerPos.resize(nFaces);
    rowPtr.assign(n + 1, 0);
    colIdx.clear();
    colIdx.reserve(entries.size());
    for (int i = 0; i < n; i++)
    {
        std::stable_sort(entries.begin() + start[i], entries.begin() + start[i + 1]);
        for (int k = start[i]; k < start[i + 1]; k++)
        {
            const entry& e = entries[k];
            if (k == start[i] || e.col != colIdx.back())
            {
                colIdx.push_back(e.col);
            }
            const int pos = static_cast<int>(colIdx.size()) - 1;
            switch (e.kind)
            {
                case 0: diagPos[e.index] = pos; break;
                case 1: upperPos[e.index] = pos; break;
                case 2: lowerPos[e.index] = pos; break;
                default: interfacePos[e.iface][e.index] = pos;
            }
        }
        rowPtr[i + 1] = static_cast<int>(colIdx.size());
    }
    values.setSize(colIdx.size(), 0.0);

    // The global pattern on the master: the ranks' rows, concatenated
    globalIndex nnz(values.size(), Pstream::msgType(), comm, parallel);
    nnzOffsets = nnz.offsets();
    nnzGlobal = static_cast<int>(nnz.size());

    labelList rowLen(n);
    forAll(rowLen, i)
    {
        rowLen[i] = rowPtr[i + 1] - rowPtr[i];
    }
    labelList cols(colIdx.size());
    forAll(cols, k)
    {
        cols[k] = colIdx[k];
    }
    labelList allRowLen;
    if (parallel)
    {
        globalIndex::gather(cellOffsets, comm, procIDs, rowLen, allRowLen);
        globalIndex::gather(nnzOffsets, comm, procIDs, cols, gColIdx);
    }
    else
    {
        allRowLen.transfer(rowLen);
        gColIdx.transfer(cols);
    }

    if (master)
    {
        gRowPtr.assign(nGlobal + 1, 0);
        for (int i = 0; i < nGlobal; i++)
        {
            gRowPtr[i + 1] = gRowPtr[i] + allRowLen[i];
        }
        amgxCommon::acquire();
        rsrc = amgxCommon::resources();
        amgxCommon::check(AMGX_matrix_create(&A, rsrc, mode), "matrix_create");
        amgxCommon::check(AMGX_vector_create(&b, rsrc, mode), "vector_create");
        amgxCommon::check(AMGX_vector_create(&x, rsrc, mode), "vector_create");
    }
    else
    {
        gColIdx.clear();
    }
}


namespace
{
    //- The field's state, made and registered on the mesh on first use;
    //  collective over the matrix's communicator
    Foam::amgxFieldState& stateFor
    (
        const Foam::word& field,
        const Foam::lduMatrix& m,
        const Foam::lduInterfaceFieldPtrsList& interfaces
    )
    {
        const Foam::objectRegistry& db = m.mesh().db();
        const Foam::word name("amgxState:" + field);
        if (db.foundObject<Foam::amgxFieldState>(name))
        {
            Foam::amgxFieldState& s =
                db.lookupObjectRef<Foam::amgxFieldState>(name);

            // A topology change on any rank renumbers the global cells and
            // the processor faces, so every rank rebuilds.
            bool stale = s.stale(m, interfaces);
            if (Foam::Pstream::parRun())
            {
                Foam::reduce
                (
                    stale, Foam::orOp<bool>(), Foam::Pstream::msgType(), s.comm
                );
            }
            if (!stale)
            {
                return s;
            }
            if (Foam::lduMatrix::debug)
            {
                Foam::Info<< "AmgX: rebuilding the matrix of " << field
                    << " for a changed mesh" << Foam::endl;
            }
            // The registry owns the state, so checking it out deletes it.
            s.checkOut();
        }

        Foam::amgxFieldState* s = new Foam::amgxFieldState
        (
            Foam::IOobject
            (
                name,
                db.time().constant(),
                db,
                Foam::IOobject::NO_READ,
                Foam::IOobject::NO_WRITE
            ),
            m,
            interfaces
        );
        s->store();
        return *s;
    }
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

Foam::amgxLduSolver::amgxLduSolver
(
    const word& fieldName,
    const lduMatrix& matrix,
    const FieldField<Field, scalar>& interfaceBouCoeffs,
    const FieldField<Field, scalar>& interfaceIntCoeffs,
    const lduInterfaceFieldPtrsList& interfaces,
    const dictionary& solverControls
)
:
    lduMatrix::solver
    (
        fieldName,
        matrix,
        interfaceBouCoeffs,
        interfaceIntCoeffs,
        interfaces,
        solverControls
    )
{
    forAll(interfaces, i)
    {
        if (!interfaces.set(i))
        {
            continue;
        }
        const lduInterfaceField& f = interfaces[i];
        const transformer* T = nullptr;
        int rank = 0;
        if (isA<processorLduInterfaceField>(f))
        {
            T = &refCast<const processorLduInterfaceField>(f).transform();
            rank = refCast<const processorLduInterfaceField>(f).rank();
        }
        else if (isA<cyclicLduInterfaceField>(f))
        {
            T = &refCast<const cyclicLduInterfaceField>(f).transform();
            rank = refCast<const cyclicLduInterfaceField>(f).rank();
        }
        else
        {
            FatalErrorInFunction
                << "solver AmgX handles processor and cyclic interfaces only;"
                << " field " << fieldName << " has a "
                << f.interfaceFieldType() << " interface. Use another"
                << " solver for this field." << exit(FatalError);
        }
        if (rank > 0 && T->transforms())
        {
            FatalErrorInFunction
                << "solver AmgX does not handle rotational cyclic interfaces"
                << " for a component of " << fieldName << " (a "
                << f.interfaceFieldType() << " interface). Use another"
                << " solver for this field." << exit(FatalError);
        }
    }
    amgxCommon::setVerbose(solverControls.lookupOrDefault<bool>("amgxVerbose", false));
}


Foam::solverPerformance Foam::amgxLduSolver::solve
(
    scalarField& psi,
    const scalarField& source,
    const direction cmpt
) const
{
    solverPerformance solverPerf(typeName, fieldName_);

    const label nCells = psi.size();
    scalarField yA(nCells);
    scalarField pA(nCells);

    matrix_.Amul(yA, psi, interfaceBouCoeffs_, interfaces_, cmpt);
    scalarField rA(source - yA);
    const scalar normFactor = this->normFactor(psi, source, yA, pA);

    solverPerf.initialResidual() =
        gSumMag(rA, matrix().mesh().comm())/normFactor;
    solverPerf.finalResidual() = solverPerf.initialResidual();

    if (minIter_ <= 0 && solverPerf.checkConvergence(tolerance_, relTol_))
    {
        return solverPerf;
    }

    // The default recipe follows the matrix: PCG + L1-Jacobi for a symmetric
    // matrix (pressure), PBICGSTAB + multicolour GS otherwise.  PCG + JACOBI
    // was 3-4x faster per pressure solve on an FP64-weak card for the same
    // answer.  Symmetry is reduced so every rank picks the same recipe.
    const bool symmetric =
        returnReduce(matrix_.symmetric(), andOp<bool>(), Pstream::msgType(), matrix().mesh().comm());
    const word solverName
    (
        controlDict_.lookupOrDefault<word>("amgxSolver", symmetric ? "PCG" : "PBICGSTAB")
    );
    const word smootherName
    (
        controlDict_.lookupOrDefault<word>("amgxSmoother", symmetric ? "JACOBI" : "GS")
    );
    const bool userConfig = controlDict_.found("amgxConfig");
    const std::string config
    (
        userConfig
      ? std::string(controlDict_.lookup<string>("amgxConfig"))
      : defaultConfig(solverName, smootherName)
    );
    {
        static HashSet<word> reported;
        if (reported.insert(fieldName_))
        {
            Info<< "AmgX: " << fieldName_ << " solved with "
                << (userConfig ? word("amgxConfig") : word(solverName + " + " + smootherName))
                << (symmetric ? " (symmetric matrix)" : " (asymmetric matrix)") << endl;
        }
    }
    if (controlDict_.lookupOrDefault<word>("amgxPrecision", "double") == "mixed")
    {
        FatalErrorInFunction
            << "amgxPrecision mixed is not available: with AmgX 2.5 the mixed (dDFI) "
                << "mode fails inside AmgX (a floating-point exception in its convergence "
                << "check, or \"Configuration feature is not implemented\") on the cases "
                << "tested. Use amgxPrecision double (the default)."
            << exit(FatalError);
    }
    typedef std::chrono::steady_clock clock;
    const bool timing = controlDict_.lookupOrDefault<bool>("amgxTiming", false);
    auto tick = clock::now();
    auto lap = [&](double& acc)
    {
        if (timing)
        {
            const auto now = clock::now();
            acc += std::chrono::duration<double>(now - tick).count();
            tick = now;
        }
    };
    double tState = 0;

    amgxFieldState& s = stateFor(fieldName_, matrix_, interfaces_);
    lap(tState);

    // Coefficients into the cached CSR positions.  An interface coefficient
    // c couples its face cell to the cell across: OpenFOAM's Amul subtracts
    // c*psi[across], so the matrix entry is -c.
    s.values = 0.0;
    const scalarField& diag = matrix_.diag();
    for (int i = 0; i < s.n; i++)
    {
        s.values[s.diagPos[i]] += diag[i];
    }
    if (matrix_.hasUpper())
    {
        const scalarField& upper = matrix_.upper();
        const scalarField& lower = matrix_.lower();   // == upper if symmetric
        forAll(upper, f)
        {
            s.values[s.upperPos[f]] += upper[f];
            s.values[s.lowerPos[f]] += lower[f];
        }
    }
    forAll(interfaces_, i)
    {
        if (interfaces_.set(i))
        {
            const scalarField& c = interfaceBouCoeffs_[i];
            const std::vector<int>& pos = s.interfacePos[i];
            forAll(c, f)
            {
                s.values[pos[f]] -= c[f];
            }
        }
    }

    // The master's view of the whole system
    const scalar* vals = s.values.cdata();
    const scalar* rhs = source.cdata();
    scalar* sol = psi.data();
    if (s.parallel)
    {
        globalIndex::gather(s.nnzOffsets, s.comm, s.procIDs, s.values, s.gValues);
        s.gatherCells(source, s.gB);
        s.gatherCells(psi, s.gX);
        vals = s.gValues.cdata();
        rhs = s.gB.cdata();
        sol = s.gX.data();
    }
    lap(s.tGather);

    if (s.master)
    {
        if (!s.uploaded)
        {
            amgxCommon::check
            (
                AMGX_matrix_upload_all
                (
                    s.A, s.nGlobal, s.nnzGlobal, 1, 1,
                    s.gRowPtr.data(), s.gColIdx.cdata(), vals, nullptr
                ),
                "matrix_upload_all"
            );
            s.uploaded = true;
        }
        else
        {
            amgxCommon::check
            (
                AMGX_matrix_replace_coefficients
                (
                    s.A, s.nGlobal, s.nnzGlobal, vals, nullptr
                ),
                "matrix_replace_coefficients"
            );
        }
        amgxCommon::check
        (
            AMGX_vector_upload(s.b, s.nGlobal, 1, rhs), "vector_upload rhs"
        );
    }
    lap(s.tUpload);

    // OpenFOAM stops at  final <= max(tolerance, relTol*initial)  in its
    // normalised L1 measure; AmgX is told the matching fraction of its own
    // (L2, initial-relative) residual, and the host re-checks below.
    const scalar target =
        max(tolerance_, relTol_*solverPerf.initialResidual());
    scalar amgxTol =
        min(scalar(0.1), 0.5*target/max(solverPerf.initialResidual(), vSmall));

    const label setupInterval =
        max(label(1), controlDict_.lookupOrDefault<label>("amgxSetupInterval", 10));

    label totalIts = 0;
    for (int pass = 0; pass < 4; pass++)
    {
        label its = 0;
        if (s.master)
        {
            // The tolerance rounded down to a decade (never looser than
            // asked), so that the solver built for it serves the next solves
            const int decade =
                static_cast<int>(std::floor(std::log10(max(amgxTol, scalar(1e-14)))));
            amgxFieldState::keptSolver& k = s.solvers[decade];
            if (!k.slv)
            {
                std::ostringstream full;
                full.precision(6);
                full << config << ", main:tolerance=" << std::pow(10.0, decade)
                     << ", main:max_iters=" << max(maxIter_, label(1));
                amgxCommon::check(AMGX_config_create(&k.cfg, full.str().c_str()), "config_create");
                amgxCommon::check
                (
                    AMGX_solver_create(&k.slv, s.rsrc, s.mode, k.cfg), "solver_create"
                );
                amgxCommon::check(AMGX_solver_setup(k.slv, s.A), "solver_setup");
                k.sinceSetup = 0;
            }
            else if (++k.sinceSetup >= setupInterval)
            {
                amgxCommon::check(AMGX_solver_setup(k.slv, s.A), "solver_setup");
                k.sinceSetup = 0;
            }
            else
            {
                // Same pattern, new coefficients: keep the hierarchy's structure.
                amgxCommon::check(AMGX_solver_resetup(k.slv, s.A), "solver_resetup");
            }
            lap(s.tSetup);
            amgxCommon::check
            (
                AMGX_vector_upload(s.x, s.nGlobal, 1, sol), "vector_upload x"
            );
            amgxCommon::check(AMGX_solver_solve(k.slv, s.b, s.x), "solver_solve");
            int n = 0;
            AMGX_solver_get_iterations_number(k.slv, &n);
            its = n;
            amgxCommon::check(AMGX_vector_download(s.x, sol), "vector_download");
            amgxCommon::checkFinite(sol, s.nGlobal, fieldName_.c_str());
            lap(s.tSolve);
        }
        if (s.parallel)
        {
            Pstream::scatter(its, Pstream::msgType(), s.comm);
            globalIndex::scatter(s.cellOffsets, s.comm, s.procIDs, s.gX, psi);
        }
        lap(s.tScatter);
        totalIts += its;

        matrix_.Amul(yA, psi, interfaceBouCoeffs_, interfaces_, cmpt);
        rA = source - yA;
        solverPerf.finalResidual() =
            gSumMag(rA, matrix().mesh().comm())/normFactor;
        lap(s.tCheck);
        if
        (
            solverPerf.checkConvergence(tolerance_, relTol_)
         || totalIts >= maxIter_
        )
        {
            break;
        }
        // Short of OpenFOAM's criterion: continue from here, tighter.
        amgxTol = max(amgxTol*0.1, scalar(1e-14));
    }

    solverPerf.nIterations() = totalIts;

    if (timing && ++s.nTimed % 20 == 0)
    {
        const scalar k = 1000.0/s.nTimed;
        Info<< "AmgX " << fieldName_ << " timing, ms per solve over "
            << s.nTimed << " solves (master): gather " << k*s.tGather
            << ", upload " << k*s.tUpload << ", setup " << k*s.tSetup
            << ", solve " << k*s.tSolve << ", scatter " << k*s.tScatter
            << ", residual " << k*s.tCheck << endl;
    }
    return solverPerf;
}

#endif // HAVE_AMGX

// ************************************************************************* //
