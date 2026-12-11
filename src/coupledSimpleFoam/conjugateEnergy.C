/*---------------------------------------------------------------------------*\
  coupledSimpleFoam - Copyright (C) 2026 dhanninacs - GPL-3.0-or-later
\*---------------------------------------------------------------------------*/

#include "conjugateEnergy.H"
#include "cyclicFvPatch.H"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cmath>
#include <sstream>
#include <string>

#include "fvm.H"
#include "fvc.H"
#include "surfaceInterpolationScheme.H"
#include "fvMatrices.H"
#include "IOdictionary.H"
#include "Residuals.H"
#include "Pstream.H"

#include <Eigen/Sparse>
#include <Eigen/IterativeLinearSolvers>

#ifdef HAVE_PETSC
#include <mpi.h>
#include <petscksp.h>
#endif

namespace
{
    // The cells across a coupled patch of a conjugate region: a conformal
    // cyclic couples each face to its partner face on the other side, like an
    // internal face. Other coupled types (cyclicAMI, non-conformal, processor)
    // are refused rather than silently treated as adiabatic.
    const Foam::labelUList& cyclicPartnerCells(const Foam::fvPatch& patch)
    {
        if (!Foam::isA<Foam::cyclicFvPatch>(patch))
        {
            FatalErrorInFunction
                << "Conjugate energy: patch " << patch.name() << " of region "
                << patch.boundaryMesh().mesh().name() << " is a coupled patch of type "
                << patch.type() << ". The conjugate temperature system couples "
                << "conformal cyclic patches only (and runs serially)."
                << Foam::exit(Foam::FatalError);
        }
        return Foam::refCast<const Foam::cyclicFvPatch>(patch).nbrPatch().faceCells();
    }
}

#ifdef HAVE_AMGX
#include "amgxCommon.H"

#endif

namespace
{
#ifdef HAVE_AMGX
    struct amgxState
    {
        AMGX_matrix_handle A = nullptr;
        AMGX_vector_handle b = nullptr;
        AMGX_vector_handle x = nullptr;
        bool uploaded = false;
        //- Kept across outer iterations when conjugateRelTol > 0
        AMGX_config_handle cfg = nullptr;
        AMGX_solver_handle slv = nullptr;
    };

    const char* const conjugateConfig =
        "config_version=2, exception_handling=1, "
        "solver(main)=PBICGSTAB, "
        "main:convergence=RELATIVE_INI_CORE, main:norm=L2, "
        "main:monitor_residual=1, main:print_solve_stats=0, "
        "main:preconditioner(amg)=AMG, "
        "amg:algorithm=AGGREGATION, amg:selector=SIZE_2, "
        "@SMOOTHER@, amg:max_iters=1, "
        "amg:cycle=V, amg:max_levels=50, "
        "amg:coarse_solver=DENSE_LU_SOLVER, amg:dense_lu_num_rows=64, "
        "amg:min_coarse_rows=32";
#endif

    Foam::scalar readKappa(const Foam::fvMesh& solid)
    {
        Foam::IOdictionary props
        (
            Foam::IOobject
            (
                "physicalProperties",
                solid.time().constant(),
                solid,
                Foam::IOobject::MUST_READ,
                Foam::IOobject::NO_WRITE,
                false
            )
        );
        if (props.found("kappa"))
        {
            return props.lookup<Foam::scalar>("kappa");
        }
        return props.subDict("mixture").subDict("transport").lookup<Foam::scalar>("kappa");
    }
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

Foam::conjugateEnergy::conjugateEnergy
(
    fvMesh& fluid,
    volScalarField& Tf,
    const dictionary& coupledDict
)
:
    fluid_(fluid),
    Tf_(Tf),
    rhoCp_(coupledDict.lookup<scalar>("rhoCp")),
    solverName_
    (
        coupledDict.lookupOrDefault<word>
        (
            "conjugateSolver",
#ifdef HAVE_PETSC
            "PETSc"
#else
            "Eigen"
#endif
        )
    ),
    tolerance_(coupledDict.lookupOrDefault<scalar>("conjugateTolerance", 1e-10)),
    maxIter_(coupledDict.lookupOrDefault<label>("conjugateMaxIter", 1000)),
    smoother_
    (
        coupledDict.lookupOrDefault<word>
        (
            "conjugateSmoother",
            coupledDict.lookupOrDefault<word>("amgxSmoother", "GS")
        )
    ),
    n_(0),
    patternBuilt_(false),
    seg_(0),
    solidCached_(false),
    amgx_(nullptr),
    petscInitHere_(false),
    relTol_(coupledDict.lookupOrDefault<scalar>("conjugateRelTol", 0)),
    timing_(coupledDict.lookupOrDefault<bool>("timing", false)),
    tSetup_(0),
    tKrylov_(0)
{
    if (Pstream::parRun())
    {
        FatalErrorInFunction
            << "the conjugate energy solve is serial (one rank)"
            << exit(FatalError);
    }
    if (solverName_ != "AmgX" && solverName_ != "Eigen" && solverName_ != "PETSc")
    {
        FatalErrorInFunction
            << "conjugateSolver is PETSc, Eigen or AmgX (got " << solverName_ << ")"
            << exit(FatalError);
    }
#ifndef HAVE_PETSC
    if (solverName_ == "PETSc")
    {
        FatalErrorInFunction
            << "conjugateSolver PETSc requested but this build has no PETSc"
            << exit(FatalError);
    }
#endif
#ifndef HAVE_AMGX
    if (solverName_ == "AmgX")
    {
        FatalErrorInFunction
            << "conjugateSolver AmgX requested but this build has no AmgX"
            << exit(FatalError);
    }
#endif

    const wordList names(coupledDict.lookup("solidRegions"));
    solids_.setSize(names.size());
    Ts_.setSize(names.size());
    kappa_.setSize(names.size());

    const Time& runTime = fluid_.time();
    forAll(names, s)
    {
        solids_.set
        (
            s,
            new fvMesh
            (
                IOobject(names[s], runTime.name(), runTime, IOobject::MUST_READ)
            )
        );
        Ts_.set
        (
            s,
            new volScalarField
            (
                IOobject
                (
                    "T",
                    runTime.name(),
                    solids_[s],
                    IOobject::MUST_READ,
                    IOobject::AUTO_WRITE
                ),
                solids_[s]
            )
        );
        kappa_[s] = readKappa(solids_[s]);
        Info<< "Conjugate region " << names[s] << ": " << solids_[s].nCells()
            << " cells, kappa = " << kappa_[s] << endl;
    }

    offset_.setSize(names.size() + 1);
    offset_[0] = 0;
    n_ = fluid_.nCells();
    forAll(solids_, s)
    {
        offset_[s + 1] = n_;
        n_ += solids_[s].nCells();
    }

    matchInterfaces();

    Info<< "Conjugate energy: " << n_ << " cells in one system, "
        << ifaces_.size() << " interface(s), rhoCp " << rhoCp_
        << ", solver " << solverName_ << nl << endl;
}


Foam::conjugateEnergy::~conjugateEnergy()
{
#ifdef HAVE_PETSC
    if (petscInitHere_)
    {
        PetscBool fin = PETSC_FALSE;
        PetscFinalized(&fin);
        if (!fin) PetscFinalize();
    }
#endif
#ifdef HAVE_AMGX
    if (amgx_)
    {
        amgxState* st = static_cast<amgxState*>(amgx_);
        if (st->slv) AMGX_solver_destroy(st->slv);
        if (st->cfg) AMGX_config_destroy(st->cfg);
        if (st->x) AMGX_vector_destroy(st->x);
        if (st->b) AMGX_vector_destroy(st->b);
        if (st->A) AMGX_matrix_destroy(st->A);
        delete st;
        amgxCommon::release();
    }
#endif
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

void Foam::conjugateEnergy::matchInterfaces()
{
    const word fluidName = fluid_.name();
    forAll(solids_, s)
    {
        const word solidName = solids_[s].name();
        auto patchIndex = [](const fvMesh& mesh, const word& name)
        {
            forAll(mesh.boundary(), pi)
            {
                if (mesh.boundary()[pi].name() == name) return pi;
            }
            return label(-1);
        };
        const label fp = patchIndex(fluid_, fluidName + "_to_" + solidName);
        const label sp = patchIndex(solids_[s], solidName + "_to_" + fluidName);
        if (fp < 0 || sp < 0)
        {
            continue;  // this solid does not touch the fluid
        }

        const vectorField& cf = fluid_.boundary()[fp].Cf();
        const vectorField& cs = solids_[s].boundary()[sp].Cf();
        if (cf.size() != cs.size())
        {
            FatalErrorInFunction
                << "interface " << fluidName << "_to_" << solidName << " has "
                << cf.size() << " faces but its other side has " << cs.size()
                << "; the conjugate solve needs a conformal interface"
                << exit(FatalError);
        }

        // Match by face centre: sort both sides lexicographically, pair in
        // order, and check every pair.
        auto order = [](const vectorField& c)
        {
            std::vector<label> idx(c.size());
            for (label i = 0; i < c.size(); i++) idx[i] = i;
            std::sort
            (
                idx.begin(), idx.end(),
                [&](label a, label b)
                {
                    const scalar tol = 1e-9;
                    if (std::abs(c[a].x() - c[b].x()) > tol) return c[a].x() < c[b].x();
                    if (std::abs(c[a].y() - c[b].y()) > tol) return c[a].y() < c[b].y();
                    return c[a].z() < c[b].z();
                }
            );
            return idx;
        };
        const std::vector<label> of = order(cf);
        const std::vector<label> os = order(cs);

        const scalar span = mag(max(cf) - min(cf));
        interface ifc;
        ifc.solid = s;
        ifc.fluidPatch = fp;
        ifc.solidPatch = sp;
        ifc.fluidFace.setSize(cf.size());
        ifc.solidFace.setSize(cs.size());
        for (label i = 0; i < cf.size(); i++)
        {
            ifc.fluidFace[i] = of[i];
            ifc.solidFace[i] = os[i];
            if (mag(cf[of[i]] - cs[os[i]]) > 1e-6*max(span, small))
            {
                FatalErrorInFunction
                    << "interface faces do not match at " << cf[of[i]]
                    << " / " << cs[os[i]]
                    << "; the conjugate solve needs a conformal interface"
                    << exit(FatalError);
            }
        }
        Info<< "Conjugate interface " << fluidName << " <-> " << solidName
            << ": " << cf.size() << " matched faces" << endl;
        ifaces_.append(ifc);
    }
}


void Foam::conjugateEnergy::buildPattern()
{
    // The (row, col) of every contribution, in exactly the order assemble()
    // produces the values.
    std::vector<int> rows;
    std::vector<int> cols;

    // The segments assemble() scatters: one per block below, in this order
    segBegin_.assign(1, 0);
    segDistinct_.clear();

    auto region = [&](const fvMesh& mesh, label off)
    {
        const label nc = mesh.nCells();
        for (label i = 0; i < nc; i++)
        {
            rows.push_back(off + i); cols.push_back(off + i);
        }
        endSegment(rows.size());
        const labelUList& l = mesh.lduAddr().lowerAddr();
        const labelUList& u = mesh.lduAddr().upperAddr();
        forAll(l, f)
        {
            rows.push_back(off + l[f]); cols.push_back(off + u[f]);   // upper
        }
        endSegment(rows.size());
        forAll(l, f)
        {
            rows.push_back(off + u[f]); cols.push_back(off + l[f]);   // lower
        }
        endSegment(rows.size());
        // Cyclic patches: each face's cell coupled to its partner's cell.
        forAll(mesh.boundary(), pi)
        {
            const fvPatch& patch = mesh.boundary()[pi];
            if (!patch.coupled()) continue;
            const labelUList& fc = patch.faceCells();
            const labelUList& nc = cyclicPartnerCells(patch);
            forAll(fc, i)
            {
                rows.push_back(off + fc[i]); cols.push_back(off + nc[i]);
            }
            endSegment(rows.size());
        }
    };
    region(fluid_, 0);
    forAll(solids_, s)
    {
        region(solids_[s], offset_[s + 1]);
    }
    for (const interface& ifc : ifaces_)
    {
        const labelUList& fcF = fluid_.boundary()[ifc.fluidPatch].faceCells();
        const labelUList& fcS = solids_[ifc.solid].boundary()[ifc.solidPatch].faceCells();
        const label so = offset_[ifc.solid + 1];
        forAll(ifc.fluidFace, i)
        {
            const int a = fcF[ifc.fluidFace[i]];
            const int b = so + fcS[ifc.solidFace[i]];
            rows.push_back(a); cols.push_back(a);
            rows.push_back(a); cols.push_back(b);
            rows.push_back(b); cols.push_back(b);
            rows.push_back(b); cols.push_back(a);
        }
        endSegment(rows.size());
    }

    // CSR with sorted, unique columns per row, and each contribution's slot.
    const size_t nc = rows.size();
    std::vector<std::vector<int>> perRow(n_);
    for (size_t k = 0; k < nc; k++)
    {
        perRow[rows[k]].push_back(cols[k]);
    }
    rowPtr_.assign(n_ + 1, 0);
    for (label i = 0; i < n_; i++)
    {
        std::vector<int>& c = perRow[i];
        std::sort(c.begin(), c.end());
        c.erase(std::unique(c.begin(), c.end()), c.end());
        rowPtr_[i + 1] = rowPtr_[i] + int(c.size());
    }
    colIdx_.resize(rowPtr_[n_]);
    for (label i = 0; i < n_; i++)
    {
        std::copy(perRow[i].begin(), perRow[i].end(), colIdx_.begin() + rowPtr_[i]);
    }
    slot_.resize(nc);
    for (size_t k = 0; k < nc; k++)
    {
        const int r = rows[k];
        const int* first = colIdx_.data() + rowPtr_[r];
        const int* last = colIdx_.data() + rowPtr_[r + 1];
        slot_[k] = int(std::lower_bound(first, last, cols[k]) - colIdx_.data());
    }

    // Which segments touch every slot at most once (parallel scatter)
    label nDistinct = 0;
    for (size_t g = 0; g + 1 < segBegin_.size(); g++)
    {
        std::vector<int> s(slot_.begin() + segBegin_[g], slot_.begin() + segBegin_[g + 1]);
        std::sort(s.begin(), s.end());
        const bool distinct = std::adjacent_find(s.begin(), s.end()) == s.end();
        segDistinct_.push_back(distinct ? 1 : 0);
        if (distinct) nDistinct++;
    }
    if (timing_)
    {
        Info<< "conjugate pattern: " << nc << " contributions in "
            << segDistinct_.size() << " segments, " << nDistinct
            << " scattered in parallel" << endl;
    }

    values_.assign(colIdx_.size(), 0.0);
    rhs_.assign(n_, 0.0);
    x_.assign(n_, 0.0);
    patternBuilt_ = true;
}


void Foam::conjugateEnergy::endSegment(const size_t nContrib)
{
    segBegin_.push_back(int(nContrib));
}


template<class ValueFn>
void Foam::conjugateEnergy::scatterSegment
(
    label& k,
    const label n,
    const ValueFn& value
)
{
    // Every value goes to its slot exactly as the serial contribution list
    // did: values_[slot_[k]] += value, in segment order.  Inside a segment
    // whose slots are all distinct the order of the additions cannot change
    // any sum, so those run in parallel.
    if (segBegin_[seg_ + 1] - segBegin_[seg_] != n || segBegin_[seg_] != k)
    {
        FatalErrorInFunction
            << "conjugate assembly segment " << seg_ << " holds " << n
            << " contributions at " << k << " against a pattern of "
            << segBegin_[seg_ + 1] - segBegin_[seg_] << " at "
            << segBegin_[seg_] << exit(FatalError);
    }
    const int* slot = slot_.data() + k;
    double* v = values_.data();
    if (segDistinct_[seg_])
    {
        #pragma omp parallel for schedule(static)
        for (label i = 0; i < n; i++)
        {
            v[slot[i]] += value(i);
        }
    }
    else
    {
        for (label i = 0; i < n; i++)
        {
            v[slot[i]] += value(i);
        }
    }
    k += n;
    seg_++;
}


void Foam::conjugateEnergy::solidMatrix
(
    const label s,
    scalarField& diag,
    scalarField& source,
    FieldField<Field, scalar>& internalCoeffs,
    FieldField<Field, scalar>& boundaryCoeffs,
    const labelHashSet& skip
)
{
    // What -fvm::laplacian(kappa, T) (Gauss <interpolation> <snGrad>) would
    // give, from the cached constant part.  OpenFOAM forms it as
    //     fvmLaplacianUncorrected(kappa|Sf|, deltaCoeffs, T)
    //     source -= V*div(kappa|Sf| * snGrad.correction(T))
    // and then negates every coefficient: the expressions below are those,
    // with the negation applied exactly (a sign change is exact), so the
    // matrix is the one the original rebuilt every iteration.
    const fvMesh& mesh = solids_[s];
    volScalarField& T = Ts_[s];
    const surfaceScalarField& gammaMagSf = solidGammaMagSf_[s];

    // The fvMatrix constructor's boundary update, eventNo kept
    {
        const uint64_t ev = T.eventNo();
        T.boundaryFieldRef().updateCoeffs();
        T.eventNo() = ev;
    }

    diag = solidDiag_[s];

    // Non-orthogonal correction (correctedSnGrad: always on); with
    // fluxRequired or not the source is the same
    source =
        mesh.V()
       *fvc::div(gammaMagSf*solidSnGrad_[s]().correction(T))().primitiveField();

    const tmp<surfaceScalarField> tdeltaCoeffs(solidSnGrad_[s]().deltaCoeffs(T));
    const surfaceScalarField& deltaCoeffs = tdeltaCoeffs();

    forAll(T.boundaryField(), pi)
    {
        if (skip.found(pi))
        {
            continue;
        }
        const fvPatchScalarField& pT = T.boundaryField()[pi];
        const fvsPatchScalarField& pGamma = gammaMagSf.boundaryField()[pi];
        if (pT.coupled())
        {
            const fvsPatchScalarField& pDelta = deltaCoeffs.boundaryField()[pi];
            internalCoeffs.set(pi, new scalarField(-(pGamma*pT.gradientInternalCoeffs(pDelta))));
            boundaryCoeffs.set(pi, new scalarField(pGamma*pT.gradientBoundaryCoeffs(pDelta)));
        }
        else
        {
            internalCoeffs.set(pi, new scalarField(-(pGamma*pT.gradientInternalCoeffs())));
            boundaryCoeffs.set(pi, new scalarField(pGamma*pT.gradientBoundaryCoeffs()));
        }
    }
}


void Foam::conjugateEnergy::assemble
(
    const surfaceScalarField& phi,
    const volScalarField& alphaEff
)
{
    // values_ from zero, then every contribution added in the order the
    // pattern recorded: the same sums as the old contribution list, without
    // the list.
    {
        double* v = values_.data();
        const label nv = label(values_.size());
        #pragma omp parallel for schedule(static)
        for (label q = 0; q < nv; q++) v[q] = 0.0;
    }
    std::fill(rhs_.begin(), rhs_.end(), 0.0);
    seg_ = 0;
    label k = 0;

    // One region's matrix: diagonal (with the boundary coefficients of every
    // non-interface patch, as fvMatrix::solve adds them), upper, lower, and
    // its source into the right-hand side.
    auto region = [&]
    (
        const scalarField& diag0,
        const scalarField& upper,
        const scalarField& lower,
        const scalarField& source0,
        const FieldField<Field, scalar>& internalCoeffs,
        const FieldField<Field, scalar>& boundaryCoeffs,
        const fvMesh& mesh,
        label off,
        const labelHashSet& skip
    )
    {
        scalarField diag(diag0);
        scalarField source(source0);
        forAll(mesh.boundary(), pi)
        {
            if (skip.found(pi))
            {
                continue;
            }
            const labelUList& fc = mesh.boundary()[pi].faceCells();
            const scalarField& ic = internalCoeffs[pi];
            const scalarField& bc = boundaryCoeffs[pi];
            // A coupled (cyclic) patch adds its internal coefficients to the
            // diagonal as any patch does (fvMatrix::addBoundaryDiag); its
            // boundary coefficients couple to the partner cells below
            // (A[cell][partner] = -boundaryCoeffs, as lduMatrix::Amul applies
            // them), instead of entering the source.
            const bool coupled = mesh.boundary()[pi].coupled();
            forAll(fc, i)
            {
                diag[fc[i]] += ic[i];
                if (!coupled) source[fc[i]] += bc[i];
            }
        }
        {
            double* r = rhs_.data() + off;
            const label nc = mesh.nCells();
            #pragma omp parallel for schedule(static)
            for (label i = 0; i < nc; i++) r[i] = source[i];
        }
        scatterSegment(k, mesh.nCells(), [&diag](label i) { return diag[i]; });
        scatterSegment(k, upper.size(), [&upper](label f) { return upper[f]; });
        scatterSegment(k, lower.size(), [&lower](label f) { return lower[f]; });
        // Cyclic partner coefficients, in the order the pattern lists them.
        forAll(mesh.boundary(), pi)
        {
            if (!mesh.boundary()[pi].coupled()) continue;
            const scalarField& bc = boundaryCoeffs[pi];
            scatterSegment(k, bc.size(), [&bc](label i) { return -bc[i]; });
        }
    };

    // Fluid: the same equation as the segregated path, in W/K.
    {
        fvScalarMatrix TEqn(fvm::div(phi, Tf_) - fvm::laplacian(alphaEff, Tf_));
        TEqn *= dimensionedScalar("rhoCp", dimless, rhoCp_);
        labelHashSet skip;
        for (const interface& ifc : ifaces_) skip.insert(ifc.fluidPatch);
        region
        (
            TEqn.diag(), TEqn.upper(),
            TEqn.hasLower() ? TEqn.lower() : TEqn.upper(),
            TEqn.source(), TEqn.internalCoeffs(), TEqn.boundaryCoeffs(),
            fluid_, 0, skip
        );
    }
    forAll(solids_, s)
    {
        labelHashSet skip;
        for (const interface& ifc : ifaces_)
        {
            if (ifc.solid == s) skip.insert(ifc.solidPatch);
        }

        if (!solidCached_)
        {
            // The first time: the full matrix, exactly as before, and the
            // constant part of it kept
            volScalarField& T = Ts_[s];
            const dimensionedScalar kappa("kappa", dimless, kappa_[s]);
            fvScalarMatrix TEqn(-fvm::laplacian(kappa, T));

            solidDiag_.setSize(solids_.size());
            solidUpper_.setSize(solids_.size());
            solidGammaMagSf_.setSize(solids_.size());
            solidSnGrad_.setSize(solids_.size());
            solidDiag_.set(s, new scalarField(TEqn.diag()));
            solidUpper_.set(s, new scalarField(TEqn.upper()));
            if (TEqn.hasLower())
            {
                FatalErrorInFunction
                    << "solid " << solids_[s].name() << ": an asymmetric"
                    << " Laplacian" << exit(FatalError);
            }
            // kappa |Sf| as fvm::laplacian(dimensioned kappa, T) forms it,
            // and the snGrad scheme of that laplacian's own scheme entry
            const fvMesh& mesh = solids_[s];
            const surfaceScalarField Gamma
            (
                IOobject(kappa.name(), T.instance(), mesh, IOobject::NO_READ),
                mesh,
                kappa
            );
            solidGammaMagSf_.set(s, new surfaceScalarField(Gamma*mesh.magSf()));
            ITstream& is = mesh.schemes().laplacian
            (
                "laplacian(" + Gamma.name() + ',' + T.name() + ')'
            );
            const word scheme(is);
            if (scheme != "Gauss")
            {
                FatalErrorInFunction
                    << "solid laplacian scheme " << scheme << ": only Gauss"
                    << " is cached" << exit(FatalError);
            }
            // the interpolation scheme is read (and unused: gamma is uniform)
            surfaceInterpolationScheme<scalar>::New(mesh, is);
            solidSnGrad_[s] = fv::snGradScheme<scalar>::New(mesh, is);

            region
            (
                TEqn.diag(), TEqn.upper(), TEqn.upper(), TEqn.source(),
                TEqn.internalCoeffs(), TEqn.boundaryCoeffs(),
                solids_[s], offset_[s + 1], skip
            );
        }
        else
        {
            const fvMesh& mesh = solids_[s];
            scalarField diag;
            scalarField source;
            FieldField<Field, scalar> ic(mesh.boundary().size());
            FieldField<Field, scalar> bc(mesh.boundary().size());
            forAll(mesh.boundary(), pi)
            {
                if (skip.found(pi))
                {
                    ic.set(pi, new scalarField());
                    bc.set(pi, new scalarField());
                }
            }
            solidMatrix(s, diag, source, ic, bc, skip);

            // CONJUGATE_CHECK set: build the full matrix the old way as well
            // and report the largest difference (a test, not for runs)
            if (std::getenv("CONJUGATE_CHECK"))
            {
                const dimensionedScalar kappa("kappa", dimless, kappa_[s]);
                fvScalarMatrix M(-fvm::laplacian(kappa, Ts_[s]));
                auto dev = [](const scalarField& a, const scalarField& b)
                {
                    scalar d = 0, m = vSmall;
                    forAll(a, i)
                    {
                        d = max(d, mag(a[i] - b[i]));
                        m = max(m, mag(b[i]));
                    }
                    return d/m;
                };
                scalar dIC = 0, dBC = 0;
                forAll(mesh.boundary(), pi)
                {
                    if (skip.found(pi)) continue;
                    dIC = max(dIC, dev(ic[pi], M.internalCoeffs()[pi]));
                    dBC = max(dBC, dev(bc[pi], M.boundaryCoeffs()[pi]));
                }
                Info<< "conjugate check, solid " << mesh.name()
                    << ": max |cached - full|/max|full| diag "
                    << dev(diag, M.diag()) << " upper "
                    << dev(solidUpper_[s], M.upper()) << " source "
                    << dev(source, M.source()) << " (max |source| "
                    << gMax(mag(M.source())()) << ") internalCoeffs " << dIC
                    << " boundaryCoeffs " << dBC << endl;
            }

            region
            (
                diag, solidUpper_[s], solidUpper_[s], source, ic, bc,
                mesh, offset_[s + 1], skip
            );
        }
    }
    solidCached_ = true;

    // Interfaces: series conductance between the two cells of each pair.
    for (const interface& ifc : ifaces_)
    {
        const fvPatch& pF = fluid_.boundary()[ifc.fluidPatch];
        const fvPatch& pS = solids_[ifc.solid].boundary()[ifc.solidPatch];
        const scalarField& dF = pF.deltaCoeffs();
        const scalarField& dS = pS.deltaCoeffs();
        const scalarField& aF = alphaEff.boundaryField()[ifc.fluidPatch];
        const scalarField& magSf = pF.magSf();
        const scalar kS = kappa_[ifc.solid];
        const labelList& ff = ifc.fluidFace;
        const labelList& sf = ifc.solidFace;
        const scalar rhoCp = rhoCp_;
        // four contributions per face pair: G, -G, G, -G
        scatterSegment
        (
            k, 4*ff.size(),
            [&](label j)
            {
                const label i = j/4;
                const scalar hF = rhoCp*aF[ff[i]]*dF[ff[i]];
                const scalar hS = kS*dS[sf[i]];
                const scalar G = magSf[ff[i]]/(1.0/hF + 1.0/hS);
                return (j % 2) ? -G : G;
            }
        );
    }

    if (k != label(slot_.size()) || seg_ + 1 != label(segBegin_.size()))
    {
        FatalErrorInFunction
            << "conjugate assembly produced " << k
            << " contributions against a pattern of " << slot_.size()
            << exit(FatalError);
    }
}


void Foam::conjugateEnergy::cyclicCheck() const
{
    auto check = [](const fvMesh& mesh, const volScalarField& T, const word& region)
    {
        forAll(mesh.boundary(), pi)
        {
            const fvPatch& p = mesh.boundary()[pi];
            if (p.size() == 0 || !isA<cyclicFvPatch>(p))
            {
                continue;
            }
            const cyclicFvPatch& c = refCast<const cyclicFvPatch>(p);
            // one line per pair, not one per side
            if (c.nbrPatchIndex() < pi)
            {
                continue;
            }
            const scalarField& a = T.boundaryField()[pi];
            const scalarField& b = T.boundaryField()[c.nbrPatchIndex()];
            scalar dmax = 0;
            forAll(a, i)
            {
                dmax = max(dmax, mag(a[i] - b[i]));
            }
            Info<< "conjugate cyclic check: " << region << ' ' << p.name()
                << " <-> " << mesh.boundary()[c.nbrPatchIndex()].name()
                << ": max |T - T_nbr| = " << dmax << nl;
        }
    };

    check(fluid_, Tf_, fluid_.name());
    forAll(solids_, s)
    {
        check(solids_[s], Ts_[s], solids_[s].name());
    }
}


void Foam::conjugateEnergy::residual(scalar& res, scalar& normFactor) const
{
    // OpenFOAM's normalised residual (lduMatrix::solver::normFactor) of the
    // combined system at x_.
    scalar xRef = 0.0;
    for (label i = 0; i < n_; i++) xRef += x_[i];
    xRef /= max(scalar(n_), 1.0);
    scalar sumR = 0.0;
    scalar sumN = 0.0;
    #pragma omp parallel for reduction(+:sumR, sumN) schedule(static)
    for (label i = 0; i < n_; i++)
    {
        scalar ax = 0.0;
        scalar rowSum = 0.0;
        for (int q = rowPtr_[i]; q < rowPtr_[i + 1]; q++)
        {
            ax += values_[q]*x_[colIdx_[q]];
            rowSum += values_[q];
        }
        const scalar axRef = rowSum*xRef;
        sumR += std::abs(rhs_[i] - ax);
        sumN += std::abs(ax - axRef) + std::abs(rhs_[i] - axRef);
    }
    normFactor = sumN + small;
    res = sumR/normFactor;
}


#ifdef HAVE_PETSC
namespace
{
    void petscCheck(PetscErrorCode ierr, const char* what)
    {
        if (ierr)
        {
            FatalErrorInFunction
                << "PETSc " << what << " failed with error code " << Foam::label(ierr)
                << Foam::exit(Foam::FatalError);
        }
    }

    // A default for an option the user did not give through petscOptions.
    void petscDefault(const char* name, const char* value)
    {
        PetscBool has = PETSC_FALSE;
        PetscOptionsHasName(nullptr, nullptr, name, &has);
        if (!has) PetscOptionsSetValue(nullptr, name, value);
    }
}


// The combined temperature system through PETSc on one rank: right-
// preconditioned BiCGStab with hypre BoomerAMG, a fresh hierarchy every
// outer iteration (the convection coefficients change).  Options prefixed
// -conj_ in COUPLED/petscOptions (or PETSC_OPTIONS) override the defaults.
Foam::label Foam::conjugateEnergy::solvePetsc(scalar initialResidual, scalar normFactor)
{
    const auto t0 = std::chrono::steady_clock::now();
    PetscBool inited = PETSC_FALSE;
    PetscInitialized(&inited);
    if (!inited)
    {
        int mpiInited = 0;
        MPI_Initialized(&mpiInited);
        if (mpiInited) PETSC_COMM_WORLD = MPI_COMM_WORLD;
        petscCheck(PetscInitializeNoArguments(), "initialize");
        petscInitHere_ = true;
    }
    petscDefault("-conj_ksp_type", "bcgs");
    petscDefault("-conj_pc_type", "hypre");
    petscDefault("-conj_pc_hypre_type", "boomeramg");
    petscDefault("-conj_pc_hypre_boomeramg_coarsen_type", "HMIS");
    petscDefault("-conj_pc_hypre_boomeramg_interp_type", "ext+i");
    petscDefault("-conj_pc_hypre_boomeramg_strong_threshold", "0.5");
    petscDefault("-conj_pc_hypre_boomeramg_P_max", "4");
    petscDefault("-conj_pc_hypre_boomeramg_agg_nl", "1");

    // PETSc keeps the arrays (no copy); they outlive the Mat, destroyed below.
    static_assert(sizeof(PetscInt) == sizeof(int), "PETSc with 32-bit indices");
    static_assert(sizeof(PetscScalar) == sizeof(double), "real double PETSc");
    Mat A;
    Vec b, x;
    KSP ksp;
    petscCheck
    (
        MatCreateSeqAIJWithArrays
        (
            PETSC_COMM_SELF, PetscInt(n_), PetscInt(n_),
            reinterpret_cast<PetscInt*>(rowPtr_.data()),
            reinterpret_cast<PetscInt*>(colIdx_.data()),
            reinterpret_cast<PetscScalar*>(values_.data()), &A
        ),
        "MatCreateSeqAIJWithArrays"
    );
    petscCheck(VecCreateSeqWithArray(PETSC_COMM_SELF, 1, PetscInt(n_), rhs_.data(), &b), "VecCreate b");
    petscCheck(VecCreateSeqWithArray(PETSC_COMM_SELF, 1, PetscInt(n_), x_.data(), &x), "VecCreate x");
    petscCheck(KSPCreate(PETSC_COMM_SELF, &ksp), "KSPCreate");
    KSPSetOptionsPrefix(ksp, "conj_");
    KSPSetOperators(ksp, A, A);
    KSPSetPCSide(ksp, PC_RIGHT);
    KSPSetNormType(ksp, KSP_NORM_UNPRECONDITIONED);

    // OpenFOAM's normalised residual is sum|r|/normFactor <= sqrt(n)||r||_2/
    // normFactor, so this absolute 2-norm target (with the Eigen path's 0.1
    // margin) meets conjugateTolerance; conjugateRelTol > 0 asks instead for
    // a fixed reduction per outer iteration.
    const PetscReal atol = 0.1*tolerance_*normFactor/std::sqrt(scalar(n_));
    if (relTol_ > 0)
    {
        KSPSetTolerances(ksp, relTol_, atol, PETSC_DEFAULT, PetscInt(maxIter_));
    }
    else
    {
        KSPSetTolerances(ksp, 1e-30, atol, PETSC_DEFAULT, PetscInt(maxIter_));
    }
    KSPSetInitialGuessNonzero(ksp, PETSC_TRUE);
    petscCheck(KSPSetFromOptions(ksp), "KSPSetFromOptions");
    petscCheck(KSPSetUp(ksp), "KSPSetUp");
    const auto t1 = std::chrono::steady_clock::now();
    petscCheck(KSPSolve(ksp, b, x), "KSPSolve");
    const auto t2 = std::chrono::steady_clock::now();
    tSetup_ = std::chrono::duration<double>(t1 - t0).count();
    tKrylov_ = std::chrono::duration<double>(t2 - t1).count();

    KSPConvergedReason reason;
    KSPGetConvergedReason(ksp, &reason);
    PetscInt its = 0;
    KSPGetIterationNumber(ksp, &its);
    if (reason < 0)
    {
        WarningInFunction
            << "PETSc conjugate solve stopped with reason " << label(reason)
            << " after " << label(its) << " iterations" << endl;
    }
    KSPDestroy(&ksp);
    VecDestroy(&x);
    VecDestroy(&b);
    MatDestroy(&A);
    return label(its);
}
#endif


Foam::label Foam::conjugateEnergy::solveSystem(scalar initialResidual, scalar normFactor)
{
    const scalar target = tolerance_;
    if (solverName_ == "Eigen")
    {
        typedef Eigen::SparseMatrix<double, Eigen::RowMajor> SpMat;
        Eigen::Map<const SpMat> A
        (
            n_, n_, int(colIdx_.size()), rowPtr_.data(), colIdx_.data(), values_.data()
        );
        Eigen::Map<const Eigen::VectorXd> b(rhs_.data(), n_);
        Eigen::Map<Eigen::VectorXd> x(x_.data(), n_);
        Eigen::BiCGSTAB<SpMat, Eigen::IncompleteLUT<double>> solver;
        solver.setMaxIterations(maxIter_);
        // Eigen's tolerance is ||r||_2/||b||_2; aim at the OpenFOAM target
        // with margin, and let the caller's host check decide.
        const scalar bNorm = max(b.norm(), small);
        solver.setTolerance(std::min(0.1, 0.1*target*normFactor/(bNorm*std::sqrt(scalar(n_)))));
        // Eigen's iterative solvers keep a reference to the matrix given to
        // compute(): it must outlive solveWithGuess, so it is a named local
        // (a temporary here was destroyed before the solve, FoamWin #2).
        const SpMat Acopy(A);
        solver.compute(Acopy);
        Eigen::VectorXd guess = x;
        x = solver.solveWithGuess(b, guess);
        return label(solver.iterations());
    }

#ifdef HAVE_PETSC
    if (solverName_ == "PETSc")
    {
        return solvePetsc(initialResidual, normFactor);
    }
#endif

#ifdef HAVE_AMGX
    const auto tSystem0 = std::chrono::steady_clock::now();
    if (!amgx_)
    {
        amgxCommon::acquire();
        amgxState* st = new amgxState;
        AMGX_resources_handle rsrc = amgxCommon::resources();
        amgxCommon::check(AMGX_matrix_create(&st->A, rsrc, AMGX_mode_dDDI), "matrix_create");
        amgxCommon::check(AMGX_vector_create(&st->b, rsrc, AMGX_mode_dDDI), "vector_create");
        amgxCommon::check(AMGX_vector_create(&st->x, rsrc, AMGX_mode_dDDI), "vector_create");
        amgx_ = st;
    }
    amgxState* st = static_cast<amgxState*>(amgx_);
    const int nnz = int(colIdx_.size());
    if (!st->uploaded)
    {
        amgxCommon::check
        (
            AMGX_matrix_upload_all
            (
                st->A, int(n_), nnz, 1, 1, rowPtr_.data(), colIdx_.data(),
                values_.data(), nullptr
            ),
            "matrix_upload_all"
        );
        st->uploaded = true;
    }
    else
    {
        amgxCommon::check
        (
            AMGX_matrix_replace_coefficients(st->A, int(n_), nnz, values_.data(), nullptr),
            "matrix_replace_coefficients"
        );
    }
    amgxCommon::check(AMGX_vector_upload(st->b, int(n_), 1, rhs_.data()), "vector_upload rhs");
    amgxCommon::check(AMGX_vector_upload(st->x, int(n_), 1, x_.data()), "vector_upload x");

    // conjugateRelTol > 0: each outer iteration reduces the residual by that
    // fixed factor (the Dev engine's relTolReduction), with ONE AmgX solver
    // kept for the run and only re-setup on the new coefficients.  0 (the
    // default): as before - a new configuration and solver every outer
    // iteration, solved all the way to conjugateTolerance.
    const bool keep = relTol_ > 0;
    const scalar amgxTol =
        keep
      ? relTol_
      : std::min(scalar(0.1), 0.5*target/std::max(initialResidual, scalar(vSmall)));
    AMGX_config_handle cfg = st->cfg;
    AMGX_solver_handle slv = st->slv;
    if (!slv)
    {
        std::ostringstream full;
        full.precision(6);
        std::string cfgText(conjugateConfig);
        cfgText.replace(cfgText.find("@SMOOTHER@"), 10, amgxCommon::smootherConfig(smoother_));
        full << cfgText << ", main:tolerance=" << amgxTol
             << ", main:max_iters=" << maxIter_;
        amgxCommon::check(AMGX_config_create(&cfg, full.str().c_str()), "config_create");
        amgxCommon::check
        (
            AMGX_solver_create(&slv, amgxCommon::resources(), AMGX_mode_dDDI, cfg),
            "solver_create"
        );
        amgxCommon::check(AMGX_solver_setup(slv, st->A), "solver_setup");
    }
    else
    {
        amgxCommon::check(AMGX_solver_resetup(slv, st->A), "solver_resetup");
    }
    const auto tSetupEnd = std::chrono::steady_clock::now();
    amgxCommon::check(AMGX_solver_solve(slv, st->b, st->x), "solver_solve");
    const auto tSolveEnd = std::chrono::steady_clock::now();
    tSetup_ = std::chrono::duration<double>(tSetupEnd - tSystem0).count();
    tKrylov_ = std::chrono::duration<double>(tSolveEnd - tSetupEnd).count();
    int its = 0;
    AMGX_solver_get_iterations_number(slv, &its);
    amgxCommon::check(AMGX_vector_download(st->x, x_.data()), "vector_download");
    amgxCommon::checkFinite(x_.data(), label(x_.size()), "the conjugate temperature");
    if (keep)
    {
        st->cfg = cfg;
        st->slv = slv;
    }
    else
    {
        AMGX_solver_destroy(slv);
        AMGX_config_destroy(cfg);
    }
    return label(its);
#else
    return 0;
#endif
}


void Foam::conjugateEnergy::solve
(
    const surfaceScalarField& phi,
    const volScalarField& alphaEff
)
{
    typedef std::chrono::steady_clock clock;
    const clock::time_point t0 = clock::now();
    clock::time_point tMark = t0;
    auto lap = [&tMark]()
    {
        const clock::time_point t = clock::now();
        const double s = std::chrono::duration<double>(t - tMark).count();
        tMark = t;
        return s;
    };
    tSetup_ = 0;
    tKrylov_ = 0;

    if (!patternBuilt_)
    {
        buildPattern();
    }
    const double tPattern = lap();

    // Operators, straight into the CSR values (the scatter is inside)
    assemble(phi, alphaEff);
    const double tAssemble = lap();

    // Current temperatures as the initial guess.
    {
        const label nf = fluid_.nCells();
        const scalar* Tf = Tf_.primitiveField().cdata();
        #pragma omp parallel for schedule(static)
        for (label i = 0; i < nf; i++) x_[i] = Tf[i];
    }
    forAll(solids_, s)
    {
        const label off = offset_[s + 1];
        const label ns = solids_[s].nCells();
        const scalar* Ts = Ts_[s].primitiveField().cdata();
        #pragma omp parallel for schedule(static)
        for (label i = 0; i < ns; i++) x_[off + i] = Ts[i];
    }
    const double tScatter = lap();

    solverPerformance perf(solverName_ + "Conjugate", Tf_.name());
    scalar res0 = 0.0;
    scalar normFactor = 1.0;
    residual(res0, normFactor);
    double tResidual = lap();
    double tSolve = 0;
    perf.initialResidual() = res0;
    perf.finalResidual() = res0;
    if (res0 > tolerance_)
    {
        perf.nIterations() = solveSystem(res0, normFactor);
        tSolve = lap();
        scalar res1 = 0.0;
        scalar nf1 = 1.0;
        residual(res1, nf1);
        tResidual += lap();
        perf.finalResidual() = res1;
        perf.checkConvergence(tolerance_, 0);
    }
    perf.print(Info);
    Residuals<scalar>::append(fluid_, perf);

    // Distribute, then the interface temperature onto both interface patches.
    {
        scalar* Tf = Tf_.primitiveFieldRef().data();
        const label nf = fluid_.nCells();
        #pragma omp parallel for schedule(static)
        for (label i = 0; i < nf; i++) Tf[i] = x_[i];
    }
    forAll(solids_, s)
    {
        const label off = offset_[s + 1];
        scalar* Ti = Ts_[s].primitiveFieldRef().data();
        const label ns = solids_[s].nCells();
        #pragma omp parallel for schedule(static)
        for (label i = 0; i < ns; i++) Ti[i] = x_[off + i];
    }
    for (const interface& ifc : ifaces_)
    {
        const fvPatch& pF = fluid_.boundary()[ifc.fluidPatch];
        const fvPatch& pS = solids_[ifc.solid].boundary()[ifc.solidPatch];
        const labelUList& fcF = pF.faceCells();
        const labelUList& fcS = pS.faceCells();
        const scalarField& dF = pF.deltaCoeffs();
        const scalarField& dS = pS.deltaCoeffs();
        const scalarField& aF = alphaEff.boundaryField()[ifc.fluidPatch];
        scalarField tF(pF.size(), 0.0);
        scalarField tS(pS.size(), 0.0);
        forAll(ifc.fluidFace, i)
        {
            const label f = ifc.fluidFace[i];
            const label g = ifc.solidFace[i];
            const scalar hF = rhoCp_*aF[f]*dF[f];
            const scalar hS = kappa_[ifc.solid]*dS[g];
            const scalar Ta = Tf_[fcF[f]];
            const scalar Tb = Ts_[ifc.solid][fcS[g]];
            const scalar Tw = (hF*Ta + hS*Tb)/(hF + hS);
            tF[f] = Tw;
            tS[g] = Tw;
        }
        Tf_.boundaryFieldRef()[ifc.fluidPatch] == tF;
        Ts_[ifc.solid].boundaryFieldRef()[ifc.solidPatch] == tS;
    }
    Tf_.correctBoundaryConditions();
    forAll(Ts_, s)
    {
        Ts_[s].correctBoundaryConditions();
    }
    const double tDistribute = lap();

    if (timing_)
    {
        // host: everything but the solver; the solver split as AmgX setup
        // (config, solver_create, setup, upload) and Krylov iterations
        Info<< "conjugate timing: pattern " << tPattern
            << " assemble " << tAssemble << " scatter " << tScatter
            << " residual " << tResidual << " distribute " << tDistribute
            << " | solve " << tSolve << " (setup " << tSetup_ << ", krylov "
            << tKrylov_ << ") | host "
            << tAssemble + tScatter + tResidual + tDistribute
            << " total " << std::chrono::duration<double>(tMark - t0).count()
            << endl;
    }
}


// ************************************************************************* //
