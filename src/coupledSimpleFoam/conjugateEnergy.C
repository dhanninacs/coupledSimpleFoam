/*---------------------------------------------------------------------------*\
  coupledSimpleFoam - Copyright (C) 2026 dhanninacs - GPL-3.0-or-later
\*---------------------------------------------------------------------------*/

#include "conjugateEnergy.H"
#include "multiRegionCase.H"
#include "fvCellZone.H"
#include "matchPoints.H"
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
#include "globalIndex.H"
#include "processorFvPatch.H"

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
                << "conformal cyclic patches and processor patches only."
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

    // rho*Cv of a solid: top-level rho and Cv (or Cp), or OpenFOAM's
    // heSolidThermo mixture (equationOfState/rho, thermodynamics/Cv or Cp)
    Foam::scalar readRhoCv(const Foam::fvMesh& solid)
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
        const Foam::dictionary* rhoD = &props;
        const Foam::dictionary* cD = &props;
        if (!props.found("rho"))
        {
            rhoD = &props.subDict("mixture").subDict("equationOfState");
            cD = &props.subDict("mixture").subDict("thermodynamics");
        }
        const Foam::scalar rho = rhoD->lookup<Foam::scalar>("rho");
        const Foam::scalar c =
            cD->found("Cv") ? cD->lookup<Foam::scalar>("Cv") : cD->lookup<Foam::scalar>("Cp");
        return rho*c;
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
    fluids_(1),
    Tfs_(1),
    rhoCps_(1, coupledDict.lookup<scalar>("rhoCp")),
    nFluid_(1),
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
    TdivSchemes_(1, multiRegionCase::TdivScheme(fluid)),
    n_(0),
    patternBuilt_(false),
    seg_(0),
    solidCached_(false),
    amgx_(nullptr),
    petscInitHere_(false),
    petscA_(nullptr),
    relTol_(coupledDict.lookupOrDefault<scalar>("conjugateRelTol", 0)),
    timing_(coupledDict.lookupOrDefault<bool>("timing", false)),
    tSetup_(0),
    tKrylov_(0)
{
    fluids_.set(0, &fluid);
    Tfs_.set(0, &Tf);
    construct(coupledDict);
}


Foam::conjugateEnergy::conjugateEnergy
(
    const UPtrList<fvMesh>& fluids,
    const UPtrList<volScalarField>& Tfs,
    const scalarList& rhoCps,
    const dictionary& coupledDict
)
:
    fluids_(fluids.size()),
    Tfs_(Tfs.size()),
    rhoCps_(rhoCps),
    nFluid_(fluids.size()),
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
    TdivSchemes_(fluids.size()),
    n_(0),
    patternBuilt_(false),
    seg_(0),
    solidCached_(false),
    amgx_(nullptr),
    petscInitHere_(false),
    petscA_(nullptr),
    relTol_(coupledDict.lookupOrDefault<scalar>("conjugateRelTol", 0)),
    timing_(coupledDict.lookupOrDefault<bool>("timing", false)),
    tSetup_(0),
    tKrylov_(0)
{
    forAll(fluids, f)
    {
        fluids_.set(f, const_cast<fvMesh*>(&fluids[f]));
        Tfs_.set(f, const_cast<volScalarField*>(&Tfs[f]));
        TdivSchemes_[f] = multiRegionCase::TdivScheme(fluids_[f]);
    }
    construct(coupledDict);
}


void Foam::conjugateEnergy::construct(const dictionary& coupledDict)
{
    if (Pstream::parRun() && solverName_ != "PETSc")
    {
        FatalErrorInFunction
            << "conjugateSolver " << solverName_ << " is serial (one rank); "
            << "under -parallel use conjugateSolver PETSc"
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

    const Time& runTime = fluids_[0].time();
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

    offset_.setSize(nFluid_ + names.size());
    n_ = 0;
    forAll(fluids_, f)
    {
        offset_[f] = n_;
        n_ += fluids_[f].nCells();
    }
    forAll(solids_, s)
    {
        offset_[nFluid_ + s] = n_;
        n_ += solids_[s].nCells();
    }
    {
        const globalIndex rows(n_);
        rowStart_ = rows.offset(Pstream::myProcNo());
        nGlobal_ = rows.size();
    }

    matchInterfaces();
    readHeatSources();

    Info<< "Conjugate energy: " << nGlobal_ << " cells in one system, "
        << ifaces_.size() << " interface(s), " << nFluid_ << " fluid region(s)"
        << " (rhoCp " << rhoCps_ << "), solver " << solverName_ << nl << endl;
}


Foam::conjugateEnergy::~conjugateEnergy()
{
#ifdef HAVE_PETSC
    petscMatDestroy();
#endif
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

namespace
{
    // A per-face field of this rank's part of a patch, concatenated over all
    // ranks in rank order (the field itself on one rank).
    template<class Type>
    Foam::Field<Type> allFaces(const Foam::Field<Type>& local)
    {
        using namespace Foam;
        if (!Pstream::parRun())
        {
            return local;
        }
        List<Field<Type>> all(Pstream::nProcs());
        all[Pstream::myProcNo()] = local;
        Pstream::gatherList(all);
        Pstream::scatterList(all);
        label n = 0;
        forAll(all, p) n += all[p].size();
        Field<Type> out(n);
        n = 0;
        forAll(all, p)
        {
            forAll(all[p], i) out[n++] = all[p][i];
        }
        return out;
    }

    // The global row of every coupled patch face's partner cell: a cyclic's
    // partner on this rank, or the neighbour rank's cell across a processor
    // (or processorCyclic) patch.
    std::vector<std::vector<int>> coupledPartnerRows
    (
        const Foam::fvMesh& mesh,
        const Foam::label rowOffset
    )
    {
        using namespace Foam;
        std::vector<std::vector<int>> rows(mesh.boundary().size());
        bool anyProc = false;
        forAll(mesh.boundary(), pi)
        {
            if (isA<processorFvPatch>(mesh.boundary()[pi])) anyProc = true;
        }
        autoPtr<volScalarField> gid;
        if (anyProc)
        {
            gid.reset
            (
                new volScalarField
                (
                    IOobject("conjugateRow", mesh.time().name(), mesh, IOobject::NO_READ, IOobject::NO_WRITE),
                    mesh,
                    dimensionedScalar(dimless, 0)
                )
            );
            scalarField& g = gid->primitiveFieldRef();
            forAll(g, i) g[i] = scalar(rowOffset + i);
            gid->correctBoundaryConditions();
        }
        forAll(mesh.boundary(), pi)
        {
            const fvPatch& patch = mesh.boundary()[pi];
            if (!patch.coupled()) continue;
            std::vector<int>& r = rows[pi];
            r.resize(patch.size());
            if (isA<processorFvPatch>(patch))
            {
                const scalarField nbr(gid->boundaryField()[pi].patchNeighbourField());
                forAll(nbr, i) r[i] = int(std::llround(nbr[i]));
            }
            else
            {
                const labelUList& nc = cyclicPartnerCells(patch);
                forAll(nc, i) r[i] = int(rowOffset + nc[i]);
            }
        }
        return rows;
    }
}


void Foam::conjugateEnergy::matchInterfaces()
{
    auto patchIndex = [](const fvMesh& mesh, const word& name)
    {
        forAll(mesh.boundary(), pi)
        {
            if (mesh.boundary()[pi].name() == name) return pi;
        }
        return label(-1);
    };

    const label nRegions = nFluid_ + solids_.size();
    for (label ra = 0; ra < nRegions; ra++)
    {
        for (label rb = ra + 1; rb < nRegions; rb++)
        {
            const fvMesh& mA = regionMesh(ra);
            const fvMesh& mB = regionMesh(rb);
            const word nameA = mA.name() + "_to_" + mB.name();
            const word nameB = mB.name() + "_to_" + mA.name();
            const label pa = patchIndex(mA, nameA);
            const label pb = patchIndex(mB, nameB);
            if (pa < 0 && pb < 0)
            {
                continue;  // these two regions do not touch
            }
            if (pa < 0 || pb < 0)
            {
                FatalErrorInFunction
                    << "region " << (pa < 0 ? mB.name() : mA.name())
                    << " has the interface patch " << (pa < 0 ? nameB : nameA)
                    << " but region " << (pa < 0 ? mA.name() : mB.name())
                    << " has no " << (pa < 0 ? nameA : nameB)
                    << exit(FatalError);
            }
            if (rb < nFluid_)
            {
                FatalErrorInFunction
                    << "interface " << nameA << " joins two fluid regions;"
                    << " the conjugate solve takes fluid-solid and solid-solid"
                    << " interfaces only" << exit(FatalError);
            }
            const fvPatch& pA = mA.boundary()[pa];
            const fvPatch& pB = mB.boundary()[pb];

            // Both sides over all ranks, in rank order
            const vectorField ca(allFaces(vectorField(pA.Cf())));
            const vectorField cb(allFaces(vectorField(pB.Cf())));
            if (ca.size() != cb.size())
            {
                FatalErrorInFunction
                    << "interface " << nameA << " has " << ca.size()
                    << " faces but its other side has " << cb.size()
                    << "; the conjugate solve needs a conformal interface"
                    << exit(FatalError);
            }
            scalarField rowA(pA.size());
            forAll(rowA, i) rowA[i] = scalar(rowStart_ + offset_[ra] + pA.faceCells()[i]);
            scalarField rowB(pB.size());
            forAll(rowB, i) rowB[i] = scalar(rowStart_ + offset_[rb] + pB.faceCells()[i]);
            const scalarField gRowA(allFaces(rowA));
            const scalarField gRowB(allFaces(rowB));
            const scalarField gdA(allFaces(scalarField(pA.deltaCoeffs())));
            const scalarField gdB(allFaces(scalarField(pB.deltaCoeffs())));
            const scalarField gMagSf(allFaces(scalarField(pA.magSf())));
            const label startA = globalIndex(pA.size()).offset(Pstream::myProcNo());
            const label startB = globalIndex(pB.size()).offset(Pstream::myProcNo());

            // Match by face centre, within a tenth of each face's size
            // (OpenFOAM's matchPoints: robust to round-off in the centres,
            // which a sort is not); every rank gets the same pairing
            labelList aToB;
            const scalarField tolA(0.1*sqrt(gMagSf));
            if (!matchPoints(ca, cb, tolA, false, aToB) || min(aToB) < 0)
            {
                label bad = 0;
                label nBad = 0;
                scalar worst = 0;
                forAll(aToB, k)
                {
                    if (aToB[k] >= 0) continue;
                    if (nBad++ == 0) bad = k;
                    scalar dmin = great;
                    forAll(cb, j) dmin = min(dmin, mag(cb[j] - ca[k]));
                    worst = max(worst, dmin/sqrt(gMagSf[k]));
                }
                Info<< "interface " << nameA << ": " << nBad << " of "
                    << aToB.size() << " faces unmatched; worst nearest"
                    << " distance " << worst << " face sizes" << endl;
                FatalErrorInFunction
                    << "interface " << nameA << ": the face at "
                    << ca[bad] << " has no partner on " << nameB << " within "
                    << tolA[bad] << "; the conjugate solve needs a conformal"
                    << " interface" << exit(FatalError);
            }
            std::vector<label> oa(ca.size());
            std::vector<label> ob(ca.size());
            forAll(aToB, k)
            {
                oa[k] = k;
                ob[k] = aToB[k];
            }

            const label np = ca.size();
            interface ifc;
            ifc.rA = ra;
            ifc.rB = rb;
            ifc.pA = pa;
            ifc.pB = pb;
            ifc.pairA.setSize(np);
            ifc.pairB.setSize(np);
            ifc.gidA.resize(np);
            ifc.gidB.resize(np);
            ifc.hA.setSize(ra < nFluid_ ? 0 : np);
            ifc.hB.setSize(np);
            ifc.magSf.setSize(np);
            DynamicList<label> aFace, aPair, bFace, bPair;
            for (label k = 0; k < np; k++)
            {
                ifc.pairA[k] = oa[k];
                ifc.pairB[k] = ob[k];
                if (mag(ca[oa[k]] - cb[ob[k]]) > tolA[oa[k]])
                {
                    FatalErrorInFunction
                        << "interface " << nameA << ": face centres "
                        << ca[oa[k]] << " and " << cb[ob[k]]
                        << " do not match; the conjugate solve needs a"
                        << " conformal interface" << exit(FatalError);
                }
                ifc.gidA[k] = int(std::llround(gRowA[oa[k]]));
                ifc.gidB[k] = int(std::llround(gRowB[ob[k]]));
                if (ra >= nFluid_) ifc.hA[k] = kappa_[ra - nFluid_]*gdA[oa[k]];
                ifc.hB[k] = kappa_[rb - nFluid_]*gdB[ob[k]];
                ifc.magSf[k] = gMagSf[oa[k]];
                if (oa[k] >= startA && oa[k] < startA + pA.size())
                {
                    aFace.append(oa[k] - startA);
                    aPair.append(k);
                }
                if (ob[k] >= startB && ob[k] < startB + pB.size())
                {
                    bFace.append(ob[k] - startB);
                    bPair.append(k);
                }
            }
            ifc.faceA.transfer(aFace);
            ifc.pairOfA.transfer(aPair);
            ifc.faceB.transfer(bFace);
            ifc.pairOfB.transfer(bPair);
            Info<< "Conjugate interface " << nameA << ": " << np
                << " face pairs" << endl;
            ifaces_.append(ifc);
        }
    }
}


void Foam::conjugateEnergy::readHeatSources()
{
    heatSource_.setSize(solids_.size());
    forAll(solids_, s)
    {
        const fvMesh& mesh = solids_[s];
        // READ_IF_PRESENT through IOdictionary, which reads the case's
        // constant/<solid>/fvModels in a decomposed run too (a global file;
        // decomposePar copies only the mesh into processor*/constant)
        const IOdictionary models
        (
            IOobject
            (
                "fvModels",
                mesh.time().constant(),
                mesh,
                IOobject::READ_IF_PRESENT,
                IOobject::NO_WRITE,
                false
            )
        );
        forAllConstIter(dictionary, models, iter)
        {
            if (!iter().isDict())
            {
                continue;
            }
            const dictionary& d = iter().dict();
            const word type(d.lookup("type"));
            if (type != "heatSource")
            {
                FatalIOErrorInFunction(d)
                    << "fvModel " << iter().keyword() << " (" << type
                    << ") in solid region " << mesh.name() << ": the conjugate"
                    << " solve takes heatSource only" << exit(FatalIOError);
            }
            const fvCellZone zone(mesh, d);
            const scalar V = zone.V();
            const scalar q =
                d.found("q")
              ? d.lookup<scalar>("q")
              : d.lookup<scalar>("Q")/max(V, vSmall);
            scalarField& Q = heatSource_[s];
            if (Q.empty())
            {
                Q.setSize(mesh.nCells(), 0.0);
            }
            const scalarField& Vc = mesh.V();
            if (zone.all())
            {
                forAll(Q, c) Q[c] += q*Vc[c];
            }
            else
            {
                const labelUList& cells = zone.zone();
                forAll(cells, i) Q[cells[i]] += q*Vc[cells[i]];
            }
            Info<< "Conjugate region " << mesh.name() << ": heatSource "
                << iter().keyword() << ", " << q << " W/m^3 over "
                << V << " m^3 (" << q*V << " W)" << endl;
        }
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

    // rows are local, columns global (rowStart_ + local, or another rank's)
    const int g0 = int(rowStart_);
    auto region = [&](const fvMesh& mesh, label off)
    {
        const label nc = mesh.nCells();
        for (label i = 0; i < nc; i++)
        {
            rows.push_back(off + i); cols.push_back(g0 + off + i);
        }
        endSegment(rows.size());
        const labelUList& l = mesh.lduAddr().lowerAddr();
        const labelUList& u = mesh.lduAddr().upperAddr();
        forAll(l, f)
        {
            rows.push_back(off + l[f]); cols.push_back(g0 + off + u[f]);   // upper
        }
        endSegment(rows.size());
        forAll(l, f)
        {
            rows.push_back(off + u[f]); cols.push_back(g0 + off + l[f]);   // lower
        }
        endSegment(rows.size());
        // Coupled patches (cyclic, processor): each face's cell coupled to
        // its partner's cell, here or on the neighbour rank.
        const std::vector<std::vector<int>> partner = coupledPartnerRows(mesh, g0 + off);
        forAll(mesh.boundary(), pi)
        {
            const fvPatch& patch = mesh.boundary()[pi];
            if (!patch.coupled()) continue;
            const labelUList& fc = patch.faceCells();
            forAll(fc, i)
            {
                rows.push_back(off + fc[i]); cols.push_back(partner[pi][i]);
            }
            endSegment(rows.size());
        }
    };
    forAll(fluids_, f)
    {
        region(fluids_[f], offset_[f]);
    }
    forAll(solids_, s)
    {
        region(solids_[s], offset_[nFluid_ + s]);
    }
    // Interfaces: the A rows of the pairs whose A face is here, then the B
    // rows of those whose B face is here
    for (const interface& ifc : ifaces_)
    {
        const labelUList& fcA = regionMesh(ifc.rA).boundary()[ifc.pA].faceCells();
        const labelUList& fcB = regionMesh(ifc.rB).boundary()[ifc.pB].faceCells();
        const label oA = offset_[ifc.rA];
        const label oB = offset_[ifc.rB];
        forAll(ifc.faceA, i)
        {
            const int a = oA + fcA[ifc.faceA[i]];
            rows.push_back(a); cols.push_back(g0 + a);
            rows.push_back(a); cols.push_back(ifc.gidB[ifc.pairOfA[i]]);
        }
        endSegment(rows.size());
        forAll(ifc.faceB, i)
        {
            const int b = oB + fcB[ifc.faceB[i]];
            rows.push_back(b); cols.push_back(g0 + b);
            rows.push_back(b); cols.push_back(ifc.gidA[ifc.pairOfB[i]]);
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

    // Non-orthogonal correction, as gaussLaplacianScheme adds it: only for
    // schemes that have one (uncorrected and orthogonal abort when asked).
    // With fluxRequired or not the source is the same
    if (solidSnGrad_[s]().corrected())
    {
        source =
            mesh.V()
           *fvc::div(gammaMagSf*solidSnGrad_[s]().correction(T))().primitiveField();
    }
    else
    {
        source = scalarField(mesh.nCells(), scalar(0));
    }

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


Foam::tmp<Foam::scalarField> Foam::conjugateEnergy::hAPairs
(
    const interface& ifc,
    const UPtrList<const volScalarField>& alphaEffs
) const
{
    if (ifc.rA >= nFluid_)
    {
        return tmp<scalarField>(new scalarField(ifc.hA));
    }
    // The fluid side: rhoCp*alphaEff*deltaCoeff of every interface face,
    // all ranks, then by pair
    const label fl = ifc.rA;
    const fvPatch& pF = fluids_[fl].boundary()[ifc.pA];
    const scalarField& dF = pF.deltaCoeffs();
    const scalarField& aF = alphaEffs[fl].boundaryField()[ifc.pA];
    scalarField h(pF.size());
    forAll(h, f) h[f] = rhoCps_[fl]*aF[f]*dF[f];
    const scalarField hAll(allFaces(h));
    tmp<scalarField> th(new scalarField(ifc.pairA.size()));
    scalarField& hp = th.ref();
    forAll(hp, k) hp[k] = hAll[ifc.pairA[k]];
    return th;
}


void Foam::conjugateEnergy::assemble
(
    const UPtrList<const surfaceScalarField>& phis,
    const UPtrList<const volScalarField>& alphaEffs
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
        const labelHashSet& skip,
        const volScalarField& T,
        const scalar rhoC
    )
    {
        scalarField diag(diag0);
        scalarField source(source0);
        if (transient_)
        {
            // rhoC*ddt(T)*V: Euler, or backward with OpenFOAM's coefficients
            // (backwardDdtScheme), from this region's own old levels
            const scalar dt = mesh.time().deltaTValue();
            const volScalarField& T0 = T.oldTime();
            const volScalarField& T00 = T0.oldTime();
            scalar cN = 1, cO = 1, cOO = 0;
            if (backward_ && T00.timeIndex() != T0.timeIndex())
            {
                const scalar dt0 = mesh.time().deltaT0Value();
                cOO = dt*dt/(dt0*(dt + dt0));
                cN = 1 + dt/(dt + dt0);
                cO = cN + cOO;
            }
            const scalarField& V = mesh.V();
            forAll(diag, i)
            {
                const scalar c = rhoC*V[i]/dt;
                diag[i] += cN*c;
                source[i] +=
                    c*(cO*T0.primitiveField()[i] - cOO*T00.primitiveField()[i]);
            }
        }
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

    // Fluids: the same equation as the segregated path, in W/K.
    forAll(fluids_, f)
    {
        volScalarField& Tf = Tfs_[f];
        fvScalarMatrix TEqn
        (
            fvm::div(phis[f], Tf, TdivSchemes_[f])
          - fvm::laplacian(alphaEffs[f], Tf)
        );
        TEqn *= dimensionedScalar("rhoCp", dimless, rhoCps_[f]);
        labelHashSet skip;
        for (const interface& ifc : ifaces_)
        {
            if (ifc.rA == f) skip.insert(ifc.pA);
        }
        region
        (
            TEqn.diag(), TEqn.upper(),
            TEqn.hasLower() ? TEqn.lower() : TEqn.upper(),
            TEqn.source(), TEqn.internalCoeffs(), TEqn.boundaryCoeffs(),
            fluids_[f], offset_[f], skip, Tfs_[f], rhoCps_[f]
        );
    }
    forAll(solids_, s)
    {
        labelHashSet skip;
        for (const interface& ifc : ifaces_)
        {
            if (ifc.rA == nFluid_ + s) skip.insert(ifc.pA);
            if (ifc.rB == nFluid_ + s) skip.insert(ifc.pB);
        }
        // The solid's heat sources, in W per cell, on the right-hand side
        auto withSources = [&](const scalarField& source)
        {
            tmp<scalarField> t(new scalarField(source));
            if (heatSource_[s].size()) t.ref() += heatSource_[s];
            return t;
        };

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
                TEqn.diag(), TEqn.upper(), TEqn.upper(),
                withSources(TEqn.source())(),
                TEqn.internalCoeffs(), TEqn.boundaryCoeffs(),
                solids_[s], offset_[nFluid_ + s], skip, Ts_[s],
                transient_ ? rhoCvS_[s] : 0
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
                diag, solidUpper_[s], solidUpper_[s], withSources(source)(),
                ic, bc, mesh, offset_[nFluid_ + s], skip, Ts_[s],
                transient_ ? rhoCvS_[s] : 0
            );
        }
    }
    solidCached_ = true;

    // Interfaces: series conductance between the two cells of each pair.
    for (const interface& ifc : ifaces_)
    {
        const scalarField hA(hAPairs(ifc, alphaEffs));
        auto G = [&](label pair)
        {
            return ifc.magSf[pair]/(1.0/hA[pair] + 1.0/ifc.hB[pair]);
        };
        // two contributions per local face of each side: G, -G
        scatterSegment
        (
            k, 2*ifc.faceA.size(),
            [&](label j) { const scalar g = G(ifc.pairOfA[j/2]); return (j % 2) ? -g : g; }
        );
        scatterSegment
        (
            k, 2*ifc.faceB.size(),
            [&](label j) { const scalar g = G(ifc.pairOfB[j/2]); return (j % 2) ? -g : g; }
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


void Foam::conjugateEnergy::setTransient(const bool backward)
{
    transient_ = true;
    backward_ = backward;
    rhoCvS_.setSize(solids_.size());
    forAll(solids_, s)
    {
        rhoCvS_[s] = readRhoCv(solids_[s]);
        Info<< "Conjugate region " << solids_[s].name() << ": rho*Cv = "
            << rhoCvS_[s] << " J/(m^3 K)" << endl;
    }
    // Keep two old time levels of every temperature
    for (label r = 0; r < nFluid_ + solids_.size(); r++)
    {
        regionT(r).oldTime().oldTime();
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
            reduce(dmax, maxOp<scalar>());
            Info<< "conjugate cyclic check: " << region << ' ' << p.name()
                << " <-> " << mesh.boundary()[c.nbrPatchIndex()].name()
                << ": max |T - T_nbr| = " << dmax << nl;
        }
    };

    forAll(fluids_, f)
    {
        check(fluids_[f], Tfs_[f], fluids_[f].name());
    }
    forAll(solids_, s)
    {
        check(solids_[s], Ts_[s], solids_[s].name());
    }
}


void Foam::conjugateEnergy::residual(scalar& res, scalar& normFactor) const
{
    // OpenFOAM's normalised residual (lduMatrix::solver::normFactor) of the
    // combined system at x_.
#ifdef HAVE_PETSC
    if (petscA_)
    {
        // Parallel: A x through the distributed Mat; the sums over all ranks
        Mat A = static_cast<Mat>(petscA_);
        std::vector<double> ax(n_, 0.0);
        Vec xv, axv;
        VecCreateMPIWithArray(PETSC_COMM_WORLD, 1, PetscInt(n_), PETSC_DECIDE, x_.data(), &xv);
        VecCreateMPIWithArray(PETSC_COMM_WORLD, 1, PetscInt(n_), PETSC_DECIDE, ax.data(), &axv);
        MatMult(A, xv, axv);
        VecDestroy(&axv);
        VecDestroy(&xv);
        scalar xSum = 0.0;
        for (label i = 0; i < n_; i++) xSum += x_[i];
        reduce(xSum, sumOp<scalar>());
        const scalar xRef = xSum/max(scalar(nGlobal_), 1.0);
        scalar sumR = 0.0;
        scalar sumN = 0.0;
        for (label i = 0; i < n_; i++)
        {
            scalar rowSum = 0.0;
            for (int q = rowPtr_[i]; q < rowPtr_[i + 1]; q++) rowSum += values_[q];
            const scalar axRef = rowSum*xRef;
            sumR += std::abs(rhs_[i] - ax[i]);
            sumN += std::abs(ax[i] - axRef) + std::abs(rhs_[i] - axRef);
        }
        reduce(sumR, sumOp<scalar>());
        reduce(sumN, sumOp<scalar>());
        normFactor = sumN + small;
        res = sumR/normFactor;
        return;
    }
#endif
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
void Foam::conjugateEnergy::petscMatCreate()
{
    petscMatDestroy();
    petscEnsure();
    // MPIAIJ from the local rows (global columns); PETSc copies the arrays.
    static_assert(sizeof(PetscInt) == sizeof(int), "PETSc with 32-bit indices");
    Mat A;
    petscCheck
    (
        MatCreateMPIAIJWithArrays
        (
            PETSC_COMM_WORLD, PetscInt(n_), PetscInt(n_), PETSC_DETERMINE, PETSC_DETERMINE,
            reinterpret_cast<const PetscInt*>(rowPtr_.data()),
            reinterpret_cast<const PetscInt*>(colIdx_.data()),
            reinterpret_cast<const PetscScalar*>(values_.data()), &A
        ),
        "MatCreateMPIAIJWithArrays"
    );
    petscA_ = A;
}


void Foam::conjugateEnergy::petscMatDestroy()
{
    if (petscA_)
    {
        Mat A = static_cast<Mat>(petscA_);
        MatDestroy(&A);
        petscA_ = nullptr;
    }
}


void Foam::conjugateEnergy::petscEnsure()
{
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
}


Foam::label Foam::conjugateEnergy::solvePetsc(scalar initialResidual, scalar normFactor)
{
    const auto t0 = std::chrono::steady_clock::now();
    petscEnsure();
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
    // Serial: a SeqAIJ on the CSR arrays themselves; parallel: the MPIAIJ
    // petscMatCreate built for this outer iteration.
    const bool par = petscA_ != nullptr;
    const MPI_Comm comm = par ? PETSC_COMM_WORLD : PETSC_COMM_SELF;
    Mat A;
    Vec b, x;
    KSP ksp;
    if (par)
    {
        A = static_cast<Mat>(petscA_);
        petscCheck(VecCreateMPIWithArray(comm, 1, PetscInt(n_), PETSC_DECIDE, rhs_.data(), &b), "VecCreate b");
        petscCheck(VecCreateMPIWithArray(comm, 1, PetscInt(n_), PETSC_DECIDE, x_.data(), &x), "VecCreate x");
    }
    else
    {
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
        petscCheck(VecCreateSeqWithArray(comm, 1, PetscInt(n_), rhs_.data(), &b), "VecCreate b");
        petscCheck(VecCreateSeqWithArray(comm, 1, PetscInt(n_), x_.data(), &x), "VecCreate x");
    }
    petscCheck(KSPCreate(comm, &ksp), "KSPCreate");
    KSPSetOptionsPrefix(ksp, "conj_");
    KSPSetOperators(ksp, A, A);
    KSPSetPCSide(ksp, PC_RIGHT);
    KSPSetNormType(ksp, KSP_NORM_UNPRECONDITIONED);

    // OpenFOAM's normalised residual is sum|r|/normFactor <= sqrt(n)||r||_2/
    // normFactor, so this absolute 2-norm target (with the Eigen path's 0.1
    // margin) meets conjugateTolerance; conjugateRelTol > 0 asks instead for
    // a fixed reduction per outer iteration.
    const PetscReal atol = 0.1*tolerance_*normFactor/std::sqrt(scalar(nGlobal_));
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
    if (!par) MatDestroy(&A);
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
    UPtrList<const surfaceScalarField> phis(1);
    UPtrList<const volScalarField> alphaEffs(1);
    phis.set(0, &phi);
    alphaEffs.set(0, &alphaEff);
    solve(phis, alphaEffs);
}


Foam::scalar Foam::conjugateEnergy::solve
(
    const UPtrList<const surfaceScalarField>& phis,
    const UPtrList<const volScalarField>& alphaEffs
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
    assemble(phis, alphaEffs);
    const double tAssemble = lap();

    // Current temperatures as the initial guess.
    forAll(fluids_, f)
    {
        const label off = offset_[f];
        const label nf = fluids_[f].nCells();
        const scalar* Tf = Tfs_[f].primitiveField().cdata();
        #pragma omp parallel for schedule(static)
        for (label i = 0; i < nf; i++) x_[off + i] = Tf[i];
    }
    forAll(solids_, s)
    {
        const label off = offset_[nFluid_ + s];
        const label ns = solids_[s].nCells();
        const scalar* Ts = Ts_[s].primitiveField().cdata();
        #pragma omp parallel for schedule(static)
        for (label i = 0; i < ns; i++) x_[off + i] = Ts[i];
    }
#ifdef HAVE_PETSC
    if (Pstream::parRun())
    {
        petscMatCreate();
    }
#endif
    const double tScatter = lap();

    solverPerformance perf(solverName_ + "Conjugate", Tfs_[0].name());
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
#ifdef HAVE_PETSC
    petscMatDestroy();
#endif
    perf.print(Info);
    Residuals<scalar>::append(fluids_[0], perf);

    // Distribute, then the interface temperature onto both interface patches.
    forAll(fluids_, f)
    {
        const label off = offset_[f];
        scalar* Tf = Tfs_[f].primitiveFieldRef().data();
        const label nf = fluids_[f].nCells();
        #pragma omp parallel for schedule(static)
        for (label i = 0; i < nf; i++) Tf[i] = x_[off + i];
    }
    forAll(solids_, s)
    {
        const label off = offset_[nFluid_ + s];
        scalar* Ti = Ts_[s].primitiveFieldRef().data();
        const label ns = solids_[s].nCells();
        #pragma omp parallel for schedule(static)
        for (label i = 0; i < ns; i++) Ti[i] = x_[off + i];
    }
    for (const interface& ifc : ifaces_)
    {
        const fvPatch& pA = regionMesh(ifc.rA).boundary()[ifc.pA];
        const fvPatch& pB = regionMesh(ifc.rB).boundary()[ifc.pB];
        const scalarField hA(hAPairs(ifc, alphaEffs));
        const scalarField Ta(allFaces(scalarField(regionT(ifc.rA).primitiveField(), pA.faceCells())));
        const scalarField Tb(allFaces(scalarField(regionT(ifc.rB).primitiveField(), pB.faceCells())));
        auto Tw = [&](label k)
        {
            const scalar h1 = hA[k];
            const scalar h2 = ifc.hB[k];
            return (h1*Ta[ifc.pairA[k]] + h2*Tb[ifc.pairB[k]])/(h1 + h2);
        };
        scalarField tA(pA.size(), 0.0);
        scalarField tB(pB.size(), 0.0);
        forAll(ifc.faceA, i) tA[ifc.faceA[i]] = Tw(ifc.pairOfA[i]);
        forAll(ifc.faceB, i) tB[ifc.faceB[i]] = Tw(ifc.pairOfB[i]);
        regionT(ifc.rA).boundaryFieldRef()[ifc.pA] == tA;
        regionT(ifc.rB).boundaryFieldRef()[ifc.pB] == tB;
    }
    forAll(Tfs_, f)
    {
        Tfs_[f].correctBoundaryConditions();
    }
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

    return res0;
}


void Foam::conjugateEnergy::reportInterfaceHeat
(
    const UPtrList<const volScalarField>& alphaEffs
) const
{
    for (const interface& ifc : ifaces_)
    {
        const fvPatch& pA = regionMesh(ifc.rA).boundary()[ifc.pA];
        const fvPatch& pB = regionMesh(ifc.rB).boundary()[ifc.pB];
        const scalarField hA(hAPairs(ifc, alphaEffs));
        const scalarField Ta(allFaces(scalarField(regionT(ifc.rA).primitiveField(), pA.faceCells())));
        const scalarField Tb(allFaces(scalarField(regionT(ifc.rB).primitiveField(), pB.faceCells())));
        // Every rank holds all pairs: sum them once, on any rank
        scalar Q = 0;
        forAll(ifc.pairA, k)
        {
            const scalar G = ifc.magSf[k]/(1.0/hA[k] + 1.0/ifc.hB[k]);
            Q += G*(Ta[ifc.pairA[k]] - Tb[ifc.pairB[k]]);
        }
        Info<< "conjugate interface heat: " << pA.name() << ": " << Q
            << " W from " << regionMesh(ifc.rA).name() << " to "
            << regionMesh(ifc.rB).name() << endl;
    }
}



// ************************************************************************* //
