/*---------------------------------------------------------------------------*\
  coupledSimpleFoam - Copyright (C) 2026 dhanninacs - GPL-3.0-or-later

Class
    Foam::conjugateEnergy

Description
    Conjugate heat transfer for coupledSimpleFoam: the fluid region's
    temperature and every solid region's temperature solved as ONE linear
    system, the interfaces written into the matrix rather than exchanged as
    boundary values between region solves.

    Run the solver on the fluid region (-region fluid) and name the solids:

        COUPLED
        {
            solveEnergy     yes;
            Pr              0.7;
            solidRegions    (solid);      // regions from splitMeshRegions
            rhoCp           1;            // fluid rho*Cp [J/m^3/K]
            conjugateSolver PETSc;        // PETSc (CPU, also -parallel),
                                          // Eigen (CPU) or AmgX (GPU)
            conjugateTolerance 1e-10;     // OpenFOAM-normalised residual
            conjugateMaxIter   1000;
        }

    Each region's equation is OpenFOAM's own fvScalarMatrix: the fluid's
    div(phi,T) - laplacian(alphaEff,T), scaled by rhoCp so it is in W/K like
    the solids' -laplacian(kappa,T) (kappa from constant/<solid>/
    physicalProperties, mixture/transport/kappa).  Boundary coefficients of
    every non-interface patch are added as fvMatrix::solve adds them.  An
    interface face pair (patch <a>_to_<b> of region a and <b>_to_<a> of region
    b, fluid-solid or solid-solid, matched by face centre) adds the series
    conductance
        G = |Sf| / (1/(k_a*delta_a) + 1/(k_b*delta_b))
    between its two cells - the discrete form of continuous temperature and
    heat flux at the interface, which is what coupledTemperature converges
    to.  After the solve the interface patches (fixedValue, or
    coupledTemperature in a foamMultiRun case) are set to the interface
    temperature, so post-processing sees it.

    A heatSource in constant/<solid>/fvModels (q in W/m^3 or Q in W, over its
    cellZone or all cells) is added to that solid's rows; any other fvModel
    in a solid is refused.

    Runs on one rank with any conjugateSolver, and under -parallel with
    conjugateSolver PETSc: rows are numbered rank by rank, processor patches
    couple to the neighbour rank's cells, and interface face pairs are
    matched over all ranks.  Conformal interfaces only (every face matched).

\*---------------------------------------------------------------------------*/

#ifndef conjugateEnergy_H
#define conjugateEnergy_H

#include "fvMesh.H"
#include "volFields.H"
#include "surfaceFields.H"
#include "PtrList.H"
#include "FieldField.H"
#include "HashSet.H"
#include "snGradScheme.H"

#include <memory>
#include <vector>

namespace Foam
{

class conjugateEnergy
{
    struct interface
    {
        //- The two regions (f < nFluid_: fluid f; nFluid_ + s: solid s;
        //  rA < rB) and their interface patches
        label rA;
        label rB;
        label pA;
        label pB;
        //- Face pairs k, matched by face centre over all ranks: the A and B
        //  face of pair k in the rank-ordered concatenation of the patch's
        //  faces, the global rows of their cells, the constant conductance
        //  kappa*deltaCoeff of each solid side, and the face area
        labelList pairA;
        labelList pairB;
        std::vector<int> gidA;
        std::vector<int> gidB;
        scalarField hA;
        scalarField hB;
        scalarField magSf;
        //- The pairs whose A (B) face is on this rank: the local patch face
        //  and the pair
        labelList faceA;
        labelList pairOfA;
        labelList faceB;
        labelList pairOfB;
    };

    //- The fluid regions, their temperatures and rho*Cp
    UPtrList<fvMesh> fluids_;
    UPtrList<volScalarField> Tfs_;
    scalarList rhoCps_;
    label nFluid_;
    const word solverName_;
    const scalar tolerance_;
    const label maxIter_;
    //- AmgX AMG smoother of the conjugate solve (DILU | GS)
    const word smoother_;

    PtrList<fvMesh> solids_;
    PtrList<volScalarField> Ts_;
    scalarList kappa_;

    //- Transient (setTransient): a time term in every region, Euler or
    //  backward; the solids' volumetric heat capacity rho*Cv, J/(m^3 K)
    bool transient_ = false;
    bool backward_ = false;
    scalarList rhoCvS_;
    //- Each solid's heat sources from its fvModels, in W per cell (empty
    //  when it has none)
    List<scalarField> heatSource_;
    //- Each fluid's div(phi,T) scheme name (multiRegionCase::TdivScheme)
    wordList TdivSchemes_;
    List<interface> ifaces_;

    //- Row offset of each region (fluids, then solids) and the total, on
    //  this rank
    labelList offset_;
    label n_;
    //- First global row of this rank, and the global row count (parallel:
    //  rows are numbered rank by rank; serial: 0 and n_)
    label rowStart_;
    label nGlobal_;

    //- CSR pattern of the combined system and, for every contribution in
    //  assembly order, its slot in the value array
    std::vector<int> rowPtr_;
    std::vector<int> colIdx_;
    std::vector<int> slot_;
    std::vector<double> values_;
    std::vector<double> rhs_;
    std::vector<double> x_;
    bool patternBuilt_;

    //- The contribution list in segments, in assembly order: [begin, end)
    //  into slot_, and whether every slot of the segment is distinct.  A
    //  distinct segment is scattered in parallel: each value is still added
    //  exactly once to a slot that no other contribution of the segment
    //  touches, so the result is the serial one bit for bit.
    std::vector<int> segBegin_;
    std::vector<char> segDistinct_;
    //- The next segment while buildPattern records / assemble scatters
    label seg_;

    //- The solids' -laplacian(kappa, T) coefficients that never change
    //  (constant kappa, static mesh): the raw diagonal and the upper
    //  (= lower) coefficients.  Built from the first full matrix; every
    //  later iteration recomputes only what depends on T - the
    //  non-orthogonal correction source and the boundary coefficients.
    PtrList<scalarField> solidDiag_;
    PtrList<scalarField> solidUpper_;
    //- kappa |Sf| of each solid, and its Laplacian's own snGrad scheme
    PtrList<surfaceScalarField> solidGammaMagSf_;
    List<tmp<fv::snGradScheme<scalar>>> solidSnGrad_;
    bool solidCached_;

    //- Opaque AmgX state (matrix, vectors) when the GPU solver is used
    void* amgx_;

    //- PETSc was initialised by this object (conjugateSolver PETSc) and is
    //  finalised by its destructor
    bool petscInitHere_;
    //- Parallel runs: the combined matrix as a PETSc MPIAIJ Mat for the
    //  current outer iteration (residual and solve)
    mutable void* petscA_;
#ifdef HAVE_PETSC
    void petscMatCreate();
    void petscMatDestroy();
#endif
#ifdef HAVE_PETSC
    //- conjugateSolver PETSc: BiCGStab + BoomerAMG on one rank
    label solvePetsc(scalar initialResidual, scalar normFactor);
    void petscEnsure();
#endif

    //- COUPLED/conjugateRelTol: fixed AmgX reduction per outer iteration
    //  with the solver kept (0 = solve to conjugateTolerance every time)
    const scalar relTol_;

    //- COUPLED/timing: print the wall time of each part of solve()
    const bool timing_;
    //- solveSystem's own split: AmgX configuration and setup, and the solve
    scalar tSetup_;
    scalar tKrylov_;

    void matchInterfaces();
    void readHeatSources();
    //- Region r's mesh and temperature (fluids first, then solids)
    const fvMesh& regionMesh(const label r) const
    {
        return r < nFluid_ ? fluids_[r] : solids_[r - nFluid_];
    }
    volScalarField& regionT(const label r)
    {
        return r < nFluid_ ? Tfs_[r] : Ts_[r - nFluid_];
    }
    const volScalarField& regionT(const label r) const
    {
        return r < nFluid_ ? Tfs_[r] : Ts_[r - nFluid_];
    }
    //- The conductance of each side of every pair, indexed by pair: the
    //  fluid side's rhoCp*alphaEff*deltaCoeff, or a solid's constant one
    tmp<scalarField> hAPairs
    (
        const interface& ifc,
        const UPtrList<const volScalarField>& alphaEffs
    ) const;
    //- Construct from the fluids (the solids come from solidRegions)
    void construct(const dictionary& coupledDict);
    void buildPattern();
    //- Mark the end of a contribution segment (buildPattern)
    void endSegment(const size_t nContrib);
    //- Add n contributions value(i) to their slots, as the next segment
    template<class ValueFn>
    void scatterSegment(label& k, const label n, const ValueFn& value);
    //- The values and right-hand side of the combined system, written
    //  straight into values_ / rhs_ in the order buildPattern recorded
    void assemble
    (
        const UPtrList<const surfaceScalarField>& phis,
        const UPtrList<const volScalarField>& alphaEffs
    );
    //- Solid s's matrix in the original's terms: diag (raw), upper, source,
    //  and the internal/boundary coefficients of every patch
    void solidMatrix
    (
        const label s,
        scalarField& diag,
        scalarField& source,
        FieldField<Field, scalar>& internalCoeffs,
        FieldField<Field, scalar>& boundaryCoeffs,
        const labelHashSet& skip
    );
    label solveSystem(scalar initialResidual, scalar normFactor);
    void residual(scalar& res, scalar& normFactor) const;

public:

    conjugateEnergy
    (
        fvMesh& fluid,
        volScalarField& Tf,
        const dictionary& coupledDict
    );
    //- Several fluid regions (each with its own rho*Cp), the solids from
    //  coupledDict's solidRegions; interfaces fluid-solid or solid-solid
    conjugateEnergy
    (
        const UPtrList<fvMesh>& fluids,
        const UPtrList<volScalarField>& Tfs,
        const scalarList& rhoCps,
        const dictionary& coupledDict
    );

    ~conjugateEnergy();

    //- Assemble, solve and distribute T over all regions; records the
    //  residual for residualControl like fvMatrix::solve does
    void solve(const surfaceScalarField& phi, const volScalarField& alphaEff);
    //- The same for several fluids, each with its own flux and alphaEff;
    //  returns the initial residual
    scalar solve
    (
        const UPtrList<const surfaceScalarField>& phis,
        const UPtrList<const volScalarField>& alphaEffs
    );
    //- Add the time term rhoCp*ddt(T) to every region from now on (the
    //  fluids' rhoCp, the solids' rho*Cv from physicalProperties): Euler, or
    //  backward (Euler on a step whose two old levels coincide)
    void setTransient(const bool backward);

    //- Print the heat crossing each interface, in W, from region A to B
    void reportInterfaceHeat(const UPtrList<const volScalarField>& alphaEffs) const;

    //- Report the largest T difference across each cyclic pair in every
    //  region. On a conformal cyclic the two sides must agree; a large value
    //  means the temperature is not periodic (the cyclic is not coupled).
    void cyclicCheck() const;
};

} // End namespace Foam

#endif
