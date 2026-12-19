/*---------------------------------------------------------------------------*\
  =========                 |
  \\      /  F ield         | coupledSimpleFoam: GPU chemistry for OpenFOAM 14
   \\    /   O peration     |
    \\  /    A nd           |
     \\/     M anipulation  |
-------------------------------------------------------------------------------
License
    This file is part of coupledSimpleFoam, built against OpenFOAM.

    It is free software: you can redistribute it and/or modify it under the
    terms of the GNU General Public License as published by the Free Software
    Foundation, either version 3 of the License, or (at your option) any later
    version. See <http://www.gnu.org/licenses/>.

Class
    Foam::chemistryModels::gpu

Description
    The standard chemistry model with the cell-by-cell ODE solve moved to an
    NVIDIA GPU: every cell of the chemistry zone is integrated at once, one
    cell per GPU thread in double precision, by gpuchem (a Rosenbrock method
    with an analytic Jacobian; see cuda/gpuchem.h).

    The mechanism is taken from the model's own reactions and species thermo,
    so the GPU integrates exactly the chemistry the standard model would.
    Supported: Arrhenius, third-body Arrhenius and Lindemann or Troe fall-off
    reactions, reversible, irreversible or with an explicit reverse Arrhenius
    rate, JANAF species thermo, up to 63 species. Anything else stops the run
    at start with a message naming the reaction.

    Reduction and tabulation are not applied (every cell is integrated).

Usage
    constant/chemistryProperties:
    \verbatim
        type        gpu;          // in place of standard
        chemistry   on;
        initialChemicalTimeStep 1e-7;
        ode
        {
            solver  seulex;       // still read by the standard model; unused
            absTol  1e-8;         // used by the GPU integrator
            relTol  0.1;
            maxSteps 100000;      // optional
        }
        gpuReport   no;           // yes: each solve's cells and seconds
    \endverbatim
    and the solver run with -libs '("libgpuChemistry.dll")' (or .so).

SourceFiles
    gpu_chemistryModel.C

\*---------------------------------------------------------------------------*/

#ifndef gpu_chemistryModel_H
#define gpu_chemistryModel_H

#include "Standard_chemistryModel.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{
namespace chemistryModels
{

/*---------------------------------------------------------------------------*\
                             Class gpu Declaration
\*---------------------------------------------------------------------------*/

template<class ThermoType>
class gpu
:
    public Standard<ThermoType>
{
    // Private Data

        //- gpuchem's handle for the uploaded mechanism
        int handle_;

        //- Integration tolerances (the ode dictionary's)
        scalar absTol_;
        scalar relTol_;
        label maxSteps_;

        //- Report each solve's cells and time (gpuReport in chemistryProperties)
        Switch report_;

        //- Diagnosis (gpuCompare in chemistryProperties): also run the
        //  standard model each step and report the largest difference;
        //  gpuCompare std keeps the standard rates instead of the GPU's
        word compare_;

        //- Host buffers, zone cell by zone cell
        List<double> p_, T_, Y_, dt_, h_;


    // Private Member Functions

        //- Flatten the mechanism and hand it to gpuchem
        void upload();

        //- Integrate every cell of the zone over its deltaT
        template<class DeltaTType>
        scalar solveAll(const DeltaTType& deltaT);


public:

    //- Runtime type information
    TypeName("gpu");


    // Constructors

        //- Construct from thermo
        gpu(const fluidMulticomponentThermo& thermo);

        //- Disallow default bitwise copy construction
        gpu(const gpu&) = delete;


    //- Destructor
    virtual ~gpu();


    // Member Functions

        //- Solve the reaction system for the given time step
        //  and return the characteristic time
        virtual scalar solve(const scalar deltaT);

        //- Solve the reaction system for the given time step
        //  and return the characteristic time
        virtual scalar solve(const scalarField& deltaT);


    // Member Operators

        //- Disallow default bitwise assignment
        void operator=(const gpu&) = delete;
};


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace chemistryModels
} // End namespace Foam

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#ifdef NoRepository
    #include "gpu_chemistryModel.C"
#endif

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif

// ************************************************************************* //
