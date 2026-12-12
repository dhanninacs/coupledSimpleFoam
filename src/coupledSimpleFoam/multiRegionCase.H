/*---------------------------------------------------------------------------*\
  coupledSimpleFoam - Copyright (C) 2026 dhanninacs - GPL-3.0-or-later

Class
    Foam::multiRegionCase

Description
    Reads a case laid out for foamMultiRun, so that coupledSimpleFoam runs it
    from the same files.

    A case whose system/controlDict has a regionSolvers dictionary, run
    without -region:

        regionSolvers
        {
            fluid   fluid;      // or incompressibleFluid: exactly one
            metal   solid;      // any number of solids
            heater  solid;
        }

    - The fluid region is the coupled p-U region and every solid joins the
      conjugate temperature system (conjugateEnergy).
    - A fluid region with a thermoType in constant/<fluid>/physicalProperties
      (foamMultiRun's fluid module) must have constant density (rhoConst) and
      constant transport (const): rho, Cp (or Cv), mu and Pr are read from it,
      nu = mu/rho, and rho*Cp and Pr become the COUPLED rhoCp and Pr unless
      COUPLED sets them.  Its pressure is p_rgh in Pa: the solver works on
      p_rgh/rho, with every fixed-value p_rgh patch kept as fixedValue and
      every other non-constraint patch (fixedFluxPressure, ...) as
      zeroGradient, and writes p_rgh and p = p_rgh + rho*(g & C) in Pa.
    - coupledTemperature patches are the region interfaces: this file
      registers a boundary type of that name that holds the interface
      temperature the conjugate solve sets.  Contact resistance
      (thicknessLayers) and radiation (qr, qrNbr) are refused, and so are
      patch-based heat sources (qs, Qs).

SourceFiles
    multiRegionCase.C

\*---------------------------------------------------------------------------*/

#ifndef multiRegionCase_H
#define multiRegionCase_H

#include "fvMesh.H"
#include "volFields.H"
#include "viscosity.H"
#include "fixedValueFvPatchFields.H"

namespace Foam
{

class Time;

//- The case files of a foamMultiRun case, as coupledSimpleFoam uses them
class multiRegionCase
{
public:

    //- True when the case has regionSolvers and was run without -region
    bool active;

    //- The fluid regions, and the one the properties below describe
    wordList fluids;
    word fluid;
    wordList solids;

    //- constant/<fluid>/physicalProperties has a thermoType (foamMultiRun's
    //  fluid module) rather than a viscosityModel
    bool thermoFluid;

    scalar rho;
    scalar Cp;
    scalar mu;
    scalar Pr;

    //- Prt from constant/<fluid>/thermophysicalTransport (RAS/Prt), if set
    bool hasPrt;
    scalar Prt;

    //- The run's start time, where the case's own fields are
    word startName;

    multiRegionCase();

    //- Read regionSolvers and the fluid's physical properties; false if
    //  the case has no regionSolvers
    bool read(const Time& runTime);

    //- Make fluid region name the current one: read its properties
    void selectFluid(const Time& runTime, const word& name);

    //- Add solveEnergy, solidRegions, rhoCp and Pr to the COUPLED
    //  dictionary unless it sets them, and print what was taken from where
    void setDefaults(dictionary& coupledDict) const;

    //- The scheme name for the fluid's div(phi,T): div(phi,T) when the
    //  fvSchemes resolve it, else foamMultiRun's div(phi,h) when present
    static word TdivScheme(const fvMesh& mesh);

    //- Write alphat = rho nut/Prt (kg/m/s) at the current time, so that
    //  foamMultiRun's post-processing (wallHeatFlux) can read the result.
    //  The case's own alphat at the start time gives the patch types when
    //  it has one; otherwise every patch is calculated.
    void writeAlphat(const fvMesh& mesh, const volScalarField& nut) const;
};


//- A constant kinematic viscosity, for a fluid region described by a
//  thermoType (nu = mu/rho)
class constantNuViscosity
:
    public viscosity
{
    const fvMesh& mesh_;
    const dimensionedScalar nu_;

public:

    constantNuViscosity(const fvMesh& mesh, const scalar nu);

    virtual tmp<volScalarField> nu() const;

    virtual tmp<scalarField> nu(const label patchi) const;
};


//- The interface temperature of a conjugate case: a fixed value that
//  conjugateEnergy sets after each solve, read and written as
//  "coupledTemperature" so foamMultiRun's fields run unchanged
class interfaceTemperatureFvPatchScalarField
:
    public fixedValueFvPatchScalarField
{
public:

    TypeName("coupledTemperature");

    interfaceTemperatureFvPatchScalarField
    (
        const fvPatch&,
        const DimensionedField<scalar, fvMesh>&,
        const dictionary&
    );

    interfaceTemperatureFvPatchScalarField
    (
        const interfaceTemperatureFvPatchScalarField&,
        const fvPatch&,
        const DimensionedField<scalar, fvMesh>&,
        const fieldMapper&
    );

    interfaceTemperatureFvPatchScalarField
    (
        const interfaceTemperatureFvPatchScalarField&
    ) = delete;

    interfaceTemperatureFvPatchScalarField
    (
        const interfaceTemperatureFvPatchScalarField&,
        const DimensionedField<scalar, fvMesh>&
    );

    virtual tmp<fvPatchScalarField> clone
    (
        const DimensionedField<scalar, fvMesh>& iF
    ) const
    {
        return tmp<fvPatchScalarField>
        (
            new interfaceTemperatureFvPatchScalarField(*this, iF)
        );
    }

    using fixedValueFvPatchScalarField::operator=;
};

} // End namespace Foam

#endif

// ************************************************************************* //
