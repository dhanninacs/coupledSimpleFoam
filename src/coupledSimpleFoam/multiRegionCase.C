/*---------------------------------------------------------------------------*\
  coupledSimpleFoam - Copyright (C) 2026 dhanninacs - GPL-3.0-or-later
\*---------------------------------------------------------------------------*/

#include "multiRegionCase.H"
#include "Time.H"
#include "IOdictionary.H"
#include "addToRunTimeSelectionTable.H"

// * * * * * * * * * * * * * * * * multiRegionCase  * * * * * * * * * * * * //

Foam::multiRegionCase::multiRegionCase()
:
    active(false),
    thermoFluid(false),
    rho(1),
    Cp(1),
    mu(0),
    Pr(0.71),
    hasPrt(false),
    Prt(0.85)
{}


bool Foam::multiRegionCase::read(const Time& runTime)
{
    startName = runTime.name();
    if (!runTime.controlDict().found("regionSolvers"))
    {
        return false;
    }
    const dictionary& rs = runTime.controlDict().subDict("regionSolvers");

    DynamicList<word> fluids;
    DynamicList<word> solidList;
    forAllConstIter(dictionary, rs, iter)
    {
        const word module(iter().stream());
        if (module == "fluid" || module == "incompressibleFluid")
        {
            fluids.append(iter().keyword());
        }
        else if (module == "solid")
        {
            solidList.append(iter().keyword());
        }
        else
        {
            FatalErrorInFunction
                << "regionSolvers: region " << iter().keyword()
                << " uses the solver module " << module << "; coupledSimpleFoam"
                << " runs fluid (fluid or incompressibleFluid) and solid"
                << " regions" << exit(FatalError);
        }
    }
    if (fluids.empty())
    {
        FatalErrorInFunction
            << "regionSolvers names no fluid region" << exit(FatalError);
    }
    this->fluids = fluids;
    solids = solidList;
    active = true;

    Info<< "foamMultiRun case layout: fluid regions " << this->fluids
        << ", solid regions " << solids << endl;
    selectFluid(runTime, this->fluids[0]);
    Info<< endl;

    return true;
}


void Foam::multiRegionCase::selectFluid(const Time& runTime, const word& name)
{
    fluid = name;
    thermoFluid = false;
    hasPrt = false;

    const IOdictionary props
    (
        IOobject
        (
            "physicalProperties",
            runTime.constant(),
            fluid,
            runTime,
            IOobject::MUST_READ,
            IOobject::NO_WRITE,
            false
        )
    );

    if (props.found("thermoType"))
    {
        const dictionary& tt = props.subDict("thermoType");
        const word eos(tt.lookup("equationOfState"));
        const word transport(tt.lookup("transport"));
        if (eos != "rhoConst" || transport != "const")
        {
            FatalIOErrorInFunction(props)
                << "the fluid region " << fluid << " has equationOfState "
                << eos << " and transport " << transport << "; coupledSimpleFoam"
                << " is incompressible with constant properties and needs"
                << " rhoConst and const" << exit(FatalIOError);
        }
        const dictionary& mix = props.subDict("mixture");
        rho = mix.subDict("equationOfState").lookup<scalar>("rho");
        const dictionary& th = mix.subDict("thermodynamics");
        Cp = th.found("Cp") ? th.lookup<scalar>("Cp") : th.lookup<scalar>("Cv");
        mu = mix.subDict("transport").lookup<scalar>("mu");
        Pr = mix.subDict("transport").lookup<scalar>("Pr");
        thermoFluid = true;
    }

    // Prt of the eddyDiffusivity model, when the case sets it
    const IOobject ttIO
    (
        "thermophysicalTransport",
        runTime.constant(),
        fluid,
        runTime,
        IOobject::READ_IF_PRESENT,
        IOobject::NO_WRITE,
        false
    );
    const IOdictionary tt(ttIO);
    if (tt.found("RAS") && tt.subDict("RAS").found("Prt"))
    {
        Prt = tt.subDict("RAS").lookup<scalar>("Prt");
        hasPrt = true;
    }

    if (thermoFluid)
    {
        Info<< "    " << fluid << ": rho " << rho << ", Cp " << Cp << ", mu "
            << mu << ", Pr " << Pr << " (nu = mu/rho = " << mu/rho << ")";
        if (hasPrt) Info<< ", Prt " << Prt;
        Info<< endl;
    }
}


void Foam::multiRegionCase::setDefaults(dictionary& coupledDict) const
{
    if (!active)
    {
        return;
    }
    DynamicList<word> chosen;
    if (!coupledDict.found("solveEnergy"))
    {
        coupledDict.add("solveEnergy", Switch(true));
        chosen.append("solveEnergy yes");
    }
    if (solids.size() && !coupledDict.found("solidRegions"))
    {
        coupledDict.add("solidRegions", solids);
        chosen.append("solidRegions (from regionSolvers)");
    }
    if (thermoFluid && !coupledDict.found("rhoCp"))
    {
        coupledDict.add("rhoCp", rho*Cp);
        chosen.append("rhoCp " + Foam::name(rho*Cp));
    }
    if (thermoFluid && !coupledDict.found("Pr"))
    {
        coupledDict.add("Pr", Pr);
        chosen.append("Pr " + Foam::name(Pr));
    }
    if (hasPrt && !coupledDict.found("Prt"))
    {
        coupledDict.add("Prt", Prt);
        chosen.append("Prt " + Foam::name(Prt));
    }
    if (chosen.size())
    {
        Info<< "COUPLED entries from the foamMultiRun case:";
        forAll(chosen, i) { Info<< " " << chosen[i] << ";"; }
        Info<< nl << endl;
    }
}


Foam::word Foam::multiRegionCase::TdivScheme(const fvMesh& mesh)
{
    const dictionary& schemes = mesh.schemes();
    if (!schemes.found("divSchemes"))
    {
        return "div(phi,T)";
    }
    const dictionary& div = schemes.subDict("divSchemes");
    const bool defaultNone =
        !div.found("default") || word(div.lookup("default")) == "none";
    if (div.found("div(phi,T)") || !defaultNone || !div.found("div(phi,h)"))
    {
        return "div(phi,T)";
    }
    return "div(phi,h)";
}


// * * * * * * * * * * * * * * constantNuViscosity  * * * * * * * * * * * * //

Foam::constantNuViscosity::constantNuViscosity
(
    const fvMesh& mesh,
    const scalar nu
)
:
    mesh_(mesh),
    nu_("nu", dimKinematicViscosity, nu)
{}


Foam::tmp<Foam::volScalarField> Foam::constantNuViscosity::nu() const
{
    return volScalarField::New("nu", mesh_, nu_);
}


Foam::tmp<Foam::scalarField>
Foam::constantNuViscosity::nu(const label patchi) const
{
    return tmp<scalarField>
    (
        new scalarField(mesh_.boundary()[patchi].size(), nu_.value())
    );
}


// * * * * * * * * * *  interfaceTemperatureFvPatchScalarField  * * * * * * //

Foam::interfaceTemperatureFvPatchScalarField::
interfaceTemperatureFvPatchScalarField
(
    const fvPatch& p,
    const DimensionedField<scalar, fvMesh>& iF,
    const dictionary& dict
)
:
    fixedValueFvPatchScalarField(p, iF, dict)
{
    const char* unsupported[] =
        {"thicknessLayers", "kappaLayers", "qs", "Qs", "h"};
    for (const char* key : unsupported)
    {
        if (dict.found(key))
        {
            FatalIOErrorInFunction(dict)
                << "coupledTemperature on patch " << p.name() << ": " << key
                << " (contact resistance or a patch heat source) is not"
                << " supported by coupledSimpleFoam's conjugate solve"
                << exit(FatalIOError);
        }
    }
    for (const char* key : {"qr", "qrNbr"})
    {
        if (dict.lookupOrDefault<word>(key, "none") != "none")
        {
            FatalIOErrorInFunction(dict)
                << "coupledTemperature on patch " << p.name() << ": " << key
                << " (radiation) is not supported by coupledSimpleFoam's"
                << " conjugate solve" << exit(FatalIOError);
        }
    }
}


Foam::interfaceTemperatureFvPatchScalarField::
interfaceTemperatureFvPatchScalarField
(
    const interfaceTemperatureFvPatchScalarField& ptf,
    const fvPatch& p,
    const DimensionedField<scalar, fvMesh>& iF,
    const fieldMapper& mapper
)
:
    fixedValueFvPatchScalarField(ptf, p, iF, mapper)
{}


Foam::interfaceTemperatureFvPatchScalarField::
interfaceTemperatureFvPatchScalarField
(
    const interfaceTemperatureFvPatchScalarField& ptf,
    const DimensionedField<scalar, fvMesh>& iF
)
:
    fixedValueFvPatchScalarField(ptf, iF)
{}


namespace Foam
{
    makePatchTypeField
    (
        fvPatchScalarField,
        interfaceTemperatureFvPatchScalarField
    );
}

// ************************************************************************* //


void Foam::multiRegionCase::writeAlphat
(
    const fvMesh& mesh,
    const volScalarField& nut
) const
{
    const scalar prt = hasPrt ? Prt : 0.85;
    const dimensionSet dimAlphat(1, -1, -1, 0, 0);
    IOobject startIo
    (
        "alphat", startName, mesh, IOobject::MUST_READ, IOobject::NO_WRITE, false
    );
    const IOobject io
    (
        "alphat", mesh.time().name(), mesh, IOobject::NO_READ, IOobject::NO_WRITE, false
    );
    autoPtr<volScalarField> alphat;
    if (startIo.headerOk())
    {
        const volScalarField start(startIo, mesh);
        alphat.reset(new volScalarField(io, start));
    }
    else
    {
        alphat.reset(new volScalarField(io, mesh, dimensionedScalar(dimAlphat, 0)));
    }
    alphat->primitiveFieldRef() = rho*nut.primitiveField()/prt;
    forAll(alphat->boundaryField(), patchi)
    {
        alphat->boundaryFieldRef()[patchi] == rho*nut.boundaryField()[patchi]/prt;
    }
    alphat->write();
}
