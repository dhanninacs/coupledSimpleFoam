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

\*---------------------------------------------------------------------------*/

#include "gpu_chemistryModel.H"
#include "UniformField.H"
#include "OStringStream.H"
#include "IStringStream.H"
#include "Tuple2.H"
#include "thermodynamicConstants.H"
#include "gpuchem.h"
#include "clockTime.H"

// * * * * * * * * * * * * * * * Local Functions * * * * * * * * * * * * * * //

namespace Foam
{
namespace gpuChemistryDetail
{

// A, beta, Ta of an Arrhenius rate dictionary
inline void arrhenius(const dictionary& d, double* out)
{
    out[0] = d.lookup<scalar>("A");
    out[1] = d.lookup<scalar>("beta");
    out[2] = d.lookup<scalar>("Ta");
}

// The written entries of an object, read back as a dictionary
template<class Type>
dictionary written(const Type& t)
{
    OStringStream os;
    t.write(os);
    IStringStream is(os.str());
    return dictionary(is);
}

bool startsWith(const word& w, const word& prefix, word& rest)
{
    if (w.size() >= prefix.size() && w.substr(0, prefix.size()) == prefix)
    {
        rest = w.substr(prefix.size());
        return true;
    }
    return false;
}

} // End namespace gpuChemistryDetail
} // End namespace Foam


// * * * * * * * * * * * * * Private Member Functions  * * * * * * * * * * * //

template<class ThermoType>
void Foam::chemistryModels::gpu<ThermoType>::upload()
{
    using namespace gpuChemistryDetail;

    const label nSp = this->nSpecie();
    const PtrList<ThermoType>& thermos = this->specieThermos();
    const speciesTable& species = this->thermo().species();

    if (nSp + 1 > 64)
    {
        FatalErrorInFunction
            << "gpu chemistry takes up to 63 species; this mechanism has "
            << nSp << exit(FatalError);
    }

    List<double> W(nSp), nasa(15*nSp, 0.0);
    forAll(thermos, i)
    {
        W[i] = thermos[i].W();
        if (debug) Info<< "gpu: specie " << i << endl;
        const dictionary written_(written(thermos[i]));
        if (debug) Info<< written_ << endl;
        // A specie writes itself as a block under its own name
        const dictionary& d =
            !written_.found("thermodynamics") && written_.isDict(species[i])
          ? written_.subDict(species[i])
          : written_;
        if
        (
            !d.isDict("thermodynamics")
         || !d.subDict("thermodynamics").found("highCpCoeffs")
        )
        {
            FatalErrorInFunction
                << "gpu chemistry needs JANAF thermo; specie " << species[i]
                << " has " << nl << d << exit(FatalError);
        }
        const dictionary& td = d.subDict("thermodynamics");
        const FixedList<scalar, 7> lo(td.lookup("lowCpCoeffs"));
        const FixedList<scalar, 7> hi(td.lookup("highCpCoeffs"));
        nasa[15*i] = td.lookup<scalar>("Tcommon");
        for (label k = 0; k < 7; k++)
        {
            nasa[15*i + 1 + k] = lo[k];
            nasa[15*i + 8 + k] = hi[k];
        }
    }

    const PtrList<Reaction<ThermoType>>& reactions = this->reactions();
    const label nRx = reactions.size();
    List<int> ints(GPUCHEM_RXI*nRx, 0);
    List<double> reals(GPUCHEM_RXD*nRx, 0.0);
    List<double> eff(nSp*nRx, 0.0);

    forAll(reactions, r)
    {
        const Reaction<ThermoType>& R = reactions[r];
        const word type(R.type());
        if (debug) Info<< "gpu: reaction " << r << " " << type << endl;
        const dictionary d(written(R));
        if (debug) Info<< d << endl;
        int* I = &ints[GPUCHEM_RXI*r];
        double* D = &reals[GPUCHEM_RXD*r];

        word rate;
        int rev;
        if (startsWith(type, "irreversible", rate)) rev = 0;
        else if (startsWith(type, "nonEquilibriumReversible", rate)) rev = 2;
        else if (startsWith(type, "reversible", rate)) rev = 1;
        else
        {
            FatalErrorInFunction
                << "gpu chemistry does not take reaction " << r << " ("
                << R.name() << ") of type " << type << exit(FatalError);
            rev = 0;
        }

        // Third-body efficiencies from a dictionary with coeffs or a default
        auto efficiencies = [&](const dictionary& td)
        {
            double* e = &eff[nSp*r];
            if (td.found("coeffs"))
            {
                const List<Tuple2<word, scalar>> coeffs(td.lookup("coeffs"));
                forAll(coeffs, k)
                {
                    e[species[coeffs[k].first()]] = coeffs[k].second();
                }
            }
            else
            {
                const scalar def = td.lookup<scalar>("defaultEfficiency");
                for (label k = 0; k < nSp; k++) e[k] = def;
            }
        };

        int kind = -1;
        if (rate == "Arrhenius")
        {
            kind = 0;
            if (rev == 2)
            {
                arrhenius(d.subDict("forward"), D);
                arrhenius(d.subDict("reverse"), D + 10);
            }
            else
            {
                arrhenius(d, D);
            }
        }
        else if (rate == "ThirdBodyArrhenius" && rev != 2)
        {
            kind = 1;
            arrhenius(d, D);
            efficiencies(d);
        }
        else if
        (
            (rate == "ArrheniusLindemannFallOff" || rate == "ArrheniusTroeFallOff")
         && rev != 2
        )
        {
            kind = rate == "ArrheniusTroeFallOff" ? 3 : 2;
            arrhenius(d.subDict("kInf"), D);
            arrhenius(d.subDict("k0"), D + 3);
            efficiencies(d.subDict("thirdBodyEfficiencies"));
            if (kind == 3)
            {
                const dictionary& F = d.subDict("F");
                D[6] = F.lookup<scalar>("alpha");
                D[7] = F.lookup<scalar>("Tsss");
                D[8] = F.lookup<scalar>("Ts");
                D[9] = F.lookup<scalar>("Tss");
                if (D[9] <= 0)
                {
                    FatalErrorInFunction
                        << "reaction " << R.name() << ": Tss <= 0 is not "
                        << "supported by gpu chemistry" << exit(FatalError);
                }
            }
        }
        if (kind < 0)
        {
            FatalErrorInFunction
                << "gpu chemistry does not take reaction " << r << " ("
                << R.name() << ") of type " << type << nl
                << "    supported: [ir]reversible Arrhenius, ThirdBodyArrhenius,"
                << " ArrheniusLindemannFallOff, ArrheniusTroeFallOff and "
                << "nonEquilibriumReversibleArrhenius" << exit(FatalError);
        }

        const List<specieCoeffs>& lhs = R.lhs();
        const List<specieCoeffs>& rhs = R.rhs();
        if (lhs.size() > GPUCHEM_MAXSIDE || rhs.size() > GPUCHEM_MAXSIDE)
        {
            FatalErrorInFunction
                << "reaction " << R.name() << " has more than "
                << GPUCHEM_MAXSIDE << " species on a side" << exit(FatalError);
        }
        I[0] = kind;
        I[1] = rev;
        I[2] = lhs.size();
        I[3] = rhs.size();
        forAll(lhs, s)
        {
            I[4 + s] = lhs[s].index;
            D[13 + s] = lhs[s].stoichCoeff;
            D[19 + s] = scalar(lhs[s].exponent);
        }
        forAll(rhs, s)
        {
            I[10 + s] = rhs[s].index;
            D[25 + s] = rhs[s].stoichCoeff;
            D[31 + s] = scalar(rhs[s].exponent);
        }
    }

    if (debug) Info<< "gpu: create" << endl;
    handle_ = gpuchem_create
    (
        nSp, nRx, W.begin(), nasa.begin(), ints.begin(), reals.begin(),
        eff.begin(), constant::thermodynamic::pStd
    );
    if (handle_ <= 0)
    {
        FatalErrorInFunction
            << "gpuchem could not take the mechanism: " << gpuchem_error()
            << exit(FatalError);
    }

    Info<< "gpu chemistry: " << nSp << " species and " << nRx
        << " reactions on the GPU (absTol " << absTol_ << ", relTol "
        << relTol_ << ")" << endl;
}


template<class ThermoType>
template<class DeltaTType>
Foam::scalar Foam::chemistryModels::gpu<ThermoType>::solveAll
(
    const DeltaTType& deltaT
)
{
    if (!this->chemistry_)
    {
        return great;
    }

    PtrList<volScalarField::Internal>& RR =
        const_cast<PtrList<volScalarField::Internal>&>(this->RR());

    if (!this->zone_.all())
    {
        forAll(RR, fieldi)
        {
            RR[fieldi] = Zero;
        }
    }

    const volScalarField& rho0vf =
        this->mesh().template lookupObject<volScalarField>
        (
            this->thermo().phasePropertyName("rho")
        ).oldTime();

    const volScalarField& T0vf = this->thermo().T().oldTime();
    const volScalarField& p0vf = this->thermo().p().oldTime();

    this->zone_.regenerate();
    const label nZ = this->zone_.nCells();
    const label nSp = this->nSpecie();

    scalar deltaTMin = great;
    if (nZ == 0)
    {
        return deltaTMin;
    }

    p_.setSize(nZ);
    T_.setSize(nZ);
    dt_.setSize(nZ);
    h_.setSize(nZ);
    Y_.setSize(nZ*nSp);

    for (label zci = 0; zci < nZ; zci++)
    {
        const label celli = this->zone_.celli(zci);
        p_[zci] = p0vf[celli];
        T_[zci] = T0vf[celli];
        dt_[zci] = deltaT[celli];
        h_[zci] = this->deltaTChem_[celli];
        for (label i = 0; i < nSp; i++)
        {
            Y_[zci*nSp + i] = this->Yvf_[i].oldTime()[celli];
        }
    }

    clockTime solveTime;
    const int failed = gpuchem_solve
    (
        handle_, nZ, p_.begin(), T_.begin(), Y_.begin(), dt_.begin(),
        h_.begin(), absTol_, relTol_, maxSteps_, 0
    );
    if (report_)
    {
        Info<< "gpu chemistry: " << nZ << " cells in "
            << solveTime.timeIncrement() << " s" << endl;
    }
    if (failed < 0)
    {
        FatalErrorInFunction
            << "gpuchem failed: " << gpuchem_error() << exit(FatalError);
    }
    if (failed > 0)
    {
        WarningInFunction
            << failed << " cells reached maxSteps (" << maxSteps_
            << ") before the end of the time step" << endl;
    }

    for (label zci = 0; zci < nZ; zci++)
    {
        const label celli = this->zone_.celli(zci);
        const scalar rho0 = rho0vf[celli];
        for (label i = 0; i < nSp; i++)
        {
            RR[i][celli] =
                rho0*(Y_[zci*nSp + i] - this->Yvf_[i].oldTime()[celli])
               /deltaT[celli];
        }
        deltaTMin = min(h_[zci], deltaTMin);
        this->deltaTChem_[celli] = min(h_[zci], this->deltaTChemMax_);
    }

    return deltaTMin;
}


// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * * //

template<class ThermoType>
Foam::chemistryModels::gpu<ThermoType>::gpu
(
    const fluidMulticomponentThermo& thermo
)
:
    Standard<ThermoType>(thermo),
    handle_(0),
    absTol_(this->subDict("ode").template lookup<scalar>("absTol")),
    relTol_(this->subDict("ode").template lookup<scalar>("relTol")),
    maxSteps_
    (
        this->subDict("ode").template lookupOrDefault<label>("maxSteps", 100000)
    ),
    report_(this->template lookupOrDefault<Switch>("gpuReport", false)),
    compare_(this->template lookupOrDefault<word>("gpuCompare", "off"))
{
    if (this->chemistry_)
    {
        upload();
    }
}


// * * * * * * * * * * * * * * * * Destructor  * * * * * * * * * * * * * * * //

template<class ThermoType>
Foam::chemistryModels::gpu<ThermoType>::~gpu()
{
    if (handle_ > 0)
    {
        gpuchem_destroy(handle_);
    }
}


// * * * * * * * * * * * * * * * Member Functions  * * * * * * * * * * * * * //

template<class ThermoType>
Foam::scalar Foam::chemistryModels::gpu<ThermoType>::solve
(
    const scalar deltaT
)
{
    if (compare_ == "off")
    {
        // As the standard model: the time step may not grow by more than 2
        return min(this->solveAll(UniformField<scalar>(deltaT)), 2*deltaT);
    }

    // Diagnosis: the standard model on the same state, then the GPU
    PtrList<volScalarField::Internal>& RR =
        const_cast<PtrList<volScalarField::Internal>&>(this->RR());
    const scalarField dtc0(this->deltaTChem_.primitiveField());
    const scalar rStd = Standard<ThermoType>::solve(deltaT);
    List<scalarField> rrStd(RR.size());
    forAll(RR, i)
    {
        rrStd[i] = RR[i].primitiveField();
    }
    const scalarField dtcStd(this->deltaTChem_.primitiveField());
    this->deltaTChem_.primitiveFieldRef() = dtc0;
    const scalar rGpu =
        min(this->solveAll(UniformField<scalar>(deltaT)), 2*deltaT);

    const PtrList<ThermoType>& thermos = this->specieThermos();
    const volScalarField& T0 = this->thermo().T().oldTime();
    scalar worst = 0, worstQ = 0, sumQs = 0, sumQg = 0;
    label worstCell = -1, worstSp = -1, worstQCell = -1;
    forAll(T0, celli)
    {
        scalar scale = small, qs = 0, qg = 0;
        forAll(RR, i)
        {
            scale = max(scale, mag(rrStd[i][celli]));
            qs -= thermos[i].hf()*rrStd[i][celli];
            qg -= thermos[i].hf()*RR[i][celli];
        }
        sumQs += qs;
        sumQg += qg;
        forAll(RR, i)
        {
            const scalar e = mag(RR[i][celli] - rrStd[i][celli])/scale;
            if (scale > 1e-3 && e > worst)
            {
                worst = e;
                worstCell = celli;
                worstSp = i;
            }
        }
        if (mag(qg - qs) > worstQ)
        {
            worstQ = mag(qg - qs);
            worstQCell = celli;
        }
    }
    Info<< "gpuCompare: max rel RR diff " << worst;
    if (worstCell >= 0)
    {
        Info<< " (" << this->thermo().species()[worstSp] << ", cell "
            << worstCell << ", T " << T0[worstCell] << ")";
    }
    Info<< "; max |dQdot| " << worstQ;
    if (worstQCell >= 0)
    {
        Info<< " (cell " << worstQCell << ", T " << T0[worstQCell] << ")";
    }
    Info<< "; sum Qdot std " << sumQs << " gpu " << sumQg
        << "; dt std " << rStd << " gpu " << rGpu << endl;

    if (compare_ == "std")
    {
        forAll(RR, i)
        {
            RR[i].primitiveFieldRef() = rrStd[i];
        }
        this->deltaTChem_.primitiveFieldRef() = dtcStd;
        return rStd;
    }
    return rGpu;
}


template<class ThermoType>
Foam::scalar Foam::chemistryModels::gpu<ThermoType>::solve
(
    const scalarField& deltaT
)
{
    return this->solveAll(deltaT);
}


// ************************************************************************* //
