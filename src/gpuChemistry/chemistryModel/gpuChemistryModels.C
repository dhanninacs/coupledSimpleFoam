/*---------------------------------------------------------------------------*\
  =========                 |
  \      /  F ield         | coupledSimpleFoam: GPU chemistry for OpenFOAM 14
   \    /   O peration     |
    \  /    A nd           |
     \/     M anipulation  |
-------------------------------------------------------------------------------
License
    This file is part of coupledSimpleFoam, built against OpenFOAM.

    It is free software: you can redistribute it and/or modify it under the
    terms of the GNU General Public License as published by the Free Software
    Foundation, either version 3 of the License, or (at your option) any later
    version. See <http://www.gnu.org/licenses/>.

\*---------------------------------------------------------------------------*/

#include "gpu_chemistryModel.H"
#include "makeChemistryModel.H"
#include "forGases.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{
    forCoeffGases(makeChemistryModels, gpu);
}

// ************************************************************************* //
