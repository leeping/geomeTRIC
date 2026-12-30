#!/usr/bin/env python

import tempfile
import numpy as np
import geometric
import geometric.molecule
from . import addons

localizer = addons.in_folder

Bohr = 0.52917721

def model(coords):
    '''model Hamiltonian = sum_{AB} w_{AB} * (|r_A - r_B| - b_{AB})^2.
    All quantiles are in atomic unit
    '''
    dr = coords[:,None,:] - coords
    dist = np.linalg.norm(dr, axis=2)
    b = np.array([[0. , 1.8, 1.8,],
                  [1.8, 0. , 2.8,],
                  [1.8, 2.8, 0. ,]])
    w = np.array([[0. , 1.0, 1.0,],
                  [1.0, 0. , 0.5,],
                  [1.0, 0.5, 0. ,]])
    e = (w * (dist - b)**2).sum()

    grad = np.einsum('ij,ijx->ix', 2*w*(dist-b)/(dist+1e-60), dr)
    grad-= np.einsum('ij,ijx->jx', 2*w*(dist-b)/(dist+1e-60), dr)
    return e, grad

class CustomEngine(geometric.engine.Engine):
    def __init__(self, molecule):
        super(CustomEngine, self).__init__(molecule)

    def calc_new(self, coords, dirname):
        energy, gradient = model(coords.reshape(-1,3))
        return {'energy': energy, 'gradient': gradient.ravel()}


def test_customengine(localizer):
    molecule = geometric.molecule.Molecule()
    molecule.elem = ['O', 'H', 'H']
    molecule.xyzs = [np.array((( 0. , 0.3, 0),
                               ( 0.9, 0.8, 0),
                               (-0.9, 0.5, 0),
                              ))  # In Angstrom
                    ]
    customengine = CustomEngine(molecule)

    # tmpf = tempfile.mktemp()
    with tempfile.NamedTemporaryFile(mode="w+", delete=False) as tmpf:
        m = geometric.optimize.run_optimizer(customengine=customengine, check=1, input=tmpf.name)

    coords = m.xyzs[-1] / Bohr
    e = model(coords)[0]
    assert e < 1e-8

import pytest

@pytest.mark.parametrize("coordsys", ["tric", "TRIC"])
def test_customengine_irc_single_fragment_uses_dlc(localizer, coordsys):
    """Regression test for issue #256: IRC with a single-fragment custom engine
    should build topology (without overwriting bonds) and select DLC.
    Parametrized over coordsys case to lock down the case-insensitive guard."""
    from unittest.mock import patch
    from geometric.internal import DelocalizedInternalCoordinates

    molecule = geometric.molecule.Molecule()
    molecule.elem = ['O', 'H', 'H']
    molecule.xyzs = [np.array((( 0. , 0.3, 0),
                               ( 0.9, 0.8, 0),
                               (-0.9, 0.5, 0),
                              ))]
    assert not hasattr(molecule, 'topology')

    customengine = CustomEngine(molecule)

    with patch('geometric.optimize.Optimize') as mock_optimize, \
         tempfile.NamedTemporaryFile(mode="w+", delete=False) as tmpf:
        mock_optimize.return_value = None
        geometric.optimize.run_optimizer(
            customengine=customengine,
            input=tmpf.name,
            irc=True,
            maxiter=1,
            coordsys=coordsys,
        )
        mock_optimize.assert_called_once()
        IC = mock_optimize.call_args[0][2]
        assert isinstance(IC, DelocalizedInternalCoordinates)
        assert IC.connect

def test_customengine_irc_two_fragments_preserves_tric(localizer):
    """Two-fragment custom engine with read_bonds=True should keep TRIC and
    not overwrite the explicit bond connectivity.

    The two water molecules are placed close enough (H1a-O2 = 1.04 A) that
    distance-based bond inference with force_bonds=True would merge them into
    one fragment. The explicit bonds define two separate fragments; the fix
    must honour them via force_bonds=False."""
    from unittest.mock import patch
    from geometric.internal import DelocalizedInternalCoordinates

    explicit_bonds = [(0, 1), (0, 2), (3, 4), (3, 5)]

    molecule = geometric.molecule.Molecule()
    molecule.elem = ['O', 'H', 'H', 'O', 'H', 'H']
    molecule.xyzs = [np.array((( 0.0 , 0.0 , 0.0),
                               ( 0.96, 0.0 , 0.0),
                               (-0.24, 0.93, 0.0),
                               ( 2.0 , 0.0 , 0.0),
                               ( 2.96, 0.0 , 0.0),
                               ( 1.76, 0.93, 0.0),
                              ))]
    molecule.Data['bonds'] = list(explicit_bonds)
    molecule.top_settings['read_bonds'] = True

    assert not hasattr(molecule, 'topology')

    customengine = CustomEngine(molecule)
    assert not hasattr(customengine.M, 'topology')

    with patch('geometric.optimize.Optimize') as mock_optimize, \
         tempfile.NamedTemporaryFile(mode="w+", delete=False) as tmpf:
        mock_optimize.return_value = None
        geometric.optimize.run_optimizer(
            customengine=customengine,
            input=tmpf.name,
            irc=True,
            maxiter=1,
        )
        mock_optimize.assert_called_once()
        IC = mock_optimize.call_args[0][2]
        assert isinstance(IC, DelocalizedInternalCoordinates)
        assert not IC.connect
        assert list(customengine.M.bonds) == explicit_bonds


if __name__ == '__main__':
    test_customengine()
