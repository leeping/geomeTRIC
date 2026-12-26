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


def saddle_model(coords):
    '''3-atom potential with harmonic bonds (0-1, 0-2) and a double-well along 1-2.'''
    dr = coords[:, None, :] - coords
    dist = np.linalg.norm(dr, axis=2)
    b01 = 2.6
    d12_ts = 3.4
    d12_well = 1.5

    e = (dist[0, 1] - b01)**2 + (dist[0, 2] - b01)**2
    u = dist[1, 2] - d12_ts
    e += 0.02 * (u**2 - d12_well**2)**2

    dE_dd = np.zeros_like(dist)
    dE_dd[0, 1] = dE_dd[1, 0] = 2.0 * (dist[0, 1] - b01)
    dE_dd[0, 2] = dE_dd[2, 0] = 2.0 * (dist[0, 2] - b01)
    dE_dd[1, 2] = dE_dd[2, 1] = 0.08 * u * (u**2 - d12_well**2)

    grad = np.einsum('ij,ijx->ix', dE_dd / (dist + 1e-60), dr)
    return e, grad


class SaddleCustomEngine(geometric.engine.Engine):
    def __init__(self, molecule):
        super(SaddleCustomEngine, self).__init__(molecule)

    def calc_new(self, coords, dirname):
        energy, gradient = saddle_model(coords.reshape(-1, 3))
        return {'energy': energy, 'gradient': gradient.ravel()}


def test_customengine_irc_single_molecule(tmp_path, monkeypatch):
    molecule = geometric.molecule.Molecule()
    molecule.elem = ['C', 'O', 'O']
    # Exact saddle geometry in Bohr: d(0,1)=d(0,2)=2.6, d(1,2)=3.4
    half_x = 1.7
    y = np.sqrt(2.6**2 - half_x**2)
    molecule.xyzs = [np.array(((0.0, 0.0, 0.0),
                               (half_x, y, 0.0),
                               (-half_x, y, 0.0))) * Bohr]
    customengine = SaddleCustomEngine(molecule)
    assert 'molecules' not in customengine.M.Data

    captured = {}
    orig_optimize = geometric.optimize.Optimize
    def spy_optimize(coords, M, IC, engine, dirname, params, print_info=True):
        captured['IC'] = IC
        return orig_optimize(coords, M, IC, engine, dirname, params, print_info=print_info)

    monkeypatch.setattr(geometric.optimize, 'Optimize', spy_optimize)
    m = geometric.optimize.run_optimizer(
        customengine=customengine,
        irc=True,
        irc_direction='forward',
        coordsys='TRIC',
        maxiter=50,
        prefix=str(tmp_path / 'irc_single'),
    )

    assert len(captured['IC'].frags) == 1
    assert captured['IC'].Prims.connect is True
    assert len(m) >= 2
    assert m.qm_energies[-1] < 1e-4
    assert m.qm_energies[-1] < m.qm_energies[0]


def test_customengine_irc_multimolecule_keeps_tric(tmp_path, monkeypatch):
    molecule = geometric.molecule.Molecule()
    molecule.elem = ['H', 'H', 'H', 'H']
    molecule.xyzs = [np.array(((0.0, 0.0, 0.0),
                               (0.74, 0.0, 0.0),
                               (10.0, 0.0, 0.0),
                               (10.74, 0.0, 0.0)))]
    customengine = CustomEngine(molecule)
    assert 'molecules' not in customengine.M.Data

    captured = {}
    def fake_optimize(coords, M, IC, engine, dirname, params, print_info=True):
        captured['IC'] = IC
        return M

    monkeypatch.setattr(geometric.optimize, 'Optimize', fake_optimize)
    geometric.optimize.run_optimizer(
        customengine=customengine,
        irc=True,
        irc_direction='forward',
        coordsys='TRIC',
        prefix=str(tmp_path / 'irc_multi'),
    )

    assert len(captured['IC'].frags) == 2
    assert captured['IC'].Prims.connect is False


def test_customengine_irc_respects_read_bonds(tmp_path, monkeypatch):
    molecule = geometric.molecule.Molecule()
    molecule.elem = ['H', 'H', 'H', 'H']
    # Placed close enough that distance-based bonding would merge into 1 fragment
    molecule.xyzs = [np.array(((0.0, 0.0, 0.0),
                               (0.74, 0.0, 0.0),
                               (1.30, 0.0, 0.0),
                               (2.04, 0.0, 0.0)))]
    molecule.bonds = [(0, 1), (2, 3)]
    molecule.top_settings['read_bonds'] = True
    customengine = CustomEngine(molecule)
    assert 'molecules' not in customengine.M.Data

    captured = {}
    def fake_optimize(coords, M, IC, engine, dirname, params, print_info=True):
        captured['IC'] = IC
        return M

    monkeypatch.setattr(geometric.optimize, 'Optimize', fake_optimize)
    geometric.optimize.run_optimizer(
        customengine=customengine,
        irc=True,
        irc_direction='forward',
        prefix=str(tmp_path / 'irc_read_bonds'),
    )

    assert len(captured['IC'].frags) == 2
    assert captured['IC'].Prims.connect is False


def test_customengine_irc_uses_ic_fragments(tmp_path, monkeypatch):
    # Case 1: connected atoms split into 2 fragments via resid stay TRIC (preserving rigid=True)
    mol_resid = geometric.molecule.Molecule()
    mol_resid.elem = ['H', 'H', 'H', 'H']
    mol_resid.xyzs = [np.array(((0.0, 0.0, 0.0),
                                (0.74, 0.0, 0.0),
                                (1.30, 0.0, 0.0),
                                (2.04, 0.0, 0.0)))]
    mol_resid.resid = [0, 0, 1, 1]
    eng_resid = CustomEngine(mol_resid)
    assert 'molecules' not in eng_resid.M.Data

    captured = {}
    def fake_optimize(coords, M, IC, engine, dirname, params, print_info=True):
        captured['IC'] = IC
        return M

    monkeypatch.setattr(geometric.optimize, 'Optimize', fake_optimize)
    geometric.optimize.run_optimizer(
        customengine=eng_resid,
        irc=True,
        irc_direction='forward',
        coordsys='TRIC',
        rigid=True,
        prefix=str(tmp_path / 'irc_resid'),
    )
    assert len(captured['IC'].frags) == 2
    assert captured['IC'].Prims.connect is False

    # Case 2: isolated atoms merged by connect_isolated switch to DLC
    mol_iso = geometric.molecule.Molecule()
    mol_iso.elem = ['O', 'H']
    mol_iso.xyzs = [np.array(((0.0, 0.0, 0.0),
                              (0.95, 0.0, 0.0)))]
    mol_iso.bonds = []
    mol_iso.top_settings['read_bonds'] = True
    eng_iso = CustomEngine(mol_iso)
    assert 'molecules' not in eng_iso.M.Data

    captured.clear()
    geometric.optimize.run_optimizer(
        customengine=eng_iso,
        irc=True,
        irc_direction='forward',
        prefix=str(tmp_path / 'irc_iso'),
    )
    assert len(captured['IC'].frags) == 1
    assert captured['IC'].Prims.connect is True

    # Case 3: single-fragment rigid x-axis diatomic switches to DLC before building TRIC basis
    mol_h2 = geometric.molecule.Molecule()
    mol_h2.elem = ['H', 'H']
    mol_h2.xyzs = [np.array(((0.0, 0.0, 0.0), (0.74, 0.0, 0.0)))]
    eng_h2 = CustomEngine(mol_h2)
    try:
        geometric.optimize.run_optimizer(
            customengine=eng_h2,
            irc=True,
            irc_direction='forward',
            rigid=True,
            prefix=str(tmp_path / 'irc_rigid_h2'),
        )
    except RuntimeError as exc:
        assert 'non-TRIC' in str(exc)
    else:
        raise AssertionError('Expected RuntimeError for rigid single-fragment IRC')


if __name__ == '__main__':
    test_customengine()
