"""
A set of tests for energy minimization
"""

import copy
import numpy as np
import json, os, shutil
from . import addons
import geometric
import pytest
import itertools
import time
import subprocess

localizer = addons.in_folder
datad = addons.datad
exampled = addons.exampled

@pytest.mark.parametrize('criterion', [None, 'qccnv', 'molcnv', 'grms', 'gmax', 'cmax'])
def test_constrained_cartesian_fallback(tmp_path, monkeypatch, caplog, criterion):
    """Recover an already converged starting geometry after two failed inverse iterations."""
    molecule = geometric.molecule.Molecule()
    molecule.elem = ['O', 'H', 'H'] * 2
    molecule.xyzs = [np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0],
                              [3.0, 0.0, 0.0], [3.96, 0.0, 0.0], [2.76, 0.93, 0.0]])]
    coords = molecule.xyzs[0].flatten() * geometric.nifty.ang2bohr
    bond = geometric.internal.Distance(0, 1)
    target = bond.value(coords) + (0.05 if criterion == 'cmax' else 0.0)
    IC = geometric.internal.DelocalizedInternalCoordinates(molecule, build=True, constraints=[bond], cvals=[target])

    # Add a large gradient along the frozen bond and match the reported projected norms.
    gradient = 0.01 * bond.derivative(coords).flatten()
    gradient[2] = 2.03e-4
    gradient[5] = np.sqrt(6 * (9.32e-5)**2 - gradient[2]**2)
    engine = geometric.engine.Blank(molecule)
    monkeypatch.setattr(engine, 'calc_new', lambda *args: {'energy': 0.0, 'gradient': gradient})

    def failed_inverse(self, xyz, dQ, verbose=False):
        self.bork = True
        displaced = xyz.copy()
        displaced[2] += 1.0
        return displaced

    monkeypatch.setattr(type(IC), 'newCartesian', failed_inverse)
    overrides = {
        'grms': {'convergence_grms': 9e-5},
        'gmax': {'convergence_gmax': 2e-4},
        'qccnv': {'qccnv': True, 'convergence_gmax': 2e-4},
        'molcnv': {'molcnv': True, 'convergence_grms': 9e-5},
    }
    xyzout = tmp_path / 'optim.xyz'
    hessout = tmp_path / 'hessian.txt'
    params = geometric.optimize.OptParams(xyzout=str(xyzout), write_cart_hess=str(hessout), **overrides.get(criterion, {}))
    optimizer = geometric.optimize.Optimizer(coords, molecule, IC, engine, str(tmp_path), params, print_info=False)
    caplog.set_level('INFO', logger=geometric.optimize.logger.name)

    if criterion in (None, 'qccnv', 'molcnv'):
        progress = optimizer.optimizeGeometry()
        assert optimizer.state == geometric.optimize.OPT_STATE.CONVERGED
        assert optimizer.Iteration == 0
        assert len(progress) == 1
        np.testing.assert_allclose(progress.xyzs[0], molecule.xyzs[0])
        assert len(geometric.molecule.Molecule(str(xyzout))) == 1
        assert np.loadtxt(hessout).shape == (coords.size, coords.size)
    else:
        with pytest.raises(ValueError, match='Cannot continue a constrained optimization'):
            optimizer.optimizeGeometry()
    assert optimizer.calcGradNorm() == pytest.approx((9.32e-5, 2.03e-4))
    assert caplog.text.count('Inverse iteration for Cartesians failed') == 2

@addons.using_psi4
def test_hcccn_minimize_psi4(localizer):
    """
    Optimize a linear HCCCN molecule
    """
    shutil.copy2(os.path.join(datad, 'hcccn.psi4in'), os.path.join(os.getcwd(), 'hcccn.psi4in'))
    progress = geometric.optimize.run_optimizer(engine='psi4', input='hcccn.psi4in', converge=['gmax', '1.0e-5'], 
                                                nt=4, reset=False, trust=0.1, tmax=0.3)
    e_ref = -167.6136203991
    assert progress.qm_energies[-1] < (e_ref + 1e-5)
    # Check that the optimization converged in less than 10 steps
    assert len(progress) < 10

@addons.using_quick
def test_water2_minimize_quick(localizer):
    """
    Optimize a water dimer 
    """
    shutil.copy2(os.path.join(exampled, "1-simple-examples","water2_quick","Water2.qkin"), os.path.join(os.getcwd(), "Water2.qkin"))
    progress = geometric.optimize.run_optimizer(engine='quick', input='Water2.qkin', converge=['gmax', '1.0e-5'],
                                                nt=4, reset=False, trust=0.1, tmax=0.3)
    e_ref = -149.9412443430
    assert progress.qm_energies[-1] < (e_ref + 1e-5)
    # Check that the optimization converged in less than 25 steps (took 20 steps in LPW's local test.)
    assert len(progress) < 25

@addons.using_quick
def test_water2_minimize_quick_converge_maxiter(localizer):
    """
    Optimize a water dimer, but "converge" when maximum number of iterations (5) is reached.
    """
    shutil.copy2(os.path.join(exampled, "1-simple-examples","water2_quick","Water2.qkin"), os.path.join(os.getcwd(), "Water2.qkin"))
    progress = geometric.optimize.run_optimizer(engine='quick', input='Water2.qkin', converge=['gmax', '1.0e-5', 'maxiter'],
                                                nt=4, reset=False, trust=0.1, tmax=0.3, maxiter=5)
    assert len(progress) == 6
    # e_ref = -149.9412443430
    # assert progress.qm_energies[-1] < (e_ref + 1e-5)
    # # Check that the optimization converged in less than 25 steps (took 20 steps in LPW's local test.)
    # assert len(progress) < 25
