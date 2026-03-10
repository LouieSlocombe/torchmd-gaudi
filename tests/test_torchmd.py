import os
from glob import glob

import numpy as np
import parmed
import torch
from moleculekit.molecule import Molecule
from torchmd.forcefields.forcefield import ForceField
from torchmd.forces import Forces
from torchmd.parameters import Parameters
from torchmd.systems import System
from torchmd.integrator import Integrator
import matplotlib.pyplot as plt


def test_torchmd():
    folder = "tests/data/prod_alanine_dipeptide_amber"

    terms = [
        "bonds",
        "angles",
        "dihedrals",
        "impropers",
        "1-4",
        "electrostatics",
        "lj",
    ]

    mol = Molecule(glob(os.path.join(folder, "*.prmtop"))[0])
    mol.read(glob(os.path.join(folder, "*.coor"))[0])
    mol.read(glob(os.path.join(folder, "*.xsc"))[0])
    struct = parmed.load_file(glob(os.path.join(folder, "*.prmtop"))[0])

    rfa = False
    cutoff = None
    switch_dist = None
    if not np.all(mol.box == 0):
        cutoff = 9
        switch_dist = 7.5
        rfa = True

    precision = torch.double
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    prm = parmed.amber.AmberParameterSet().from_structure(struct)
    ff = ForceField.create(mol, prm)
    parameters = Parameters(ff, mol, precision=precision, device=device)

    system = System(mol.numAtoms, 1, precision, device)
    system.set_positions(mol.coords)
    system.set_box(mol.box)

    forces = Forces(
        parameters,
        terms=terms,
        cutoff=cutoff,
        switch_dist=switch_dist,
        rfa=rfa,
    )
    energies = forces.compute(system.pos, system.box, system.forces)
    assert np.allclose(energies, -2190.6231385986953, atol=1e-2)

    temperature = 300  # K
    gamma = 0.1 # 1/ps
    timestep = 1.0  # fs

    integrator = Integrator(system, forces, timestep, device, gamma=gamma, T=temperature)

    steps = 1_000
    output_period = 10

    traj = []
    iterator = range(1, int(steps / output_period) + 1)
    time = [i * output_period * timestep for i in iterator]
    e_total_list = []
    temperature_list = []

    for _ in iterator:
        Ekin, Epot, T = integrator.step(niter=output_period)
        currpos = system.pos.detach().cpu().numpy().copy()
        traj.append(currpos)
        etot = Ekin + Epot
        e_total_list.append(etot.item())
        temperature_list.append(T.item())

    plt.plot(time, e_total_list)
    plt.xlabel("Time (fs)")
    plt.ylabel("Total Energy (kcal/mol)")
    plt.show()

    plt.plot(time, temperature_list)
    plt.xlabel("Time (fs)")
    plt.ylabel("Temperature (K)")
    plt.show()
