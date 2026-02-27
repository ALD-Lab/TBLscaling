from abc import ABC, abstractmethod
import numpy as np

import h5py
from typing import cast

from IT_PI import IT_PI_parallel, IT_PI
import random

from numpy.linalg import matrix_rank


class flowclass(ABC):
    @abstractmethod
    def _getVarsFromCase(self, cc) -> tuple[np.ndarray, np.ndarray]:
        pass


class pgdata:

    _variables_all = ['Ue', 'delta', 'd1', 'd2',
                      'nu', 'dPe', 'M', 'dPw']   # Variable names

    # NOTE: dP is the specific pressure gradient (1/rho dpdx )
    # L   1  1  1  1  1  2  1  3  1
    # M   0  0  0  0  0  0  0  0  0
    # T  -1  0  0  0  0 -1 -2 -2 -2
    # Dimension matrix
    _D_in = np.matrix('1 1 1 1 2 1 3 1; -1 0 0 0 -1 -2 -2 -2')

    def __init__(self) -> None:
        self._lvars = len(self._variables_all)
        self._X = np.zeros((0, self._lvars))
        self._Y = np.zeros((0, 1))

        self.TotalCases = set()

    def appenddata(self, flowtype: flowclass, cases: list | tuple):

        new_cases = []
        for cc in cases:
            if cc not in self.TotalCases:
                new_cases.append(cc)

        for cc in new_cases:
            X, Y = flowtype._getVarsFromCase(cc)

            self._X = np.vstack([self._X, X])
            self._Y = np.vstack([self._Y, Y])
            self.TotalCases.add(cc)  # add the case once it is loaded

    def getdata(self, vars: list):
        ii = [self._variables_all.index(x) for x in vars]
        return self._X[:, ii], self._Y, self._D_in[:, ii]

    def gettraindata(self, vars: list, Ntrain: int = 2000):
        X, Y, D_in = self.getdata(vars)
        rind = random.sample(range(X.shape[0]), Ntrain)

        num_basis = D_in.shape[1] - matrix_rank(D_in)
        basis_matrices = IT_PI.calc_basis(D_in, num_basis)

        return X[rind], Y[rind], basis_matrices

    def getvaliddata(self, vars: list, Ntrain: int = 2000):
        X, Y, _ = self.getdata(vars)
        rind = random.sample(range(X.shape[0]), Ntrain)

        return X[rind], Y[rind]


class tauRamp(flowclass):

    cases = [(re, alp) for alp in [-4, -3, -2, -1, 5, 10, 15, 20]
             for re in (300, 670)]

    def __init__(self):
        self.f5 = h5py.File('./BLramp.h5', 'r')
        self.name = lambda nn: f'Re{nn[0]}_alp{nn[1]}'

    def _grp(self, key: str) -> h5py.Group:
        return cast(h5py.Group, self.f5[key])

    def _scalar(self, grp: h5py.Group, key: str) -> float:
        return float(cast(h5py.Dataset, grp[key])[()])

    def _ds(self, grp: h5py.Group, key: str) -> np.ndarray:
        return cast(h5py.Dataset, grp[key])[:]

    def _getVarsFromCase(self, cc) -> tuple[np.ndarray, np.ndarray]:

        dat = self._grp(self.name(cc))
        ue = self._ds(dat, 'Ue')
        X = np.vstack([ue := self._ds(dat, 'Ue'),
                       self._ds(dat, 'delta'),
                       self._ds(dat, 'd1'),
                       self._ds(dat, 'd2'),
                       np.full_like(ue, self._scalar(dat, 'nu')),
                       self._ds(dat, 'dPe'),
                       self._ds(dat, 'M'),
                       self._ds(dat, 'dPw')]).T

        return X, self._ds(dat, 'tauw').reshape(-1, 1)


class tauSB(tauRamp):

    cases = ((0.28, 65), (0.30, 65), (0.40, 45))

    def __init__(self):
        self.f5 = h5py.File('./BLsb.h5', 'r')
        self.name = lambda nn: f"v{nn[0]:.2f}_s{nn[1]:.1f}"
        pass


class tauColeman(flowclass):

    cases = ('18B', '18C', '21E')

    def __init__(self, delta_method: str = 'U'):
        self.delta_method = delta_method
        pass

    def _getVarsFromCase(self, cc) -> tuple[np.ndarray, np.ndarray]:

        ss = ColemanStats(cc)
        ss.init_compute_deltas(self.delta_method)
        ss.default_compute_d99_d1_d2()
        ss.compute_tauw()  # this is actually 2tau!!!

        X = np.vstack([ss.Ue, ss.delta, ss.d1, ss.d2,
                       np.full_like(ss.Ue, ss.nu),
                       compute_derivative(ss.x, ss.Pe), ss.M,
                       compute_derivative(ss.x, ss.Pm[0])]).T

        return X, ss.tauw.reshape(-1, 1)


class tauBobke(flowclass):

    cases = ('b1n', 'b2n', 'm13n', 'm16n', 'm18n')

    def __init__(self, delta_method: str = 'U'):
        self.delta_method = delta_method
        pass

    def _getVarsFromCase(self, cc) -> tuple[np.ndarray, np.ndarray]:

        ss = BobkeStats(cc)
        ss.init_compute_deltas(self.delta_method)
        ss.default_compute_d99_d1_d2()
        ss.compute_tauw()  # this is actually 2tau!!!

        X = np.vstack([ss.Ue, ss.delta, ss.d1, ss.d2, ss.nu,
                       compute_derivative(ss.x, ss.Pe), ss.M,
                       compute_derivative(ss.x, ss.Pm[0])]).T

        return X, ss.tauw.reshape(-1, 1)


if __name__ == "__main__":

    mypg = pgdata()
    mypg.appenddata(tauRamp(), tauRamp.cases)
    mypg.appenddata(tauSB(), tauSB.cases)

    Vars = ['Ue', 'd1', 'd2', 'nu', 'dPe']

    X, Y, basis_matrices = mypg.gettraindata(Vars, Ntrain=5_000)
    Y_Ue = Y[:, [0]] / X[:, [0]]**2

    results = IT_PI_parallel.main(
        X,
        Y_Ue,
        basis_matrices,
        num_input=(nin:=2),
        estimator="kraskov",
        estimator_params={"k": 5},
        optimize_output=False,
        n_jobs=10,                  # How many cpus to use
    )

    inc = results['input_coef']
    inc /= np.abs(inc).max(1)[:,None]

    round_inc = np.round( inc , 1 )
    print( 4*"\n", 80*"=", "\n  Approximated exponents for the variables:")
    print( "    ", Vars)
    for k in range(nin): print("    ", round_inc[k] )
