from ITPI_tau import *


class pgdataU_stations(pgdata):

    _variables_all = ['y', 'Ue', 'delta', 'd1', 'd2',
                      'nu', 'dPe', 'tauw', 'M']

    # NOTE: dP is the specific pressure gradient (1/rho dpdx) and tau is
    # tau/rho
    # L  1  1  1  1  1  1  2  1  2  3
    # M  0  0  1  0  0  0  0  0  0  0
    # T  0 -1  1  0  0  0 -1 -2 -2 -2
    _D_in = np.matrix('1  1  1  1  1  2  1 2 3; 0 -1  0  0  0 -1 -2 -2 -2')

    def __init__(self) -> None:
        super().__init__()
        # Extra array to track which x-station each row belongs to.
        # Each station gets a unique integer ID across all appended datasets.
        self._station_idx = np.zeros(0, dtype=int)
        self._next_station_id = 0

    def appenddata(self, flowtype: flowclass, cases: list | tuple):
        """Override to also populate _station_idx alongside _X / _Y."""

        new_cases = []
        for cc in cases:
            if cc not in self.TotalCases:
                new_cases.append(cc)

        for cc in new_cases:
            X, Y, station_ids = flowtype._getVarsFromCase(cc)

            # Offset station IDs so they are globally unique
            station_ids = station_ids + self._next_station_id
            self._next_station_id = int(station_ids.max()) + 1

            self._X = np.vstack([self._X, X])
            self._Y = np.vstack([self._Y, Y])
            self._station_idx = np.concatenate(
                [self._station_idx, station_ids])
            self.TotalCases.add(cc)

    def gettraindata_by_stations(self, vars: list, Nstations: int = 500):
        """
        Sample *Nstations* x-stations at random and return ALL wall-normal
        points that belong to each selected station.

        Returns
        -------
        X, Y : arrays of shape (N_points, n_vars) and (N_points, 1)
        basis_matrices : list of basis matrices for dimensional analysis
        """
        X_all, Y_all, D_in = self.getdata(vars)

        all_station_ids = np.unique(self._station_idx)
        n_available = len(all_station_ids)

        if Nstations > n_available:
            raise ValueError(
                f"Requested {Nstations} stations but only {n_available} available."
            )

        selected = np.array(random.sample(list(all_station_ids), Nstations))
        mask = np.isin(self._station_idx, selected)

        num_basis = D_in.shape[1] - matrix_rank(D_in)
        basis_matrices = IT_PI.calc_basis(D_in, num_basis)

        return X_all[mask], Y_all[mask], basis_matrices


class uRamp(tauRamp):

    # pyright: ignore
    def _getVarsFromCase(self, cc) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        dat = self._grp(self.name(cc))
        def getds(v): return self._ds(dat, v)

        Ue = getds('Ue')
        delta = getds('delta')
        y = getds('y')
        Nx, Ny = Ue.size, y.size

        inds = delta > y[:, None]  # (Ny, Nx) mask

        def mytile(x_):
            return np.tile(x_, (y.size, 1))[inds]

        X = np.vstack([
            np.tile(y[:, None], (1, Nx))[inds],
            mytile(Ue),
            mytile(delta),
            mytile(getds('d1')),
            mytile(getds('d2')),
            np.full((inds.sum(),), self._scalar(dat, 'nu')),
            mytile(getds('dPe')),
            mytile(getds('tauw')),
            mytile(getds('M')),
        ]).T

        Y = getds('Um')[inds].reshape(-1, 1)

        # Build a per-point station index: each x-location (column) gets its
        # own integer id so we can group y-points by x-station later.
        x_ids = np.arange(Nx)
        station_ids = np.tile(x_ids, (Ny, 1))[inds]      # same mask as X

        return X, Y, station_ids


class uColeman(flowclass):

    cases = ('18B', '18C', '21E')

    def __init__(self, delta_method: str = 'U'):
        self.delta_method = delta_method

    def _getVarsFromCase(self, cc) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

        ss = ColemanStats(cc)
        ss.init_compute_deltas(self.delta_method)
        ss.default_compute_d99_d1_d2()
        ss.compute_tauw()

        inds = ss.delta > ss.y[:, None]
        Ny = ss.y.size
        Nx = ss.delta.size

        def mytile(x_):
            return np.tile(x_, (Ny, 1))[inds]

        X = np.vstack([
            np.tile(ss.y[:, None], (1, Nx))[inds],
            mytile(ss.Ue), mytile(ss.delta),
            mytile(ss.d1), mytile(ss.d2),
            np.full((inds.sum(),), ss.nu),
            mytile(compute_derivative(ss.x, ss.Pe)),
            mytile(ss.tauw), mytile(ss.M),
        ]).T

        Y = ss.Um[inds].reshape(-1, 1)

        x_ids = np.arange(Nx)
        station_ids = np.tile(x_ids, (Ny, 1))[inds]

        return X, Y, station_ids


if __name__ == "__main__":

    Nstations = 50   # number of x-stations sampled per iteration

    mypg = pgdataU_stations()
    mypg.appenddata(uRamp(), uRamp.cases)

    Vars = ['y', 'Ue', 'delta', 'd1', 'd2', 'nu']

    X, Y, basis_matrices = mypg.gettraindata_by_stations(Vars, Nstations)
    Y_Ue = Y[:, [0]] / X[:, [1]]

    results = IT_PI_parallel.main(
        X,
        Y_Ue,
        basis_matrices,
        num_input=(nin := 3),
        estimator="kraskov",
        estimator_params={"k": 5},
        n_jobs=8,
        optimize_output=(oo := False),
    )

    inc = results['input_coef']
    inc /= np.abs(inc).max(1)[:, None]

    round_inc = np.round(inc, 1)
    print(4*"\n", 80*"=", "\n  Approximated exponents for the variables:")
    print("    ", Vars)
    for k in range(nin):
        print("    ", round_inc[k])
