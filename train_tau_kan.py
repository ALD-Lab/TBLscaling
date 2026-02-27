import torch
import numpy as np
import matplotlib.pyplot as plt

from IT_PI.funcs import getPiIfromXe

from sklearn.model_selection import train_test_split
from torchNNs import train, kan

from scipy.stats import gaussian_kde

from ITPI_tau import pgdata, tauRamp, tauSB

def get_contour_levels(kde, data, quantiles=[0.95]):
    """Find density thresholds containing given quantiles of data."""
    densities = kde(data)
    return [np.percentile(densities, (1 - q) * 100) for q in quantiles]

if __name__ == "__main__":

    Vars = ['Ue', 'd1', 'd2', 'nu', 'dPe']
    nin = 2

    model = kan(hidden_dims=[2, 2], input_dim=nin, num_knots=3, spline_order=3)

    trainflag = True

    ###########################################################################
    mypg = pgdata()
    mypg.appenddata(tauRamp(), tauRamp.cases)
    mypg.appenddata(tauSB(), tauSB.cases)

    Varsstr = "_".join(Vars)
    e = np.array([[-1/4, -1, 3/4, 1/4, 0], [-1, 11/18, -7/9, 4/9, 5/18]])

    PiX, PiY = [], []

    # We load all the data, then we split into training/validation and testing
    X, Y, _ = mypg.getdata(Vars)
    PiX = np.array([getPiIfromXe(X, e_) for e_ in e])
    PiY = Y[:, 0] / X[:, 0]**2

    PiX_train, PiX_test, PiY_train, PiY_test = train_test_split(
        PiX.T, PiY.reshape(-1, 1),
        test_size=0.2,  # 20% for testing, 80% for training
    )

    PiX_train = torch.tensor(PiX_train, dtype=torch.float32)
    PiY_train = torch.tensor(PiY_train, dtype=torch.float32)

    print("\nModel architecture:")
    print(model)

    if trainflag:
        # Train the model with manual batching
        history = train(model, PiX_train, PiY_train,
                        epochs=1000, lr=0.01, Nb=8_000, device='mps')
        torch.save(model.state_dict(), 'tau_kan_model_test.nndict')
    else:
        model.load_state_dict(torch.load( 'tau_kan_model_test.nndict',
                                         map_location='cpu',
                                         weights_only=True))

    model.eval()
    model.to('cpu')

    with torch.inference_mode():

        PiX_test = torch.tensor(PiX_test, dtype=torch.float32)
        PiY_test = torch.tensor(PiY_test, dtype=torch.float32)

        PiYpred = model.predict_PIout_from_PIin(PiX_test)

        X1, X2 = torch.meshgrid(
            [torch.linspace(i.min(), i.max(), Neval := 100) for i in PiX], indexing='ij')

        # Evaluate model on grid
        PiGrid = model.predict_PIout_from_PIin(torch.stack(
            [X1, X2], -1).reshape(-1, 2)).reshape(Neval, Neval)

    f1, a1 = plt.subplots(constrained_layout=True)
    c1 = a1.contourf(X1, X2, PiGrid, levels=25, vmin=PiY.min(), vmax=PiY.max(),
                     cmap=(cmap:=plt.get_cmap("YlGnBu")))
    plt.contour(X1, X2, PiGrid, levels=[0], 
                colors='k', linewidths=0.5, linestyles='dashed')

    a1.scatter(*PiX_test[::10].T, c=PiY_test[::10].ravel(), 
               edgecolors='.5', linewidths=.3,
               s=10, vmin=PiY.min(), vmax=PiY.max(), cmap=cmap)

    cb1 = plt.colorbar(c1)
    cb1.ax.yaxis.set_ticks(np.arange(-.0004, .0029, .0004))
    cb1.ax.yaxis.set_major_formatter(lambda x, _: f'{x*1000:.1f}')

    a1.set_xlabel(r'$\Pi_1$')
    a1.set_ylabel(r'$\Pi_2$')


    f2, a2 = plt.subplots(constrained_layout=True,figsize =(2.5,2.5))
    a2.axline((0., 0.), (.001,.001), lw=1, ls='--', c='.5')

    quantiles = [0.99,]

    x, y = PiYpred.ravel(), PiY_test.ravel()
    xy = np.vstack([x, y])
    kde = gaussian_kde(xy)

    # Create grid
    xmin, xmax = x.min().item(), x.max().item()
    ymin, ymax = y.min().item(), y.max().item()
    xx, yy = np.mgrid[xmin:xmax:200j, ymin:ymax:200j]
    positions = np.vstack([xx.ravel(), yy.ravel()])
    f = kde(positions).reshape(xx.shape)

    # Get density thresholds for desired quantiles
    levels = get_contour_levels(kde, xy, quantiles)

    a2.contour(xx, yy, f, levels=levels, colors='C2', linewidths=[1.5, 1])
    a2.contourf(xx, yy, f, levels=[levels[0], f.max()], colors=['C2'], alpha=0.2)
    
    a2.ticklabel_format(axis="y", style="sci", scilimits=(-3, -3))
    a2.ticklabel_format(axis="x", style="sci", scilimits=(-3, -3))

    a2.set_xlabel(r'$g(\Pi^\tau_1, \Pi^\tau_2)$')
    a2.set_ylabel(r'$\Pi_\tau$')

    a2.set_xticks(np.arange(.000, .0029, .0008))
    a2.set_yticks(np.arange(.000, .0029, .0008))
