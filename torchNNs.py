import torch
import torch.nn as nn
import torch.optim as optim
from numpy import ndarray as nd_

tt = torch.Tensor


class mlp(nn.Module):
    def __init__(self, hidden_dims: list = [64, 32], input_dim: int = 1):
        """Multi-layer perceptron neural network with normalization buffers.

        Args:
            hidden_dims: List of hidden layer dimensions
            input_dim: Input dimension (default 1)
        """
        super(mlp, self).__init__()

        # Placeholders (not yet registered as buffers)
        self.register_buffer('xm', torch.zeros(input_dim))
        self.register_buffer('xs', torch.zeros(input_dim))
        self.register_buffer('ym', torch.zeros(1))
        self.register_buffer('ys', torch.zeros(1))

        # Build the neural network layers
        layers = []
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim

        # Output layer
        layers.append(nn.Linear(input_dim, 1))

        self.network = nn.Sequential(*layers)

    def addbufferNorm(self, X: tt, Y: tt):
        """
        Compute and store normalization statistics for input and output data.

        Args:
            X: Input tensor of shape (Nsamples, input_dim)
            Y: Output tensor of shape (Nsamples, 1)
        """
        print(X.shape)
        xm, xs = X.mean(0), X.std(0)
        ym, ys = Y.mean(0), Y.std(0)
        print(xm)
        print(xs)
        print(ym)
        print(ys)

        # overwrite buffers in-place
        self.xm.copy_(xm)
        self.xs.copy_(xs)
        self.ym.copy_(ym)
        self.ys.copy_(ys)

    def applyNorm(self, X_: tt, Y_: tt):
        """
        Apply normalization to input and output tensors using stored statistics.

        Args:
            X_: Input tensor to normalize of shape (Nsamples, input_dim)
            Y_: Output tensor to normalize of shape (Nsamples, 1)

        Returns:
            Tuple of (normalized_X, normalized_Y) with same shapes as inputs
        """
        return (X_ - self.xm) / self.xs, (Y_ - self.ym) / self.ys

    def forward(self, X: tt):
        """
        Forward pass through the model.

        Args:
            X: Input tensor of shape (Nsamples, Nvars)

        Returns:
            Predictions of shape (Nsamples, output_dim)
        """
        # Pass through neural network
        return self.network(X)

    def predict_PIout_from_PIin(self, PIin: tt):
        """
        Make predictions with automatic normalization and denormalization.

        Args:
            PIin: Input tensor of shape (Nsamples, input_dim)

        Returns:
            Predictions tensor of shape (Nsamples, 1) in original scale
        """
        X_ = (PIin - self.xm) / self.xs
        return self.network(X_)*self.ys + self.ym


class mlp2to1(mlp):

    def __init__(self, hidden_dim1: list = [8, 8],
                 hidden_dim2: list = [8, 8],
                 input_dim: int = 1, inter_dim: int = 1):
        """Multi-layer perceptron neural network with normalization buffers.

        Args:
            hidden_dims: List of hidden layer dimensions
            input_dim: Input dimension (default 1)
        """
        super(mlp2to1, self).__init__()

        # Placeholders (not yet registered as buffers)
        self.register_buffer('xm', torch.zeros(input_dim))
        self.register_buffer('xs', torch.zeros(input_dim))
        self.register_buffer('ym', torch.zeros(1))
        self.register_buffer('ys', torch.zeros(1))

        # Build the neural network layers
        layers1 = []
        for hidden_dim in hidden_dim1:
            layers1.append(nn.Linear(input_dim, hidden_dim))
            layers1.append(nn.ReLU())
            input_dim = hidden_dim
        layers1.append(nn.Linear(input_dim, inter_dim))

        layers2 = []
        input_dim = inter_dim
        for hidden_dim in hidden_dim2:
            layers2.append(nn.Linear(input_dim, hidden_dim))
            layers2.append(nn.ReLU())
            input_dim = hidden_dim

        # Output layer
        layers2.append(nn.Linear(input_dim, 1))

        self.network1 = nn.Sequential(*layers1)
        self.network2 = nn.Sequential(*layers2)

    def addbufferNorm(self, X: tt, Y: tt):
        """
        Compute and store normalization statistics for input and output data.

        Args:
            X: Input tensor of shape (Nsamples, input_dim)
            Y: Output tensor of shape (Nsamples, 1)
        """
        print(X.shape)
        xm, xs = X.mean(0), X.std(0)
        ym, ys = Y.mean(0), Y.std(0)
        print(xm)
        print(xs)
        print(ym)
        print(ys)

        # overwrite buffers in-place
        self.xm.copy_(xm)
        self.xs.copy_(xs)
        self.ym.copy_(ym)
        self.ys.copy_(ys)

    def applyNorm(self, X_: tt, Y_: tt):
        """
        Apply normalization to input and output tensors using stored statistics.

        Args:
            X_: Input tensor to normalize of shape (Nsamples, input_dim)
            Y_: Output tensor to normalize of shape (Nsamples, 1)

        Returns:
            Tuple of (normalized_X, normalized_Y) with same shapes as inputs
        """
        return (X_ - self.xm) / self.xs, (Y_ - self.ym) / self.ys

    def forward(self, X: tt):
        """
        Forward pass through the model.

        Args:
            X: Input tensor of shape (Nsamples, Nvars)

        Returns:
            Predictions of shape (Nsamples, output_dim)
        """
        # Pass through neural network
        return self.network2(self.network1(X))

    def predict_PIout_from_PIin(self, PIin: tt):
        """
        Make predictions with automatic normalization and denormalization.

        Args:
            PIin: Input tensor of shape (Nsamples, input_dim)

        Returns:
            Predictions tensor of shape (Nsamples, 1) in original scale
        """
        X_ = (PIin - self.xm) / self.xs
        return self.network2(self.network1(X_))*self.ys + self.ym

    def predict_PI1_from_PIin(self, PIin: tt):
        """
        Make predictions with automatic normalization and denormalization.

        Args:
            PIin: Input tensor of shape (Nsamples, input_dim)

        Returns:
            Predictions tensor of shape (Nsamples, 1) in original scale
        """
        X_ = (PIin - self.xm) / self.xs
        return self.network1(X_)


class KANLayer(nn.Module):
    """
    Kolmogorov-Arnold Network layer with learnable B-spline activations.
    Each input-output edge has its own spline function.
    """

    def __init__(self, in_features: int, out_features: int,
                 num_knots: int = 8, spline_order: int = 3,
                 grid_range: tuple = (-1.0, 1.0)):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.spline_order = spline_order
        self.num_knots = num_knots

        # Grid for B-spline basis (extended for boundary conditions)
        num_intervals = num_knots - 1
        grid = torch.linspace(grid_range[0], grid_range[1], num_knots)
        h = (grid_range[1] - grid_range[0]) / num_intervals
        # Extend grid for spline boundary handling
        grid = torch.cat([
            grid[:1] - h * torch.arange(spline_order, 0, -1),
            grid,
            grid[-1:] + h * torch.arange(1, spline_order + 1)
        ])
        self.register_buffer('grid', grid)

        # Learnable spline coefficients: one spline per (in, out) pair
        num_coeffs = num_knots + spline_order - 1
        self.coeffs = nn.Parameter(
            torch.randn(out_features, in_features, num_coeffs) * 0.1
        )

        # Optional: residual linear path (helps training stability)
        self.base_weight = nn.Parameter(
            torch.randn(out_features, in_features) * 0.1
        )

    def b_spline_basis(self, x: tt, k: int|None = None) -> tt:
        """
        Evaluate B-spline basis functions of order k at points x.
        Uses Cox-de Boor recursion.

        Args:
            x: Input tensor of shape (batch, in_features)
            k: Spline order (default: self.spline_order)

        Returns:
            Basis values of shape (batch, in_features, num_basis)
        """
        if k is None:
            k = self.spline_order

        x = x.unsqueeze(-1)  # (batch, in_features, 1)
        grid = self.grid     # (num_grid_points,)

        # Order 0: piecewise constant
        bases = ((x >= grid[:-1]) & (x < grid[1:])).float()

        # Recursion for higher orders
        for degree in range(1, k + 1):
            left_num = x - grid[:-(degree + 1)]
            left_den = grid[degree:-1] - grid[:-(degree + 1)]
            right_num = grid[degree + 1:] - x
            right_den = grid[degree + 1:] - grid[1:-degree]

            # Avoid division by zero
            left = torch.where(left_den != 0, left_num /
                               left_den, torch.zeros_like(left_num))
            right = torch.where(right_den != 0, right_num /
                                right_den, torch.zeros_like(right_num))

            bases = left * bases[..., :-1] + right * bases[..., 1:]

        return bases  # (batch, in_features, num_basis)

    def forward(self, x: tt) -> tt:
        """
        Args:
            x: Input tensor of shape (batch, in_features)
        Returns:
            Output tensor of shape (batch, out_features)
        """
        batch_size = x.shape[0]

        # Evaluate B-spline basis: (batch, in_features, num_basis)
        basis = self.b_spline_basis(x)

        # Flatten for matmul: contract over both in_features and basis
        # basis: (batch, in_features * num_basis)
        # coeffs: (out_features, in_features * num_basis)
        basis_flat = basis.view(batch_size, -1)
        coeffs_flat = self.coeffs.view(self.out_features, -1)

        spline_out = basis_flat @ coeffs_flat.T  # (batch, out_features)

        # Residual linear path
        base_out = torch.nn.functional.silu(x) @ self.base_weight.T

        return spline_out + base_out


class kan(nn.Module):
    def __init__(self, hidden_dims: list = [64, 32], input_dim: int = 1,
                 num_knots: int = 8, spline_order: int = 3):
        """
        Kolmogorov-Arnold Network with B-spline activations.

        Args:
            hidden_dims: List of hidden layer dimensions
            input_dim: Input dimension (default 1)
            num_knots: Number of knots for B-splines
            spline_order: Order of B-splines (3 = cubic, C² smooth)
        """
        super(kan, self).__init__()

        self.register_buffer('xm', torch.zeros(input_dim))
        self.register_buffer('xs', torch.zeros(input_dim))
        self.register_buffer('ym', torch.zeros(1))
        self.register_buffer('ys', torch.zeros(1))

        # Build KAN layers
        layers = []
        in_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(KANLayer(in_dim, hidden_dim,
                          num_knots, spline_order))
            in_dim = hidden_dim

        # Output layer
        layers.append(KANLayer(in_dim, 1, num_knots, spline_order))

        self.layers = nn.ModuleList(layers)

    def addbufferNorm(self, X: tt, Y: tt):
        """Compute and store normalization statistics."""
        print(X.shape)
        xm, xs = X.mean(0), X.std(0)
        ym, ys = Y.mean(0), Y.std(0)
        print(xm)
        print(xs)
        print(ym)
        print(ys)

        self.xm.copy_(xm)
        self.xs.copy_(xs)
        self.ym.copy_(ym)
        self.ys.copy_(ys)

    def applyNorm(self, X_: tt, Y_: tt):
        """Apply normalization using stored statistics."""
        return (X_ - self.xm) / self.xs, (Y_ - self.ym) / self.ys

    def forward(self, X: tt) -> tt:
        """Forward pass through KAN layers."""
        for layer in self.layers:
            X = layer(X)
        return X

    def predict_PIout_from_PIin(self, PIin: tt) -> tt:
        """Predict with automatic normalization/denormalization."""
        X_ = (PIin - self.xm) / self.xs
        return self.forward(X_) * self.ys + self.ym


def train(model: mlp | kan, Pin: tt | nd_, Pou: tt | nd_,
          epochs: int = 100, lr: float = 0.001, Nb: int = 4096,
          device: str = 'cpu', fullgpu: bool = False, Ftr: float = .8):
    """
    Train the mlp model with manual batching.

    Args:
        model: mlp instance
        Pin: Input data array of shape (Nsamples, input_dim)
        Pou: Target data array of shape (Nsamples, 1)
        epochs: Number of training epochs
        lr: Learning rate
        Nb: Batch size for training
        device: Device to use for training ('cpu' or 'cuda')
        fullgpu: Whether to move all data to GPU at once
        Ftr: Fraction of data to use for training (rest for validation)

    Returns:
        Dictionary with training history containing 'train_loss' and 'val_loss'
    """

    Pin = torch.tensor(Pin, dtype=torch.float32)
    Pou = torch.tensor(Pou, dtype=torch.float32)
    if fullgpu:
        x = Pin.to(device)
        y = Pou.to(device)
        model.to(device)
        print(f'X and Y moved to device: {x.device=}, {y.device=}')
    else:
        x, y = Pin, Pou  # shallow copy (cpu)

    model.addbufferNorm(x, y)
    x, y = model.applyNorm(x, y)
    model.to(device)

    # Split the dataset manually (Ftr% for training, the rest for validation)
    Ntr = int(Ftr * len(x))  # Number of training samples

    # Generate random permutation indices on GPU
    perm = torch.randperm(len(x)).to(x.device)

    X_train, Y_train = x[perm[:Ntr]], y[perm[:Ntr]]  # Training data
    X_val, Y_val = x[perm[Ntr:]], y[perm[Ntr:]]      # Validation data
    print(Ntr, Ftr, len(X_train), len(X_val))
    # Loss and optimizer
    criterion = nn.MSELoss(reduction='mean')
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=10, factor=0.5)

    history = {'train_loss': [], 'val_loss': []}

    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0.0

        # Shuffle indices for this epoch
        perm = torch.randperm(Ntr).to(x.device)
        x_train_shuffled, y_train_shuffled = X_train[perm], Y_train[perm]

        for i in range(0, Nb*(Ntr//Nb), Nb):

            # If the data is already in device, xb and yb are shallow copies.
            # This is a cheap operation
            batch_X = x_train_shuffled[i:i+Nb].to(device)
            batch_Y = y_train_shuffled[i:i+Nb].to(device)

            # Forward pass
            optimizer.zero_grad()
            predictions = model(batch_X)
            loss = criterion(predictions, batch_Y)

            # Backward pass
            loss.backward()

            # Gradient clipping to prevent explosion
            # torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            train_loss += loss.item() * batch_X.size(0)

        train_loss /= Ntr
        history['train_loss'].append(train_loss)

        # Validation
        model.eval()
        with torch.no_grad():
            val_loss = 0
            k = 0
            for i in range(0, Nb*(len(X_val)//Nb), Nb):
                # If the data is already in device, xb and yb are shallow copies.
                # This is a cheap operation
                xb = X_val[i:i+Nb].to(device)
                yb = Y_val[i:i+Nb].to(device)
                val_predictions = model(xb)
                val_loss += criterion(val_predictions, yb).item()
                k += 1
            val_loss /= k
            history['val_loss'].append(val_loss)
            scheduler.step(val_loss)

            # Print progress
            if (epoch + 1) % 10 == 0:
                msg = f"Epoch {epoch+1}/{epochs}, Train Loss: {train_loss:.4f}"
                if X_val is not None:
                    msg += f", Val Loss: {val_loss:.4f}"
                print(msg)

    return history
