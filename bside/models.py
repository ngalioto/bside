import torch
from torch import Tensor

class Matrix(torch.nn.Module):

    def __init__(
        self,
        default: Tensor,
        mask: Tensor | None = None,
        indices: Tensor | None = None
    ):
        
        """
        Initialize a matrix object.

        Parameters
        ----------
        default : Tensor
            Default matrix values.
        mask : Tensor, optional
            Mask for the matrix, by default None. If mask value is True, the matrix entry is a learnable parameter.
        indices : Tensor, optional
            Indices of the learnable parameters, by default empty.
        """
        
        super().__init__()

        if indices is None:
            indices = torch.empty(0, dtype=torch.long)

        if mask is not None:
            if default.shape != mask.shape:
                raise ValueError(f'Matrix shape must match `mask` shape, but got shapes {default.shape} and {mask.shape}')
            if mask.sum() != indices.numel():
                raise ValueError(f'The number of parameter indices must match the number of learnable matrix entries determined by `mask`, but got {indices.numel()} parameter indices and {mask.sum()} learnable entries')
        elif indices.numel() > 0:
            raise ValueError('Parameter indices were provided but the matrix does not contain learnable entries.')
            
        self.register_buffer('default', default)
        self._val = self.default.clone()
        self._inv_val = None
        self._inv_up_to_date = False
        self._shape = default.shape
        self.register_buffer('mask', mask)
        self.register_buffer('indices', indices)
        self.pdim = torch.numel(torch.unique(indices))

        # initialize parameters
        # Own (fallback) parameters: one per learnable entry, in mask order.  A global
        # parameter vector passed to `forward` / `update` is read through `indices`.
        self.params = torch.nn.Parameter(self.default[self.mask].clone()) if self.pdim > 0 else None
        self._initialized = False
        self.update()
        self._initialized = True

    def _apply(self, fn):
        super()._apply(fn)
        if self._val is not None:
            self._val = fn(self._val)
        if self._inv_val is not None:
            self._inv_val = fn(self._inv_val)
        return self

    @property
    def shape(
        self
    ) -> tuple[int]:

        return self._shape
    
    @shape.setter
    def shape(
        self,
        value: tuple[int]
    ) -> None:

        raise ValueError('Setting the shape of an object `Matrix` is not allowed')

    @property
    def val(
        self
    ) -> Tensor:
        
        return self._val

    @val.setter
    def val(
        self,
        value: Tensor
    ) -> None:

        self._val = value
        self._shape = value.shape

        self._inv_up_to_date = False

    @property
    def inv(
        self
    ) -> Tensor:
        
        if not self._inv_up_to_date:
            self._inv_val = torch.linalg.inv(self.val)
            self._inv_up_to_date = True
        return self._inv_val
    
    @inv.setter
    def inv(
        self,
        value: Tensor
    ) -> None:
        
        raise ValueError('Setting the inverse of an object `Matrix` is not allowed')
    
    def compute_inv(
        self
    ) -> None:
        
        """
        Compute the inverse of the matrix without storing it.
        """
        
        try:
            return torch.linalg.inv(self.val)
        except torch.linalg.LinAlgError as err:
            raise ValueError('Matrix is not invertible') from err

    def forward(
        self,
        params: Tensor | None = None
    ):

        if self.mask is None:
            return self.default.clone()
        values = self.params if params is None else params[..., self.indices]

        # A batch of parameter vectors (..., p) gives a batch of matrices (..., n, m).
        base = self.default
        if base.dtype != values.dtype or base.device != values.device:
            base = base.to(dtype=values.dtype, device=values.device)
        matrix = base.expand(*values.shape[:-1], *base.shape).clone()
        matrix[..., self.mask] = values
        return matrix
    
    def update(
        self,
        params: Tensor | None = None
    ) -> None:
        
        if self.mask is None and self._initialized:
            return
        self.val = self(params)
    
    def __repr__(
        self
    ) -> str:
        
        return f'{self.__class__.__name__}({list(self.default.shape)})'
    
class PSDMatrix(Matrix):

    """
    Positive semi-definite matrix class.

    Can be constructed from either a dense PSD matrix (``default``) or a lower-triangular
    Cholesky factor (``default_sqrt``). The dense matrix and its Cholesky factor are cached
    and re-computed lazily; whichever representation is freshest is used to avoid redundant
    work in downstream filters.
    """

    def __init__(
        self,
        default: Tensor | None = None,
        default_sqrt: Tensor | None = None,
        mask: Tensor | None = None,
        indices: Tensor | None = None,
        sqrt_only: bool = False
    ) -> None:

        if default is None and default_sqrt is None:
            raise ValueError('Must provide either `default` or `default_sqrt`.')

        if default_sqrt is not None:
            if not torch.allclose(default_sqrt, torch.tril(default_sqrt)):
                raise ValueError('Default square root matrix must be lower triangular')
            self._sqrt_val = default_sqrt
            if default is None:
                # Materialize the dense form once so the Matrix base class has shape/default
                # to work with. Downstream operations still prefer the cached Cholesky factor.
                default = default_sqrt @ default_sqrt.mT
        else:
            # Lazy: the Cholesky factor is computed on first access to `.sqrt`.
            self._sqrt_val = None

        super().__init__(default, mask, indices)

        self.sqrt_only = sqrt_only
        if default_sqrt is not None:
            self._sqrt_val = default_sqrt
            self._sqrt_up_to_date = True
        self._inv_val = None
        self._inv_up_to_date = False

    def _apply(self, fn):
        super()._apply(fn)
        if self._sqrt_val is not None:
            self._sqrt_val = fn(self._sqrt_val)
        return self

    def update(
        self,
        params: Tensor | None = None
    ) -> None:
        
        if self.mask is None and self._initialized:
            return
        self.val = self(params)

    @property
    def val(
        self
    ) -> Tensor:
        
        if not self._up_to_date:
            self._val = self.sqrt @ self.sqrt.mT
            self._up_to_date = True
        return self._val

    @val.setter
    def val(
        self,
        value: Tensor
    ) -> None:

        self._val = value
        self._shape = value.shape
        self._up_to_date = True
        self._sqrt_up_to_date = False
        self._inv_up_to_date = False

    @property
    def sqrt(
        self
    ) -> Tensor:
        
        if not self._sqrt_up_to_date:
            self._sqrt_val = self.compute_sqrt()
            self._sqrt_up_to_date = True
            
        return self._sqrt_val

    @sqrt.setter
    def sqrt(
        self,
        value: Tensor
    ) -> None:

        self._sqrt_val = value
        self._shape = value.shape
        self._sqrt_up_to_date = True
        self._up_to_date = False
        self._inv_up_to_date = False

    @property
    def inv(
        self
    ) -> Tensor:
        
        if not self._inv_up_to_date:
            self._inv_val = torch.cholesky_inverse(self.sqrt, upper=False)
            self._inv_up_to_date = True
            
        return self._inv_val
    
    def compute_sqrt(
        self
    ) -> None:
        
        """
        Compute the Cholesky decomposition of the matrix without storing it.
        """
        
        return torch.linalg.cholesky(self.val, upper=False)
    
    def compute_inv(
        self
    ) -> None:
        
        """
        Compute the inverse of the matrix without storing it.
        """
        
        return torch.cholesky_inverse(self.compute_sqrt(), upper=False)
    
    
class ExponentialMatrix(Matrix):

    def forward(
        self,
        params: Tensor | None = None
    ) -> Tensor:

        return torch.linalg.matrix_exp(super().forward(params))
    
class SquaredMatrix(Matrix):

    def forward(
        self,
        params: Tensor | None = None
    ) -> Tensor:

        if self.mask is None:
            return self.default.clone()
        values = self.params if params is None else params[..., self.indices]
        base = self.default
        if base.dtype != values.dtype or base.device != values.device:
            base = base.to(dtype=values.dtype, device=values.device)
        matrix = base.expand(*values.shape[:-1], *base.shape).clone()
        matrix[..., self.mask] = values ** 2
        return matrix
    
class DiagonalMatrix(PSDMatrix):
    """
    Diagonal positive semi-definite matrix. Stores values densely but takes the
    cheaper diagonal path for square root and inverse computations.
    """

    def __init__(
        self,
        default: Tensor | None = None,
        default_sqrt: Tensor | None = None,
        mask: Tensor | None = None,
        indices: Tensor | None = None,
        sqrt_only: bool = False
    ) -> None:

        if default is not None and default.ndim == 2:
            if not torch.allclose(default, torch.diag(torch.diagonal(default))):
                raise ValueError('`default` must be a diagonal matrix for DiagonalMatrix.')
        if default_sqrt is not None and default_sqrt.ndim == 2:
            if not torch.allclose(default_sqrt, torch.diag(torch.diagonal(default_sqrt))):
                raise ValueError('`default_sqrt` must be a diagonal matrix for DiagonalMatrix.')
        if mask is not None and mask.ndim == 2:
            if not torch.equal(mask, torch.diag(torch.diagonal(mask))):
                raise ValueError('`mask` must be diagonal for DiagonalMatrix.')

        super().__init__(default, default_sqrt, mask, indices, sqrt_only)

    @property
    def inv(
        self
    ) -> Tensor:

        if not self._inv_up_to_date:
            self._inv_val = self.compute_inv()
            self._inv_up_to_date = True
        return self._inv_val

    def compute_sqrt(
        self
    ) -> Tensor:
        
        """
        Diagonal square root: sqrt of the diagonal entries placed back on the diagonal.
        """
        
        diag = torch.diagonal(self.val, dim1=-2, dim2=-1)
        if torch.any(diag < 0):
            raise ValueError('Matrix is not positive semi-definite')
        return torch.diag_embed(torch.sqrt(diag))
        
    def compute_inv(
        self
    ) -> Tensor:
        
        """
        Diagonal inverse: reciprocal of the diagonal entries placed back on the diagonal.
        """
        
        if not self._up_to_date and self._sqrt_up_to_date:
            diag = torch.diagonal(self._sqrt_val, dim1=-2, dim2=-1) ** 2
        else:
            diag = torch.diagonal(self.val, dim1=-2, dim2=-1)
        if torch.any(diag == 0):
            raise ValueError('Matrix is not invertible')
        return torch.diag_embed(1.0 / diag)
        

class CholeskyMatrix(PSDMatrix):
    """
    Covariance parameterized by its log-Cholesky factor, so every parameter value
    gives a valid positive-definite matrix:

        Sigma = L L^T,   L = tril(Lambda, -1) + diag(exp(diag(Lambda)))

    ``default`` is the initial covariance; ``mask`` (lower triangle only) marks
    which entries of the unconstrained ``Lambda`` are learnable.  A diagonal mask
    gives a log-variance parameterization of a diagonal covariance.
    """

    def __init__(
        self,
        default: Tensor,
        mask: Tensor | None = None,
        indices: Tensor | None = None,
    ) -> None:

        if mask is not None and torch.triu(mask, 1).any():
            raise ValueError('`mask` of a CholeskyMatrix must be lower triangular.')
        L = torch.linalg.cholesky(default)
        log_chol = torch.tril(L, -1) + torch.diag_embed(torch.log(torch.diagonal(L, dim1=-2, dim2=-1)))
        super().__init__(default=log_chol, mask=mask, indices=indices)

    def cholesky(
        self,
        params: Tensor | None = None
    ) -> Tensor:
        """The lower Cholesky factor ``L`` for the given parameters."""

        log_chol = Matrix.forward(self, params)
        return torch.tril(log_chol, -1) + torch.diag_embed(torch.exp(torch.diagonal(log_chol, dim1=-2, dim2=-1)))

    def forward(
        self,
        params: Tensor | None = None
    ) -> Tensor:

        L = self.cholesky(params)
        return L @ L.mT

    def update(
        self,
        params: Tensor | None = None
    ) -> None:

        if self.mask is None and self._initialized:
            return
        # The factor is known exactly; the dense matrix is formed only on demand.
        self.sqrt = self.cholesky(params)


class FeedforwardNetwork(torch.nn.Module):

    def __init__(
        self,
        n_in: int,
        n_out: int,
        n_hidden: int,
        n_layers: int,
        activation: torch.nn.Module = torch.nn.Tanh,
        batch_norm: bool = False,
        dropout: float | None = None
    ) -> None:

        super(FeedforwardNetwork, self).__init__()

        self.in_dim = n_in
        self.out_dim = n_out

        dims = [n_in] + [n_hidden] * (n_layers - 1) + [n_out]
        self.layers = torch.nn.ModuleList()
        for ii in range(n_layers-1):
            self.layers.append(torch.nn.Linear(dims[ii], dims[ii+1]))
            if batch_norm:
                self.layers.append(torch.nn.BatchNorm1d(dims[ii+1]))
            self.layers.append(activation())
            if dropout is not None:
                self.layers.append(torch.nn.Dropout(dropout))
        self.layers.append(torch.nn.Linear(dims[-2], dims[-1]))

    def forward(
        self,
        x: Tensor,
        u: Tensor | None = None
    ) -> Tensor:

        if u is not None:
            x = torch.cat((x, u), dim=-1)
        for layer in self.layers:
            x = layer(x)
        return x
    
class ResidualNetwork(torch.nn.Module):

    def __init__(
        self, 
        n_in: int,
        n_out: int, 
        n_hidden: int, 
        n_layers: int, 
        activation: torch.nn.Module = torch.nn.Tanh,
        batch_norm: bool = False,
        dropout: float | None = None
    ) -> None:
        
        super(ResidualNetwork, self).__init__()

        self.in_dim = n_in
        self.out_dim = n_out

        self.residual = torch.nn.Linear(n_in, n_out)

        self.feedforward = FeedforwardNetwork(
            n_in=n_in,
            n_out=n_out,
            n_hidden=n_hidden,
            n_layers=n_layers,
            activation=activation,
            batch_norm=batch_norm,
            dropout=dropout
        )

    def forward(
        self,
        x: Tensor,
        u: Tensor | None = None
    ) -> Tensor:

        if u is not None:
            x = torch.cat((x, u), dim=-1)

        return self.residual(x) + self.feedforward(x)