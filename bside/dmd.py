import torch
from torch import Tensor

from typing import Union
from bside.dataset import Data, DataTrajectories

class DMD:

    """
    Class for training a DMD model.

    For more details on DMD, see
    https://epubs.siam.org/doi/abs/10.1137/15M1013857

    Attributes
    ----------
    A : Tensor
        The A matrix.
    A_rom : Tensor
        The A matrix for the reduced-order model.
    """

    def __init__(
        self
    ):
        
        """
        Initialize the DMD model.
        """     

        self._A = None
        self._A_rom = None
        self._basis = None

    @property
    def A(
        self
    ) -> Tensor:
        
        if self._A is None:
            raise RuntimeError("The A matrix has not been computed yet. " +
                               "Please first call the method fit().")
        return self._A
    
    @A.setter
    def A(
        self, 
        value : Tensor
    ) -> Tensor:
        
        self._A = value

    @property
    def A_rom(
        self
    ) -> Tensor:
        
        if self._A_rom is None:
            raise RuntimeError("The A_rom matrix has not been computed yet. " + 
                               "Please first call the method fit(rom=True).")
        return self._A_rom
    
    @A_rom.setter
    def A_rom(
        self, 
        value : Tensor
    ) -> None:
        
        self._A_rom = value

    def form_snapshot_matrices(
            self, 
            data : Union[Data, DataTrajectories]
    ) -> Union[Tensor, Tensor]:

        """
        Form the snapshot matrices for the DMD model.
        
        Returns
        -------
        Tensor
            The input matrix.
        Tensor
            The output matrix.
        """

        # Form the snapshot matrices
        if isinstance(data, Data): # single trajectory
            input = data.y[:-1].T
            output = data.y[1:].T
        elif isinstance(data, DataTrajectories): # multiple trajectories
            input_indices = torch.cat([torch.arange(data.start_indices[ii], data.end_indices[ii]-1) for ii in range(data.num_traj)])
            output_indices = torch.cat([torch.arange(data.start_indices[ii]+1, data.end_indices[ii]) for ii in range(data.num_traj)])
            input = data.y[input_indices].T
            output = data.y[output_indices].T
        return input, output
    
    def loss(
        self,
        input : Tensor,
        output : Tensor
    ) -> Tensor:
        
        if self._A is not None:
            return torch.mean((output - self.A @ input)**2)
        if self._A_rom is not None and self._basis is not None:
            pred = self._basis @ (self._A_rom @ (self._basis.T @ input))
            return torch.mean((output - pred)**2)
        return torch.mean((output - self.A @ input)**2)
    

    def fit(
        self, 
        data : Union[Data, DataTrajectories],
        rank : int = None,
        rom : bool = False
    ) -> Tensor:
        
        """
        Fit the DMD model to the data.
        
        Parameters
        ----------
        data : Dataset
            The dataset to be used for training the DMD model.
        rank : int, optional
            The rank of the DMD model, by default None. Uses maximum rank if None
        rom : bool, optional
            Whether to compute the reduced-order model, by default False.
        """

        if not isinstance(data, Data) and not isinstance(data, DataTrajectories):
            raise ValueError(f"The data must be an instance of the Data class or DataTrajectories class. Instead received {data.__class__.__name__}.")

        input, output = self.form_snapshot_matrices(data)
        rank = input.shape[0] if rank is None else rank

        self.estimate_model(input, output, rank, rom)
        return self.loss(input, output)

    def estimate_model(
        self,
        input : Tensor,
        output : Tensor,
        rank : int,
        rom : bool
    ) -> None:

        # Compute the SVD of the input matrix
        U, S, V = torch.linalg.svd(input, full_matrices=False)
        U = U[:, :rank]
        S = S[:rank]
        V = V[:rank, :]

        # `V.T / S` avoids forming a dense Sigma^-1 matrix
        VTinvS = V.T / S

        if rom:
            self._basis = U
            self.A_rom = (U.T @ output) @ VTinvS
        else:
            self.A = (output @ VTinvS) @ U.T

    def test(
        self,
        data : Union[Data, DataTrajectories]
    ) -> Tensor:
        
        if not isinstance(data, Data) and not isinstance(data, DataTrajectories):
            raise ValueError("The data must be an instance of the Data class or DataTrajectories class.")

        return self.loss(*self.form_snapshot_matrices(data))

class TDMD(DMD):

    """
    Total-least-squares DMD (Hemati et al., 2017).  Plain DMD regresses the
    next snapshot on the current one and so attributes all noise to the
    outputs, which biases the eigenvalues toward zero (damping).  TDMD treats
    both snapshot matrices as noisy: with Z = [Y^T, Y'^T] (one row per
    snapshot pair) and V the right singular vectors of Z partitioned as
    [[V11, V12], [V21, V22]] (the last m columns belonging to the m smallest
    singular values), the total-least-squares solution of Y^T A^T = Y'^T is
    A^T = -V12 V22^{-1}.
    """

    def estimate_model(
        self,
        input : Tensor,
        output : Tensor,
        rank : int,
        rom : bool
    ) -> None:

        if rom:
            raise NotImplementedError('TDMD does not provide a reduced-order model.')

        m = input.shape[0]
        Z = torch.cat([input.T, output.T], dim=1)
        # Only need full_matrices when Z is wide (T < 2m); otherwise thin SVD gives full (2m, 2m) Vh.
        _, _, Vh = torch.linalg.svd(Z, full_matrices=Z.shape[0] < Z.shape[1])
        V = Vh.mT
        V12, V22 = V[:m, m:], V[m:, m:]
        # A^T = -V12 V22^{-1}  <=>  V22^T A = -V12^T
        self.A = torch.linalg.solve(V22.mT, -V12.mT)


class DMDc(DMD):

    """
    Class for training a DMDc model.

    For more details on DMDc, see
    https://epubs.siam.org/doi/abs/10.1137/15M1013857

    Attributes
    ----------
    A : Tensor
        The A matrix.
    A_rom : Tensor
        The A matrix for the reduced-order model.
    B : Tensor
        The control input matrix.
    B_rom : Tensor
        The control input matrix for the reduced-order model.
    """

    def __init__(
        self
    ):
        
        """
        Initialize the DMDc model.
        """
        
        super().__init__()

        self._B = None
        self._B_rom = None

    @property
    def B(
        self
    ) -> Tensor:
        
        if self._B is None:
            raise RuntimeError("The B matrix has not been computed yet. " +
                               "Please first call the method fit().")
        return self._B
    
    @B.setter
    def B(
        self, 
        value : Tensor
    ) -> Tensor:
        
        self._B = value

    @property
    def B_rom(
        self
    ) -> Tensor:
        
        if self._B_rom is None:
            raise RuntimeError("The B_rom matrix has not been computed yet. " +
                               "Please first call the method fit(rom=True).")
        return self._B_rom
    
    @B_rom.setter
    def B_rom(
        self, 
        value : Tensor
    ) -> None:
        
        self._B_rom = value

    def form_snapshot_matrices(
        self,
        data : Union[Data, DataTrajectories]
    ) -> Union[Tensor, Tensor]:

        """
        Form the snapshot matrices for the DMDc model.

        Parameters
        ----------
        data : Dataset
            The dataset to be used for training the DMDc model.

        Returns
        -------
        Tensor
            The input matrix.
        Tensor
            The output matrix.
        """

        if isinstance(data, Data):
            input = torch.cat((data.y[:-1], data.u[:-1]), dim=1).T
            output = data.y[1:,:].T
        elif isinstance(data, DataTrajectories):
            input_indices = torch.cat([torch.arange(data.start_indices[ii], data.end_indices[ii]-1) for ii in range(data.num_traj)])
            output_indices = torch.cat([torch.arange(data.start_indices[ii]+1, data.end_indices[ii]) for ii in range(data.num_traj)])
            input = torch.cat((data.y[input_indices], data.u[input_indices]), dim=1).T # this is different part
            output = data.y[output_indices].T
        return input, output
    
    def loss(
        self,
        input : Tensor,
        output : Tensor
    ) -> Tensor:
        
        ydim = output.shape[0]
        if self._A is not None and self._B is not None:
            return torch.mean((output - self.A @ input[:ydim] - self.B @ input[ydim:])**2)
        if self._A_rom is not None and self._B_rom is not None and self._basis is not None:
            pred = self._basis @ (self._A_rom @ (self._basis.T @ input[:ydim]) + self._B_rom @ input[ydim:])
            return torch.mean((output - pred)**2)
        return torch.mean((output - self.A @ input[:ydim] - self.B @ input[ydim:])**2)

    def estimate_model(
        self, 
        input : Tensor,
        output : Tensor,
        rank : int = None,
        rom : bool = False
    ) -> None:
        
        """
        Fit the DMDc model to the data.
        
        Parameters
        ----------
        input : Tensor
            The input matrix (stacked state, control).
        output : Tensor
            The output matrix.
        rank : int, optional
            The rank of the DMDc model, by default None. Uses maximum rank if None.
        rom : bool, optional
            Whether to compute the reduced-order model, by default False.
        """

        ydim = output.shape[0]
        rank = input.shape[0] if rank is None else rank

        # Compute the SVD of the input matrix
        U, S, V = torch.linalg.svd(input, full_matrices=False)
        U1 = U[:ydim, :rank]
        U2 = U[ydim:, :rank]
        S = S[:rank]
        V = V[:rank, :]

        # `V.T / S` avoids forming a dense Sigma^-1 matrix
        VTinvS = V.T / S

        if rom:
            Uhat, _, _ = torch.linalg.svd(output, full_matrices=False)
            Uhat = Uhat[:, :rank]
            self._basis = Uhat
            M = (Uhat.T @ output) @ VTinvS
            self.A_rom = M @ (U1.T @ Uhat)
            self.B_rom = M @ U2.T
        else:
            OV = output @ VTinvS
            self.A = OV @ U1.T
            self.B = OV @ U2.T