import numpy as np
import copy
import torch
from torch import Tensor
from typing import Tuple, Self, Iterator, List

from numpy import ndarray

class Data:

    """
    NOTE: ``y`` and ``u`` are assumed aligned at the same time indices (required
    by ``Filter.filter`` and ``SSM.measure``).  Asynchronous control/observation
    timing is deferred — see ``docs/design-notes.md`` (Data layer section).

    A class for storing data in the form of a PyTorch tensor.
    
    Attributes
    ----------
    y: Tensor
        The state data.
    u: Optional[Tensor]
        The control input data. None if no control input is available.
    ydim: int
        The state dimension of the data.
    udim: int
        The control input dimension of the data. 0 if no control input is available.
    size: int
        The number of samples in the data.

    Methods
    -------
    __iter__()
        Return an iterator over the data.
    __len__()
        Return the length of the y tensor.
    __getitem__(index)
        Allow indexing into the y tensor and the u tensor if available.
    __repr__()
        Return a string representation of the Data object.
    """

    def __init__(
        self,
        y: Tensor | ndarray | None = None,
        u: Tensor | ndarray | None = None,
        mask: Tensor | ndarray | None = None
    ) -> None:        
        
        """
        Parameters
        ----------
        y: Tensor | ndarray | None = None, optional
            The state data, by default None
        u: Tensor | ndarray | None = None, optional
            The control input data, by default None
        mask: Tensor | ndarray | None = None, optional
            Shape ``(..., T)``: 1 where a measurement is available at that time
            point, 0 where it is not (irregular sampling on a regular grid).  The
            values of ``y`` at unavailable times are ignored.  If omitted, rows of
            ``y`` containing NaN are treated as unavailable.
        
        Raises
        ------
        TypeError
            If y or u are not PyTorch tensors or numpy arrays.
        ValueError
            If the control input data is provided without the state data.    
        """

        if y is not None:
            if not isinstance(y, torch.Tensor) and not isinstance(y, ndarray):
                raise TypeError("y must be a PyTorch tensor or a numpy array.")
            self.y = torch.tensor(y, dtype=torch.get_default_dtype()) if isinstance(y, ndarray) else y

            if self.y.ndim == 1:
                self.y = self.y[...,None]
            
            # Layout is (..., T, ydim): an optional leading batch of equal-length
            # trajectories, then time, then the observation dimension.
            self.ydim = self.y.shape[-1]
            self.size = self.y.shape[-2]

            if u is not None:
                if not isinstance(u, torch.Tensor) and not isinstance(u, ndarray):
                    raise TypeError("u must be a PyTorch tensor or a numpy array.")
                
                self.u = torch.tensor(u, dtype=torch.get_default_dtype()) if isinstance(u, ndarray) else u

                if self.u.ndim == 1:
                    self.u = self.u.unsqueeze(1)
                self.udim = self.u.shape[-1]
                if self.u.shape[-2] != self.size:
                    raise ValueError("There must be the same number of samples in the state and control input data.")
            else:
                self.u = None
                self.udim = 0
            if mask is not None:
                mask = torch.as_tensor(mask, dtype=torch.bool, device=self.y.device)
                if mask.shape != self.y.shape[:-1]:
                    raise ValueError(f"`mask` must have shape {tuple(self.y.shape[:-1])}, got {tuple(mask.shape)}.")
            self._mask = mask
        elif u is not None:
            raise ValueError("The control input cannot be provided without the state data.")
        else:
            self.y = None
            self.u = None
            self.ydim = 0
            self.udim = 0
            self.size = 0
            self._mask = None

    def __iter__(
        self
    ) -> Iterator[Tensor] | Iterator[Tuple[Tensor, Tensor]]:

        """
        Return an iterator over a combined tuple of (y, u) if u is available,

        Returns
        -------
        Iterator[Tensor] | Iterator[Tuple[Tensor, Tensor]]:
            An iterator over the data.
        """

        if self.y is None:
            return iter([])
        elif self.u is None:
            return iter(self.y)
        else:
            return iter(zip(self.y, self.u))

    def __len__(
        self
    ) -> int:
        
        """
        Return the length of the y tensor.

        Returns
        -------
        int
            The number of samples in the data.
        """

        return self.size

    @property
    def mask(
        self
    ) -> Tensor | None:
        """Boolean ``(..., T)``: True where a measurement is available."""

        if self._mask is not None:
            return self._mask
        if self.y is None:
            return None
        return ~torch.isnan(self.y).any(-1)

    @property
    def batch_shape(
        self
    ) -> torch.Size:
        """Leading batch dimensions of ``y`` (empty for a single trajectory)."""

        return torch.Size() if self.y is None else self.y.shape[:-2]

    def to(
        self,
        *args,
        **kwargs,
    ) -> "Data":
        """Move / cast ``y`` and ``u`` (and move ``mask`` to the same device, keeping bool dtype)."""

        if self.y is None:
            return Data()
        y = self.y.to(*args, **kwargs)
        u = None if self.u is None else self.u.to(*args, **kwargs)
        mask = None if self._mask is None else self._mask.to(device=y.device)
        return Data(y=y, u=u, mask=mask)

    def __getitem__(
        self, 
        index: int | slice
    ) -> Self:

        """
        Allow indexing into the y tensor and the u tensor if available.
        
        Parameters
        ----------
        index: int | slice
            The index or slice to be used for indexing.
        
        Returns
        -------
        Self
            The indexed data.

        Raises
        ------
        ValueError
            If the Data object is empty.
        """

        if self.y is None:
            raise ValueError("Cannot index an empty Data object.")
        elif self.u is None:
            return Data(self.y[index], mask=None if self._mask is None else self._mask[index])
        else:
            return Data(self.y[index], self.u[index], mask=None if self._mask is None else self._mask[index])
            
    def __repr__(
        self
    ) -> str:
        
        """
        Return a string representation of the Data object.

        Returns
        -------
        str
            A string representation of the Data object.
        """

        return f"Data(y={self.y},\n u={self.u})"

class DataTrajectories:

    """
    A class for storing trajectory data in the form of a PyTorch tensor.

    Attributes
    ----------
    y: Tensor
        The state data.
    u: Tensor
        The control input data.
    ydim: int
        The state dimension of the data.
    udim: int
        The control input dimension of the data.
    num_traj: int
        The number of trajectories in the dataset.
    traj_lengths: Tensor
        The lengths of the trajectories in the dataset.
    max_length: int
        The length of the longest trajectory in the dataset.
    min_length: int
        The length of the shortest trajectory in the dataset.
    start_indices: Tensor
        The start indices of the trajectories in the dataset.
    end_indices: Tensor
        The end indices of the trajectories in the dataset.
    index: int
        The current index of the trajectory iterator.

    Methods
    -------
    _init_from_filename(filename)
        Initialize the dataset from a file.
    _init_from_batch(batch)
        Initialize the dataset from a batch of Data objects.
    _build_slices_from_indices(traj_indices)
        Build slices from trajectory indices.
    partition_trajectories(T, history_length=1)
        Partition the trajectories into shorter trajectories to allow for batching.
    __iter__()
        Return an iterator over the dataset.
    __next__()
        Return the next trajectory in the dataset.
    __getitem__(index)
        Allow indexing into the dataset.
    __len__()
        Return the number of trajectories in the dataset.
    """

    def __init__(
        self,
        filename: str = None,
        batch: List[Data] = None
    ) -> None:
        
        """
        Parameters
        ----------
        filename: str, optional
            The filename of the dataset, by default None
        batch: List[Data], optional
            A list of Data objects, by default None

        Raises
        ------
        ValueError
            If both a filename and a batch are provided.
            If neither a filename nor a batch are provided.
        """

        if filename is not None and batch is not None:
            raise ValueError("Either a filename or a batch must be provided, but not both.")
        elif filename is None and batch is None:
            raise ValueError("Either a filename or a batch must be provided.")
        
        if filename is not None:
            self._init_from_filename(filename)
        elif batch is not None:
            self._init_from_batch(batch)

        self.norm = False
        self.y_mean = torch.tensor(0.)
        self.y_std = torch.tensor(1.)
        self.u_mean = torch.tensor(0.)
        self.u_std = torch.tensor(1.)

        self.index = 0

    def to(
        self,
        *args,
        **kwargs,
    ) -> "DataTrajectories":
        """Return a shallow copy with trajectory tensors moved / cast to the target device/dtype."""

        new = copy.copy(self)
        new.y = self.y.to(*args, **kwargs)
        new.u = None if self.u is None else self.u.to(*args, **kwargs)
        new.y_mean = self.y_mean.to(*args, **kwargs)
        new.y_std = self.y_std.to(*args, **kwargs)
        new.u_mean = self.u_mean.to(*args, **kwargs)
        new.u_std = self.u_std.to(*args, **kwargs)
        dev = new.y.device
        new.start_indices = self.start_indices.to(device=dev)
        new.end_indices = self.end_indices.to(device=dev)
        new._traj_lengths = self._traj_lengths.to(device=dev)
        return new


    def _init_from_filename(
        self,
        filename: str
    ) -> None: 
        
        """
        Initialize the dataset from a file.

        Parameters
        ----------
        filename: str
            The filename of the dataset.
        """
        
        data = np.load(filename)
        self.y = torch.tensor(data['cores'], dtype=torch.float32)
        self.u = torch.tensor(data['labels'], dtype=torch.float32)

        if self.u.ndim == 1:
            self.u = self.u[...,None]

        self.ydim = self.y.shape[1]
        self.udim = self.u.shape[1]

        # Extract frame numbers from paths
        frame_numbers = torch.tensor([int(ii.split("/")[-1].split(".")[0]) for ii in data["paths"]])

        self.start_indices = torch.where(frame_numbers == 0)[0]
        self.end_indices = torch.cat((self.start_indices[1:], torch.tensor([self.y.shape[0]])))

        self._set_traj_from_indices()

    def _init_from_batch(
        self,
        batch: List[Data]
    ) -> None:
        
        """
        Initialize the dataset from a list of Data objects.

        Parameters
        ----------
        batch: List[Data]
            A list of Data objects.
        """
        
        self.y = torch.cat([data.y for data in batch], dim=0)
        self.u = torch.cat([data.u for data in batch], dim=0) if batch[0].u is not None else None

        self.ydim = self.y.shape[1]
        self.udim = self.u.shape[1] if self.u is not None else 0

        self.num_traj = len(batch)
        self.traj_lengths = torch.tensor([data.size for data in batch])

        self._set_indices_from_traj()

    def _set_indices_from_traj(
        self
    ) -> None:
            
        """
        Set `start_indices` and `end_indices` from `traj_lengths`.
        """
        
        self.end_indices = torch.cumsum(self.traj_lengths, dim=0)
        self.start_indices = torch.cat((torch.zeros(1,dtype=int), self.end_indices[:-1]))

    def _set_traj_from_indices(
        self
    ) -> None:
            
        """
        Set `num_traj` and `traj_lengths` from `start_indices` and `end_indices`.
        """
        
        self.num_traj = len(self.start_indices)
        self.traj_lengths = self.end_indices - self.start_indices
    
    def _build_slices_from_indices(
        self,
        traj_indices: Tensor
    ) -> List[slice]:
        
        """
        Build slices from trajectory indices.

        Parameters
        ----------
        traj_indices: Tensor
            The trajectory indices.

        Returns
        -------
        List[slice]
            A list of slices with starts and stops corresponding to the traj_indices.
        """

        return [slice(traj_indices[i], traj_indices[i+1]) for i in range(len(traj_indices)-1)]
    
    def normalize(
        self
    ) -> None:

        """
        Normalizes the data. If the data is already normalized, this function does nothing.
        """  

        if not self.norm:
            self.y_mean = self.y.mean(dim=0)
            self.y_std = self.y.std(dim=0)
            self.y = (self.y - self.y_mean) / self.y_std
            if self.u is not None:
                self.u_mean = self.u.mean(dim=0)
                self.u_std = self.u.std(dim=0)
                self.u = (self.u - self.u_mean) / self.u_std
            self.norm = True

    def unnormalize(
        self
    ) -> None:
        
        """
        Unnormalizes the data. If the data is not normalized, this function does nothing.
        """
        
        if self.norm:
            self.y = self.y * self.y_std + self.y_mean
            if self.u is not None:
                self.u = self.u * self.u_std + self.u_mean
            self.norm = False

    def partition_trajectories(
        self,
        T: int,
        history_length: int = 1
    ) -> Self:
        
        """
        Partition the trajectories into shorter trajectories to allow for batching.
        
        Parameters
        ----------
        T: int
            The length of the new trajectories.
        history_length: int, optional
            The length of the history to be included in each new trajectory, by default 1
        
        Returns
        -------
        Type[Self]
            The partitioned dataset.

        Raises
        ------
        ValueError
            If the history length is greater than or equal to the minimum trajectory length.
        """

        if history_length >= self.min_length:
            raise ValueError(f"History length {history_length} is greater than or equal to the minimum trajectory length {self.min_length}.")
        
        new_data = copy.copy(self)

        # No changes are needed if the trajectories are already shorter than T + history_length
        if self.max_length > T + history_length:
            new_data.start_indices = torch.cat([
                torch.arange(
                    self.start_indices[ii], 
                    self.end_indices[ii]-history_length, 
                    T
                ) for ii in range(self.num_traj)
            ])

            new_data.end_indices = torch.cat([
                torch.cat((
                    torch.arange(
                        min(self.start_indices[ii]+history_length+T, self.end_indices[ii]),
                        self.end_indices[ii],
                        T
                        ), 
                    torch.tensor([self.end_indices[ii]])
                )) for ii in range(self.num_traj)
            ])
            
            new_data._set_traj_from_indices()

        return new_data


    def __iter__(
        self
    ) -> Self:
        
        """
        Return an iterator over the dataset.

        Returns
        -------
        Self
            An iterator over the dataset.
        """
                
        self.index = 0
        return self
    
    def __next__(
        self
    ) -> Data:
        
        """
        Return the next trajectory in the dataset.

        Returns
        -------
        Data
            The next trajectory in the dataset.

        Raises
        ------
        StopIteration
            If the end of the dataset is reached.
        """
        
        if self.index < self.num_traj:
            result = self[self.index]
            self.index += 1
            return result
        else:
            raise StopIteration
    
    def __getitem__(
        self,
        index: int | slice
    ) -> Data:
        
        """
        Allow indexing into the dataset.

        Parameters
        ----------
        index: int | slice
            The index or slice to be used for indexing.

        Returns
        -------
        Data
            The indexed data.

        Raises
        ------
        TypeError
            If the index is not an integer or a slice.
        """
        
        if isinstance(index, int):
            y = self.y[self.start_indices[index]:self.end_indices[index]]
            u = self.u[self.start_indices[index]:self.end_indices[index]] if self.u is not None else None
            return Data(y, u)
        elif isinstance(index, slice):
            # convert the trajectory slice into a range of trajectory indices
            traj_indices = range(*index.indices(self.num_traj))
            if not traj_indices:
                return Data()
            # convert trajectory indices into data indices
            data_indices = torch.cat([torch.arange(
                self.start_indices[idx], 
                self.end_indices[idx]
                ) for idx in traj_indices])
            y = self.y[data_indices]
            u = self.u[data_indices] if self.u is not None else None
            return Data(y, u)
        else:
            raise TypeError("Invalid argument type.")        

    def __len__(
        self
    ) -> int:
        
        """
        Return the number of trajectories in the dataset.
        
        Returns
        -------
        int
            The number of trajectories in the dataset.
        """
        
        return self.num_traj
    
    @property
    def traj_lengths(
        self
    ) -> Tensor:
        
        """
        Return the lengths of the trajectories in the dataset.
        
        Returns
        -------
        Tensor
            The lengths of the trajectories in the dataset.
        """
        
        return self._traj_lengths
    
    @traj_lengths.setter
    def traj_lengths(
        self,
        value: Tensor
    ) -> None:
        
        """
        Set the lengths of the trajectories in the dataset and updates the max and min lengths variables.

        Parameters
        ----------
        value: Tensor
            The lengths of the trajectories in the dataset.
        """
        
        self._traj_lengths = value
        self._max_length = int(value.max().item())
        self._min_length = int(value.min().item())
    
    @property
    def max_length(
        self
    ) -> int:
        
        """
        Return the length of the longest trajectory in the dataset.
        
        Returns
        -------
        int
            The length of the longest trajectory in the dataset.
        """
        
        return self._max_length
    
    @max_length.setter
    def max_length(
        self,
        value: int
    ) -> None:
        
        """
        Settter for max_length.
        
        Parameters
        ----------
        value: int
            The maximum trajectory length.
            
        Raises
        ------
        AttributeError
            The maximum trajectory length depends on the data and cannot be set.
        """
        
        raise AttributeError("The maximum trajectory length cannot be set.")
    
    @property
    def min_length(
        self
    ) -> int:
        
        """
        Return the length of the shortest trajectory in the dataset.
        
        Returns
        -------
        int
            The length of the shortest trajectory in the dataset.
        """
        
        return self._min_length
    
    @min_length.setter
    def min_length(
        self,
        value: int
    ) -> None:
        
        """
        Setter for min_length.

        Parameters
        ----------
        value: int
            The minimum trajectory length.

        Raises
        ------
        AttributeError
            The minimum trajectory length depends on the data and cannot be set.
        """
        
        raise AttributeError("The minimum trajectory length cannot be set.")
    