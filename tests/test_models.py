"""Sanity tests for the Matrix / PSDMatrix / DiagonalMatrix / wrapper helpers."""

import pytest
import torch

import bside


# ---------------------------------------------------------------------------
# Matrix
# ---------------------------------------------------------------------------

def test_matrix_round_trip_through_mask():
    default = torch.eye(3)
    mask = torch.tensor([[True, False, True], [False, True, False], [True, False, True]])
    indices = torch.arange(int(mask.sum()))
    M = bside.Matrix(default=default, mask=mask, indices=indices)

    assert M.pdim == int(mask.sum())
    # initial val recovers the default
    assert torch.allclose(M.val, default)

    new_params = torch.arange(int(mask.sum()), dtype=torch.float32) + 10.0
    M.update(new_params)
    assert torch.allclose(M.val[mask], new_params[indices])
    # Off-mask entries stayed at the default values
    assert torch.allclose(M.val[~mask], default[~mask])


def test_matrix_no_mask_update_is_no_op():
    M = bside.Matrix(torch.eye(2))
    M.update(torch.tensor([5.0, 6.0]))  # mask is None -> ignored
    assert torch.allclose(M.val, torch.eye(2))


def test_squared_matrix_squares_params():
    default = torch.zeros(2, 2)
    mask = torch.eye(2, dtype=torch.bool)
    indices = torch.arange(2)
    M = bside.SquaredMatrix(default=default, mask=mask, indices=indices)
    M.update(torch.tensor([3.0, -4.0]))
    diag = torch.diagonal(M.val)
    assert torch.allclose(diag, torch.tensor([9.0, 16.0]))


def test_exponential_matrix_applies_matrix_exp():
    default = torch.tensor([[0.0, 1.0], [-1.0, 0.0]])
    M = bside.ExponentialMatrix(default=default)
    M.update()
    expected = torch.linalg.matrix_exp(default)
    assert torch.allclose(M.val, expected)


# ---------------------------------------------------------------------------
# PSDMatrix
# ---------------------------------------------------------------------------

def test_psdmatrix_dense_and_sqrt_consistency():
    A = torch.tensor([[2.0, 0.5], [0.5, 1.0]])
    M = bside.PSDMatrix(A)
    assert torch.allclose(M.val, A)
    # Cholesky factor recovers the matrix
    L = M.sqrt
    assert torch.allclose(L @ L.T, A, atol=1e-6)
    # Inverse via Cholesky inverse matches torch.linalg.inv
    assert torch.allclose(M.inv, torch.linalg.inv(A), atol=1e-5)


def test_psdmatrix_sqrt_only_construction():
    L = torch.tensor([[2.0, 0.0], [0.5, 1.0]])
    M = bside.PSDMatrix(default_sqrt=L)
    assert torch.allclose(M.sqrt, L)
    assert torch.allclose(M.val, L @ L.T)


def test_psdmatrix_rejects_upper_triangular_sqrt():
    L = torch.tensor([[1.0, 0.5], [0.0, 1.0]])
    with pytest.raises(ValueError):
        bside.PSDMatrix(default_sqrt=L)


# ---------------------------------------------------------------------------
# DiagonalMatrix
# ---------------------------------------------------------------------------

def test_diagonal_matrix_sqrt_and_inv_are_diagonal_only():
    D = torch.diag(torch.tensor([4.0, 9.0, 16.0]))
    M = bside.DiagonalMatrix(D)
    sqrt = M.sqrt
    inv = M.inv
    assert torch.allclose(torch.diagonal(sqrt), torch.tensor([2.0, 3.0, 4.0]))
    assert torch.allclose(torch.diagonal(inv), torch.tensor([0.25, 1.0 / 9.0, 1.0 / 16.0]))
    # Off diagonals are zero
    assert torch.allclose(sqrt - torch.diag(torch.diagonal(sqrt)), torch.zeros_like(sqrt))
    assert torch.allclose(inv - torch.diag(torch.diagonal(inv)), torch.zeros_like(inv))


def test_diagonal_matrix_rejects_non_diagonal_default():
    with pytest.raises(ValueError):
        bside.DiagonalMatrix(torch.tensor([[1.0, 0.5], [0.5, 1.0]]))


# ---------------------------------------------------------------------------
# IdentityModel / LinearModel / AdditiveModel composition
# ---------------------------------------------------------------------------

def test_identity_model_returns_input():
    m = bside.IdentityModel(dim=3)
    x = torch.tensor([1.0, 2.0, 3.0])
    assert torch.allclose(m(x), x)


def test_additive_model_sample_uses_independent_noise_per_particle():
    A = bside.Matrix(torch.eye(2))
    lm = bside.LinearModel(A)
    lg = bside.LinearGaussianModel(model=lm, noise_cov=bside.PSDMatrix(torch.eye(2)))
    particles = torch.zeros(5, 2)
    samples = lg.sample(particles)
    # Each row should be different (with overwhelming probability) because we
    # draw a fresh noise sample per particle.
    assert not torch.allclose(samples[0], samples[1])
    # Mean of many samples ~ 0
    big = lg.sample(torch.zeros(10_000, 2))
    assert torch.allclose(big.mean(dim=0), torch.zeros(2), atol=0.1)


def test_linear_gaussian_model_parameters_are_discoverable():
    """Parameter registration must work after the refactor (no __dict__.update trick)."""
    A_mat = bside.Matrix(
        default=torch.eye(2),
        mask=torch.ones(2, 2, dtype=torch.bool),
        indices=torch.arange(4),
    )
    Q = bside.PSDMatrix(torch.eye(2))
    lg = bside.LinearGaussianModel(model=bside.LinearModel(A_mat), noise_cov=Q)
    params = list(lg.parameters())
    assert len(params) == 1  # only A_mat has learnable params
    assert params[0] is A_mat.params


# ---------------------------------------------------------------------------
# SSM simulation: {predict, measure} x {process noise off, on}
# ---------------------------------------------------------------------------

def _noisy_ssm(q=0.04, r=0.01):
    A = 0.9 * torch.eye(2)
    dynamics = bside.LinearGaussianModel(model=bside.LinearModel(bside.Matrix(A)), noise_cov=q * torch.eye(2))
    observations = bside.LinearGaussianModel(model=bside.LinearModel(bside.Matrix(torch.tensor([[1.0, 0.0]]))),
                                             noise_cov=torch.tensor([[r]]))
    return bside.SSM(xdim=2, ydim=1, dynamics=dynamics, observations=observations), A


def test_predict_without_process_noise_is_deterministic_and_noiseless():
    ssm, A = _noisy_ssm()
    x0 = torch.tensor([1.0, -1.0])
    x, y = ssm.predict(x0, T=5, return_x=True)
    expected = torch.stack([torch.linalg.matrix_power(A, k) @ x0 for k in range(1, 6)])
    assert torch.allclose(x, expected)
    assert torch.allclose(y, x[:, :1])                       # no measurement noise


def test_predict_with_process_noise_samples_states_but_not_measurements():
    torch.manual_seed(0)
    ssm, A = _noisy_ssm(q=0.04)
    x, y = ssm.predict(torch.zeros(4000, 2), T=2, return_x=True, process_noise=True)
    increments = x[:, 1] - x[:, 0] @ A.T
    assert torch.allclose(increments.var(0), torch.full((2,), 0.04), rtol=0.1)
    assert torch.allclose(y, x[..., :1])                     # still no measurement noise


def test_measure_without_process_noise_adds_only_measurement_noise():
    torch.manual_seed(0)
    ssm, A = _noisy_ssm(r=0.01)
    x0 = torch.tensor([1.0, -1.0]).expand(4000, 2)
    x, y = ssm.measure(x0, T=3, return_x=True)
    assert torch.allclose(x, ssm.predict(x0, T=3, return_x=True)[0])   # deterministic states
    assert abs((y - x[..., :1]).var().item() - 0.01) < 0.001


def test_measure_with_process_noise_adds_both():
    torch.manual_seed(0)
    ssm, A = _noisy_ssm(q=0.04, r=0.01)
    x, y = ssm.measure(torch.zeros(4000, 2), T=2, return_x=True, process_noise=True)
    increments = x[:, 1] - x[:, 0] @ A.T
    assert torch.allclose(increments.var(0), torch.full((2,), 0.04), rtol=0.1)
    assert abs((y - x[..., :1]).var().item() - 0.01) < 0.001


def test_batched_measure_draws_independent_noise_per_trajectory():
    ssm, _ = _noisy_ssm()
    y = ssm.measure(torch.zeros(3, 2), T=4)
    assert not torch.allclose(y[0], y[1])


def test_process_noise_requires_a_noise_model():
    ssm = bside.SSM(xdim=2, ydim=2, dynamics=bside.LinearModel(bside.Matrix(torch.eye(2))))
    with pytest.raises(ValueError):
        ssm.measure(torch.zeros(2), T=3, process_noise=True)


def test_fixed_psdmatrix_update_preserves_cholesky_cache():
    Q = bside.PSDMatrix(torch.tensor([[2.0, 0.5], [0.5, 1.0]]))
    L = Q.sqrt
    inv = Q.inv
    Q.update(torch.tensor([1.0, 2.0]))  # mask is None -> cache preserved
    assert Q._sqrt_up_to_date and Q._sqrt_val is L
    assert Q._inv_up_to_date and Q._inv_val is inv


def test_psdmatrix_setters_update_shape_and_diagonal_rejects_non_diag_sqrt():
    Sigma = bside.CholeskyMatrix(torch.eye(2), mask=torch.eye(2, dtype=torch.bool), indices=torch.arange(2))
    Sigma.update(torch.zeros(4, 2))
    assert Sigma.shape == (4, 2, 2)

    with pytest.raises(ValueError):
        bside.DiagonalMatrix(default_sqrt=torch.tensor([[1.0, 0.0], [0.5, 1.0]]))

    D = bside.DiagonalMatrix(default_sqrt=torch.diag(torch.tensor([2.0, 3.0])))
    assert torch.allclose(torch.diagonal(D.inv), torch.tensor([0.25, 1.0 / 9.0]))


def test_linear_model_indices_and_predict_batched_inputs():
    A = bside.Matrix(torch.eye(2), mask=torch.eye(2, dtype=torch.bool), indices=torch.tensor([0, 1]))
    B = bside.Matrix(torch.ones(2, 1), mask=torch.ones(2, 1, dtype=torch.bool), indices=torch.tensor([2, 3]))
    m = bside.LinearModel(A, B)
    assert torch.equal(m.indices, torch.tensor([0, 1, 2, 3]))

    with pytest.raises(ValueError):
        m.predict(torch.zeros(2), u=torch.ones(1), T=3)

    x0 = torch.randn(3, 2)
    u = torch.randn(3, 5, 1)
    batched = m.predict(x0, u=u, T=5)
    for b in range(3):
        assert torch.allclose(batched[b], m.predict(x0[b], u=u[b], T=5))


def test_data_trajectories_without_inputs_and_reiterable():
    d1 = bside.Data(y=torch.randn(8, 2))
    d2 = bside.Data(y=torch.randn(10, 2))
    dt = bside.DataTrajectories(batch=[d1, d2])
    assert dt.udim == 0
    assert isinstance(dt.max_length, int) and dt.max_length == 10
    assert isinstance(dt.min_length, int) and dt.min_length == 8
    assert dt[0].u is None and dt[0:1].u is None and dt[2:2].y is None
    assert len(list(dt)) == 2
    assert len(list(dt)) == 2  # re-iterable


def test_subspace_encoder_backward_with_linear_submodels_and_no_inputs():
    obs = bside.LinearModel(bside.Matrix(torch.eye(2), mask=torch.ones(2, 2, dtype=torch.bool), indices=torch.arange(4)))
    dyn = bside.LinearModel(
        bside.Matrix(0.9 * torch.eye(2), mask=torch.ones(2, 2, dtype=torch.bool), indices=torch.arange(4)),
        bside.Matrix(torch.ones(2, 1)),
    )
    enc = bside.SubspaceEncoder(xdim=2, ydim=2, udim=1, num_y_hist=3, num_u_hist=3, dynamics=dyn, observations=obs)
    d1 = bside.Data(y=torch.randn(10, 2), u=torch.randn(10, 1))
    d2 = bside.Data(y=torch.randn(8, 2), u=torch.randn(8, 1))
    loss = enc._loss(5, bside.DataTrajectories(batch=[d1, d2]), torch.nn.MSELoss())
    loss.backward()
    assert all(p.grad is not None for p in enc.encoder.parameters())

    # Works without control inputs (u=None)
    enc_nou = bside.SubspaceEncoder(xdim=2, ydim=2, udim=0, num_y_hist=3, num_u_hist=0)
    out = enc_nou(bside.Data(y=torch.randn(9, 2)), T=4)
    assert out.shape == (6, 2)
