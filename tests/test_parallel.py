"""Parallel-in-time Kalman filter / RTS smoother and data masks."""

import pytest
import torch

import bside


def _ssm_with_inputs():
    dt = 0.1
    A = torch.linalg.matrix_exp(torch.tensor([[0.0, 1.0], [-9.81, 0.0]]) * dt)
    dynamics = bside.LinearGaussianModel(
        model=bside.LinearModel(bside.Matrix(A), bside.Matrix(torch.tensor([[0.0], [dt]]))),
        noise_cov=1e-2 * torch.eye(2),
    )
    observations = bside.LinearGaussianModel(model=bside.LinearModel(bside.Matrix(torch.tensor([[1.0, 0.0]]))),
                                             noise_cov=torch.tensor([[0.01]]))
    return bside.SSM(xdim=2, ydim=1, dynamics=dynamics, observations=observations)


def _stack(history, batch):
    return (torch.stack([h.mean.expand(*batch, 2) for h in history]),
            torch.stack([h.cov.expand(*batch, 2, 2) for h in history]))


@pytest.mark.parametrize("y0", [False, True])
@pytest.mark.parametrize("batch", [(), (3,)])
def test_parallel_matches_sequential(y0, batch):
    ssm = _ssm_with_inputs()
    init = bside.FilteringDistribution(mean=torch.tensor([1.0, 0.0]), cov=0.1 * torch.eye(2))
    T = 40
    mask = torch.ones(*batch, T, dtype=torch.bool)
    mask[..., 5] = False
    data = bside.Data(y=torch.randn(*batch, T, 1), u=torch.randn(*batch, T, 1), mask=mask)

    h_seq, ll_seq = bside.KalmanFilter(ssm).filter(data, init, y0=y0, return_history=True, compute_log_prob=True)
    h_par, ll_par = bside.ParallelKalmanFilter(ssm).filter(data, init, y0=y0, return_history=True, compute_log_prob=True)
    assert len(h_seq) == len(h_par)
    for a, b in zip(_stack(h_seq, batch), _stack(h_par, batch)):
        assert torch.allclose(a, b, atol=1e-4)
    assert torch.allclose(ll_seq, ll_par, atol=1e-2)

    s_seq = bside.RTSSmoother(ssm).smooth(h_seq, u=data.u)
    s_par = bside.ParallelRTSSmoother(ssm).smooth(h_par, u=data.u)
    for a, b in zip(_stack(s_seq, batch), _stack(s_par, batch)):
        assert torch.allclose(a, b, atol=1e-4)


def test_mask_and_nan_rows_agree(linear_gaussian_ssm, linear_gaussian_data):
    y = linear_gaussian_data["data"].y.clone()
    mask = torch.rand(y.shape[0]) > 0.3
    init = linear_gaussian_data["init_dist"]
    kf = bside.KalmanFilter(linear_gaussian_ssm)

    _, ll_mask = kf.filter(bside.Data(y=y, mask=mask), init, compute_log_prob=True)
    y_nan = y.clone()
    y_nan[~mask] = float('nan')
    _, ll_nan = kf.filter(bside.Data(y=y_nan), init, compute_log_prob=True)
    _, ll_full = kf.filter(bside.Data(y=y), init, compute_log_prob=True)

    assert torch.allclose(ll_mask, ll_nan)
    assert not torch.allclose(ll_mask, ll_full)  # masked rows really are skipped


def test_cholesky_matrix_is_always_positive_definite():
    Sigma = bside.CholeskyMatrix(torch.eye(3), mask=torch.tril(torch.ones(3, 3, dtype=torch.bool)),
                                 indices=torch.arange(6))
    for _ in range(5):
        Sigma.update(torch.randn(6))
        assert torch.linalg.eigvalsh(Sigma.val).min() > 0
        assert torch.allclose(Sigma.sqrt @ Sigma.sqrt.mT, Sigma.val, atol=1e-5)
    assert torch.allclose(bside.CholeskyMatrix(2 * torch.eye(2)).val, 2 * torch.eye(2))


def test_parallel_blelloch_long_sequence_and_float64():
    """Exercise the work-efficient Blelloch scan branch (T > 1500) in float64."""

    A = torch.tensor([[0.95, 0.1], [-0.1, 0.92]], dtype=torch.float64)
    B = torch.tensor([[0.0], [0.1]], dtype=torch.float64)
    Q = 0.02 * torch.eye(2, dtype=torch.float64)
    C = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    R = torch.tensor([[0.05]], dtype=torch.float64)
    ssm = bside.SSM(
        2, 1,
        bside.LinearGaussianModel(model=bside.LinearModel(bside.Matrix(A), bside.Matrix(B)), noise_cov=Q),
        bside.LinearGaussianModel(model=bside.LinearModel(bside.Matrix(C)), noise_cov=R),
    )
    init = bside.FilteringDistribution(
        mean=torch.tensor([1.0, 0.0], dtype=torch.float64),
        cov=0.1 * torch.eye(2, dtype=torch.float64),
    )
    T = 1601  # odd length > 1500 to test both Blelloch odd-length interleaving and single-LU op
    data = bside.Data(y=torch.randn(T, 1, dtype=torch.float64), u=torch.randn(T, 1, dtype=torch.float64))

    h_seq, ll_seq = bside.KalmanFilter(ssm).filter(data, init, return_history=True, compute_log_prob=True)
    h_par, ll_par = bside.ParallelKalmanFilter(ssm).filter(data, init, return_history=True, compute_log_prob=True)
    assert torch.allclose(ll_seq, ll_par, atol=1e-8)
    assert torch.allclose(h_seq[-1].mean, h_par[-1].mean, atol=1e-10)
    assert torch.allclose(h_seq[-1].cov, h_par[-1].cov, atol=1e-10)

    s_seq = bside.RTSSmoother(ssm).smooth(h_seq, u=data.u)
    s_par = bside.ParallelRTSSmoother(ssm).smooth(h_par, u=data.u)
    assert torch.allclose(s_seq[0].mean, s_par[0].mean, atol=1e-9)
    assert torch.allclose(s_seq[0].cov, s_par[0].cov, atol=1e-9)


def test_parallel_hessian_and_single_step_smoother():
    A_mat = bside.Matrix(torch.tensor([[0.9, 0.1], [-0.1, 0.9]], dtype=torch.float64),
                         mask=torch.ones(2, 2, dtype=torch.bool), indices=torch.arange(4))
    ssm = bside.SSM(
        2, 1,
        bside.LinearGaussianModel(model=bside.LinearModel(A_mat), noise_cov=0.05 * torch.eye(2, dtype=torch.float64)),
        bside.LinearGaussianModel(
            model=bside.LinearModel(bside.Matrix(torch.tensor([[1.0, 0.0]], dtype=torch.float64))),
            noise_cov=torch.tensor([[0.05]], dtype=torch.float64),
        ),
    )
    init = bside.FilteringDistribution(mean=torch.zeros(2, dtype=torch.float64), cov=torch.eye(2, dtype=torch.float64))
    data = bside.Data(y=torch.randn(30, 1, dtype=torch.float64))
    post = bside.Posterior(bside.ParallelKalmanFilter(ssm), data, init)
    cov = bside.laplace_covariance(post, torch.tensor([0.9, 0.1, -0.1, 0.9], dtype=torch.float64))
    assert cov.shape == (4, 4) and torch.isfinite(cov).all()

    # Single-step smoother history and batched smoother with unbatched u
    smoothed, gains = bside.ParallelRTSSmoother(ssm).smooth([init], return_gains=True)
    assert len(smoothed) == 1 and gains == []

    ssm_u = _ssm_with_inputs()
    hist = [bside.FilteringDistribution(mean=torch.randn(3, 2), cov=0.1 * torch.eye(2)) for _ in range(10)]
    u_unbatched = torch.randn(10, 1)
    s_par = bside.ParallelRTSSmoother(ssm_u).smooth(hist, u=u_unbatched)
    s_seq = bside.RTSSmoother(ssm_u).smooth(hist, u=u_unbatched)
    assert torch.allclose(s_par[0].mean, s_seq[0].mean, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_filters_and_inference_run_on_cuda():
    dev = torch.device("cuda")
    # Build on CPU and move via .to(cuda) to verify end-to-end device transfer.
    A = bside.Matrix(0.9 * torch.eye(2), mask=torch.eye(2, dtype=torch.bool), indices=torch.arange(2))
    Q = bside.CholeskyMatrix(0.1 * torch.eye(2), mask=torch.eye(2, dtype=torch.bool), indices=torch.tensor([2, 2]))
    ssm = bside.SSM(
        2, 2,
        bside.LinearGaussianModel(model=bside.LinearModel(A), noise_cov=Q),
        bside.LinearGaussianModel(model=bside.IdentityModel(2), noise_cov=0.1 * torch.eye(2)),
    ).to(dev)
    init = bside.FilteringDistribution(mean=torch.zeros(2), cov=torch.eye(2)).to(dev)
    with torch.no_grad():
        data = bside.Data(y=ssm.measure(init.mean, T=30))
    assert data.y.device.type == "cuda"

    for flt in (bside.KalmanFilter(ssm), bside.ParallelKalmanFilter(ssm),
                bside.SquareRootKalmanFilter(ssm), bside.UnscentedKalmanFilter(ssm),
                bside.GaussHermiteFilter(ssm, order=3), bside.ParticleFilter(ssm, n_particles=100)):
        _, ll = flt.filter(data, init, compute_log_prob=True)
        assert ll.device.type == "cuda" and torch.isfinite(ll)

    # IdentityModel (noiseless) observations also work after .to(cuda)
    ssm_id = bside.SSM(2, 2, dynamics=bside.LinearGaussianModel(model=bside.LinearModel(bside.Matrix(0.9 * torch.eye(2))),
                                                                noise_cov=0.1 * torch.eye(2)))
    kf_id = bside.KalmanFilter(ssm_id)
    ssm_id.to(dev)
    _, ll_id = kf_id.filter(data, init, compute_log_prob=True)
    assert ll_id.device.type == "cuda" and torch.isfinite(ll_id)

    post = bside.Posterior(bside.ParallelKalmanFilter(ssm), data, init)
    theta_hat, _ = bside.map_estimate(post, torch.tensor([0.8, 0.8, -1.0], device=dev), n_steps=5)
    assert theta_hat.device.type == "cuda" and torch.isfinite(theta_hat).all()


def test_to_dtype_converts_ssm_data_and_init_dist():
    A = bside.Matrix(0.9 * torch.eye(2), mask=torch.eye(2, dtype=torch.bool), indices=torch.arange(2))
    Q = bside.CholeskyMatrix(0.1 * torch.eye(2))
    ssm = bside.SSM(2, 2, bside.LinearGaussianModel(model=bside.LinearModel(A), noise_cov=Q)).to(torch.float64)
    init = bside.FilteringDistribution(mean=torch.zeros(2), cov=torch.eye(2)).to(torch.float64)
    mask = torch.ones(15, dtype=torch.bool)
    mask[3] = False
    data = bside.Data(y=torch.randn(15, 2), mask=mask).to(torch.float64)
    assert data.y.dtype == torch.float64 and data.mask.dtype == torch.bool
    _, ll = bside.ParallelKalmanFilter(ssm).filter(data, init, compute_log_prob=True)
    assert ll.dtype == torch.float64 and torch.isfinite(ll)
