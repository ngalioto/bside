"""Batched / differentiable posterior, MAP, HMC and process-noise continuation."""

import torch

import bside


def _learnable_A_posterior(linear_gaussian_ssm, linear_gaussian_data, filter_cls=bside.KalmanFilter, **kw):
    A_true = linear_gaussian_ssm.dynamics.mat_x
    A = bside.Matrix(A_true.clone(), mask=torch.ones(2, 2, dtype=torch.bool), indices=torch.arange(4))
    ssm = bside.SSM(xdim=2, ydim=1,
                    dynamics=bside.LinearGaussianModel(model=bside.LinearModel(A),
                                                       noise_cov=linear_gaussian_ssm.dynamics.noise_cov),
                    observations=linear_gaussian_ssm.observations)
    flt = filter_cls(ssm, **kw)
    post = bside.Posterior(flt, linear_gaussian_data["data"], linear_gaussian_data["init_dist"])
    return post, A_true.flatten()


def test_batched_parameters_match_loop(linear_gaussian_ssm, linear_gaussian_data):
    for cls, kw in [(bside.KalmanFilter, {}), (bside.UnscentedKalmanFilter, {})]:
        post, theta = _learnable_A_posterior(linear_gaussian_ssm, linear_gaussian_data, cls, **kw)
        thetas = theta + 0.01 * torch.randn(4, 4)
        batched = post(thetas)
        looped = torch.stack([post(t) for t in thetas])
        assert batched.shape == (4,)
        assert torch.allclose(batched, looped, rtol=1e-4, atol=1e-2)


def test_gradient_matches_finite_difference():
    """Autograd through the Kalman filter agrees with central differences (float64)."""

    torch.set_default_dtype(torch.float64)
    try:
        A = bside.Matrix(torch.tensor([[0.9, 0.1], [-0.2, 0.9]]), mask=torch.ones(2, 2, dtype=torch.bool),
                         indices=torch.arange(4))
        ssm = bside.SSM(xdim=2, ydim=1,
                        dynamics=bside.LinearGaussianModel(model=bside.LinearModel(A), noise_cov=0.01 * torch.eye(2)),
                        observations=bside.LinearGaussianModel(
                            model=bside.LinearModel(bside.Matrix(torch.tensor([[1.0, 0.0]]))),
                            noise_cov=torch.tensor([[0.01]])))
        data = bside.Data(y=torch.randn(30, 1))
        post = bside.Posterior(bside.KalmanFilter(ssm), data,
                               bside.FilteringDistribution(mean=torch.zeros(2), cov=torch.eye(2)))
        theta = torch.tensor([0.9, 0.1, -0.2, 0.9])
        _, grad = post.log_prob_and_grad(theta)
        h = 1e-6
        fd = torch.stack([(post(theta + h * e) - post(theta - h * e)) / (2 * h) for e in torch.eye(4)])
        assert torch.allclose(grad, fd, rtol=1e-5, atol=1e-5)
    finally:
        torch.set_default_dtype(torch.float32)


def _gaussian_target(mean, std):
    return lambda x: (-0.5 * ((x - mean) / std) ** 2).sum(-1)


def test_map_estimate_multistart():
    target = _gaussian_target(torch.tensor([1.0, -2.0]), torch.tensor([1.0, 0.5]))
    theta, trace = bside.map_estimate(target, torch.randn(5, 2), n_steps=300, lr=0.1)
    assert torch.allclose(theta, torch.tensor([1.0, -2.0]).expand(5, 2), atol=1e-2)
    assert trace.shape == (300, 5)


def test_hmc_recovers_gaussian_moments():
    mean, std = torch.tensor([1.0, -2.0]), torch.tensor([1.0, 0.1])
    hmc = bside.HMC(_gaussian_target(mean, std), n_leapfrog=10)
    samples, _ = hmc(torch.zeros(8, 2), n_samples=500, n_warmup=300)
    flat = samples.reshape(-1, 2)
    assert torch.allclose(flat.mean(0), mean, atol=0.1)
    assert torch.allclose(flat.std(0), std, rtol=0.15)
    assert 0.5 < hmc.acceptance_rate <= 1.0


def test_noise_continuation_profiles_and_picks_best_level():
    # theta = (a, log_s): the best fit is a = 3 at log_s = -1.
    target = lambda x: -((x[..., 0] - 3.0) ** 2) - (x[..., 1] + 1.0) ** 2  # noqa: E731
    prof = bside.noise_continuation(target, torch.zeros(2), noise_indices=[1], levels=[1.0, 0.0, -1.0, -2.0],
                                    n_steps=200, lr=0.1)
    assert prof.log_posteriors.shape == (4,)
    assert prof.best == 2
    assert torch.allclose(prof.thetas[:, 0], torch.full((4,), 3.0), atol=1e-2)
    assert torch.allclose(prof.theta, torch.tensor([3.0, -1.0]), atol=1e-2)


def test_potential_scale_reduction_flags_disagreeing_chains():
    agree = torch.randn(1000, 4, 2)
    apart = agree + torch.tensor([0.0, 0.0, 3.0, 3.0])[None, :, None]
    assert (bside.potential_scale_reduction(agree) < 1.01).all()
    assert (bside.potential_scale_reduction(apart) > 1.5).all()


def test_laplace_covariance_of_gaussian_is_exact():
    target = lambda x: (-0.5 * (x / torch.tensor([1.0, 0.1])) ** 2).sum(-1)  # noqa: E731
    assert torch.allclose(bside.laplace_covariance(target, torch.zeros(2)), torch.diag(torch.tensor([1.0, 0.01])))


def test_map_estimate_handles_all_invalid_and_hmc_small_warmup():
    theta, trace = bside.map_estimate(
        lambda x: torch.full(x.shape[:-1], float('-inf'), dtype=x.dtype, device=x.device),
        torch.zeros(2),
        n_steps=3,
    )
    assert torch.equal(theta, torch.zeros(2))
    assert torch.isneginf(trace).all()

    hmc = bside.HMC(lambda x: -0.5 * (x**2).sum(-1), n_leapfrog=3)
    samples, _ = hmc(torch.zeros(2), n_samples=10, n_warmup=2)
    assert torch.isfinite(hmc.inv_mass).all()
    assert torch.isfinite(samples).all()


def test_effective_sample_size_matches_geyer_reference():
    torch.manual_seed(0)
    # AR(1) chains with phi = 0.7: analytical tau = (1 + phi) / (1 - phi) ~ 5.67
    n, C, p = 2000, 3, 2
    x = torch.zeros(n, C, p, dtype=torch.float64)
    eps = torch.randn(n, C, p, dtype=torch.float64)
    for t in range(1, n):
        x[t] = 0.7 * x[t - 1] + eps[t]

    ess_3d = bside.effective_sample_size(x)
    ess_sum = sum(bside.effective_sample_size(x[:, c]) for c in range(C))
    assert ess_3d.dtype == torch.float64
    assert torch.allclose(ess_3d, ess_sum, rtol=1e-10)
    assert ((ess_3d > 500) & (ess_3d < 2000)).all()
