"""Smoother sanity tests."""

import torch

import bside
from bside.filtering.smoothers import RTSSmoother, UnscentedRTSSmoother


def test_rts_smoother_reduces_uncertainty(linear_gaussian_ssm, linear_gaussian_data):
    """The smoothed covariance should be (entrywise) <= the filtered covariance."""

    kf = bside.KalmanFilter(model=linear_gaussian_ssm)
    filt_hist = kf.filter(
        data=linear_gaussian_data["data"],
        init_dist=linear_gaussian_data["init_dist"],
        return_history=True,
    )

    rts = RTSSmoother(model=linear_gaussian_ssm)
    smooth_hist = rts.smooth(filt_hist)

    for f, s in zip(filt_hist, smooth_hist):
        # tr(P_s) <= tr(P_f) (loose, but should always hold for RTS on the truth model)
        assert torch.trace(s.cov) <= torch.trace(f.cov) + 1e-6


def test_rts_smoother_endpoint_matches_filter(linear_gaussian_ssm, linear_gaussian_data):
    """At the final time step the smoother == filter."""

    kf = bside.KalmanFilter(model=linear_gaussian_ssm)
    filt_hist = kf.filter(
        data=linear_gaussian_data["data"],
        init_dist=linear_gaussian_data["init_dist"],
        return_history=True,
    )

    rts = RTSSmoother(model=linear_gaussian_ssm)
    smooth_hist = rts.smooth(filt_hist)

    assert torch.allclose(filt_hist[-1].mean, smooth_hist[-1].mean)
    assert torch.allclose(filt_hist[-1].cov, smooth_hist[-1].cov)


def test_urts_matches_rts_on_linear_system(linear_gaussian_ssm, linear_gaussian_data):
    """Unscented RTS must reproduce linear RTS on a linear system."""

    kf = bside.KalmanFilter(model=linear_gaussian_ssm)
    filt_hist = kf.filter(
        data=linear_gaussian_data["data"],
        init_dist=linear_gaussian_data["init_dist"],
        return_history=True,
    )

    rts = RTSSmoother(model=linear_gaussian_ssm)
    rts_hist = rts.smooth(filt_hist)

    urts = UnscentedRTSSmoother(model=linear_gaussian_ssm)
    urts_hist = urts.smooth(filt_hist)

    for a, b in zip(rts_hist, urts_hist):
        assert torch.allclose(a.mean, b.mean, atol=1e-3, rtol=1e-3)
        assert torch.allclose(a.cov, b.cov, atol=1e-3, rtol=1e-3)


def test_particle_smoother_runs_end_to_end(linear_gaussian_ssm, linear_gaussian_data):
    """Forward-filter / backward-simulation smoke test (correctness checked in test_filters)."""

    from bside.filtering.smoothers import ParticleSmoother

    pf = bside.ParticleFilter(model=linear_gaussian_ssm, n_particles=500)
    filt_hist = pf.filter(
        data=linear_gaussian_data["data"],
        init_dist=linear_gaussian_data["init_dist"],
        return_history=True,
    )

    ps = ParticleSmoother(model=linear_gaussian_ssm, n_samples=200)
    smooth_hist = ps.smooth(filt_hist)
    assert len(smooth_hist) == len(filt_hist)
    # Smoothed mean should be finite
    for d in smooth_hist:
        assert torch.isfinite(d.mean).all()


def test_particle_smoother_with_control_inputs_tracks_rts():
    from bside.filtering.smoothers import ParticleSmoother

    A = torch.tensor([[0.9, 0.05], [-0.05, 0.9]])
    B = torch.tensor([[0.0], [0.5]])
    ssm = bside.SSM(
        2, 1,
        bside.LinearGaussianModel(model=bside.LinearModel(bside.Matrix(A), bside.Matrix(B)),
                                  noise_cov=0.05 * torch.eye(2)),
        bside.LinearGaussianModel(model=bside.LinearModel(bside.Matrix(torch.tensor([[1.0, 0.0]]))),
                                  noise_cov=torch.tensor([[0.05]])),
    )
    init = bside.FilteringDistribution(mean=torch.zeros(2), cov=0.1 * torch.eye(2))
    u = torch.sin(torch.linspace(0.0, 6.0, 30)).unsqueeze(-1)
    y = ssm.measure(init.mean, u=u, T=30, process_noise=True)
    data = bside.Data(y=y, u=u)

    kf_hist = bside.KalmanFilter(ssm).filter(data, init, return_history=True)
    rts_m = torch.stack([d.mean for d in RTSSmoother(ssm).smooth(kf_hist, u=u)])

    pf_hist = bside.ParticleFilter(ssm, n_particles=1000).filter(data, init, return_history=True)
    ps_m = torch.stack([d.mean for d in ParticleSmoother(ssm, n_samples=300).smooth(pf_hist, u=u)])
    assert (ps_m - rts_m).pow(2).mean().sqrt() < 0.25
