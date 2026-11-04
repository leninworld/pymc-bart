import matplotlib.pyplot as plt
import numpy as np
import pymc as pm
import pytest
from matplotlib.colors import to_rgba
from numpy.testing import assert_almost_equal, assert_array_equal

import pymc_bart as pmb

plt.switch_backend("Agg")


class TestUtils:
    _rng = np.random.default_rng(3415)
    X_norm = _rng.normal(0, 1, size=(50, 2))
    X_binom = _rng.binomial(1, 0.5, size=(50, 1))
    X = np.hstack([X_norm, X_binom])
    Y = _rng.normal(0, 1, size=50)

    with pm.Model() as model:
        mu = pmb.BART("mu", X, Y, m=10)
        sigma = pm.HalfNormal("sigma", 1)
        y = pm.Normal("y", mu, sigma, observed=Y)
        idata = pm.sample(tune=200, draws=200, random_seed=3415)

    sampler = pmb.utils._get_posterior_sampler(mu.owner.op)

    def test_sample_posterior(self):
        rng = np.random.default_rng(3)
        pred_all = pmb.utils._sample_posterior(self.sampler, X=self.X, rng=rng, size=2)
        rng = np.random.default_rng(3)
        pred_first = pmb.utils._sample_posterior(self.sampler, X=self.X[:10], rng=rng)

        assert_almost_equal(pred_first, pred_all[0, :10], decimal=4)
        assert pred_all.shape == (2, 50, 1)
        assert pred_first.shape == (10, 1)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {},
            {
                "samples": 2,
                "var_discrete": [3],
            },
            {"instances": 2},
            {"var_idx": [0], "smooth": False, "color": "k"},
            {"grid": (1, 2), "sharey": "none", "alpha": 1},
            {"var_discrete": [0]},
        ],
    )
    def test_ice(self, kwargs):
        pmb.plot_ice(self.mu, X=self.X, Y=self.Y, **kwargs)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {},
            {
                "samples": 2,
                "xs_interval": "quantiles",
                "xs_values": [0.25, 0.5, 0.75],
                "var_discrete": [3],
            },
            {"var_idx": [0], "smooth": False, "color": "k"},
            {"grid": (1, 2), "sharey": "none", "alpha": 1},
            {"var_discrete": [0]},
        ],
    )
    def test_pdp(self, kwargs):
        pmb.plot_pdp(self.mu, X=self.X, Y=self.Y, **kwargs)

    def test_pdp_rug(self):
        axes = pmb.plot_pdp(self.mu, X=self.X, Y=self.Y, var_idx=[0], rug=True)

        rug_lines = [line for line in axes[0].lines if line.get_marker() == "|"]

        assert len(rug_lines) == 1
        assert_array_equal(rug_lines[0].get_xdata(), self.X[:, 0])

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"samples": 50},
            {"labels": ["A", "B", "C"], "samples": 2, "figsize": (6, 6)},
        ],
    )
    def test_vi(self, kwargs):
        samples = kwargs.pop("samples")
        vi_results = pmb.compute_variable_importance(
            self.idata, bartrv=self.mu, X=self.X, samples=samples
        )
        pmb.plot_variable_importance(vi_results, **kwargs)
        pmb.plot_scatter_submodels(vi_results, **kwargs)

        user_terms = pmb.vi_to_kulprit(vi_results)
        assert len(user_terms) == 3
        assert all("+" not in term for terms in user_terms[1:] for term in terms)

    def test_pdp_pandas_labels(self):
        pd = pytest.importorskip("pandas")

        X_names = ["norm1", "norm2", "binom"]
        X_pd = pd.DataFrame(self.X, columns=X_names)
        Y_pd = pd.Series(self.Y, name="response")
        axes = pmb.plot_pdp(self.mu, X=X_pd, Y=Y_pd)

        figure = axes[0].figure
        assert figure.texts[0].get_text() == "Partial response"
        assert_array_equal([ax.get_xlabel() for ax in axes], X_names)


def test_encoder_decoder():
    """Test that the encoder-decoder works correctly."""
    test_cases = [
        np.zeros(3, dtype=int),
        np.ones(10, dtype=int),
        np.array([4, 0, 1, 0, 2, 0, 3, 0, 0, 0]),
        np.array([100, 50, 0, 1]),
        np.array([1, 2, 4, 8, 16]),
    ]
    for case in test_cases:
        encoded = pmb.utils._encode_vi(case)
        decoded = pmb.utils._decode_vi(encoded, len(case))
        assert np.array_equal(decoded, case)


@pytest.fixture(autouse=True)
def close_plot_figures():
    yield
    plt.close("all")


def _ice_oracle(bartrv, X, var_idx, *, centered=True, func=None, seed=29):
    """Compute original-order predictions independently of artist construction."""
    rng = np.random.default_rng(seed)
    sampler = pmb.utils._get_posterior_sampler(bartrv.owner.op)
    instances = rng.choice(X.shape[0], size=3, replace=False)
    result = []
    for var in var_idx:
        others = [index for index in range(X.shape[1]) if index != var]
        predictions = []
        for instance in instances:
            fake_X = X.copy()
            fake_X[:, others] = X[instance, others]
            predictions.append(
                pmb.utils._sample_posterior(sampler, X=fake_X, rng=rng, size=10).mean(0)
            )
        values = np.asarray(predictions)
        if func is not None:
            values = func(values)
        if centered:
            values = values - values[:, :1, :]
        result.append(values)
    return result


def _draw_ice(bartrv, X, var_idx, **kwargs):
    return pmb.plot_ice(
        bartrv,
        X=X,
        var_idx=var_idx,
        var_discrete=[2],
        instances=3,
        samples=10,
        random_seed=29,
        **kwargs,
    )


def _assert_discrete_artists(axis, x, values, *, color="C0", alpha=0.1):
    order = np.argsort(x, kind="stable")
    assert len(axis.lines) == 4
    for line, predicted in zip(axis.lines[1:], values, strict=True):
        assert line.get_marker() == "."
        assert line.get_linestyle() == "--"
        assert to_rgba(line.get_color()) == to_rgba(color)
        assert line.get_alpha() == alpha
        assert_array_equal(line.get_xdata(), x[order])
        assert_array_equal(line.get_ydata(), predicted[order])


class TestDiscreteICE:
    @pytest.mark.parametrize("ordinal", [False, True])
    @pytest.mark.parametrize("centered", [False, True])
    @pytest.mark.parametrize("func", [None, np.exp])
    def test_sorted_connectors(self, ordinal, centered, func):
        X = TestUtils.X.copy()
        if ordinal:
            X[:, 2] = np.resize([2, 0, 1, 2, 1], X.shape[0])
        assert np.any(np.diff(X[:, 2]) < 0)
        assert np.unique(X[:, 2]).size >= 2
        expected = _ice_oracle(TestUtils.mu, X, [2], centered=centered, func=func)[0][:, :, 0]
        axis = _draw_ice(
            TestUtils.mu, X, [2], centered=centered, func=func, color="tab:purple", alpha=0.4
        )[0]
        _assert_discrete_artists(axis, X[:, 2], expected, color="tab:purple", alpha=0.4)

    @pytest.mark.parametrize("centered", [False, True])
    def test_mean_markers_preserved(self, centered):
        X = TestUtils.X
        expected = _ice_oracle(TestUtils.mu, X, [2], centered=centered)[0][:, :, 0]
        mean = _draw_ice(TestUtils.mu, X, [2], centered=centered, color_mean="tab:red")[0].lines[0]
        assert mean.get_marker() == "o"
        assert mean.get_linestyle() == "None"
        assert to_rgba(mean.get_color()) == to_rgba("tab:red")
        assert mean.get_alpha() is None
        assert_array_equal(mean.get_xdata(), X[:, 2])
        assert_array_equal(mean.get_ydata(), expected.mean(0))

    def test_repeats_retained(self):
        X = TestUtils.X
        axis = _draw_ice(TestUtils.mu, X, [2])[0]
        expected_counts = np.unique(X[:, 2], return_counts=True)
        for line in axis.lines[1:]:
            x, y = line.get_data()
            assert len(x) == X.shape[0]
            values, counts = np.unique(x, return_counts=True)
            assert_array_equal(values, expected_counts[0])
            assert_array_equal(counts, expected_counts[1])
            for value in values:
                tied = y[x == value]
                assert_array_equal(tied, np.full(tied.shape, tied[0]))

    @pytest.mark.parametrize("func", [None, np.exp])
    def test_centering_reference_preserved(self, func):
        X = TestUtils.X
        for centered in [False, True]:
            axis = _draw_ice(TestUtils.mu, X, [2], centered=centered, func=func)[0]
            for line in axis.lines[1:]:
                x, y = line.get_data()
                reference = y[x == X[0, 2]]
                if centered:
                    assert_array_equal(reference, np.zeros(reference.shape))
                else:
                    assert np.any(reference != 0)

    def test_discrete_overrides_smoothing(self):
        X = TestUtils.X
        unsmoothed = _draw_ice(TestUtils.mu, X, [2], smooth=False)[0]
        smoothed = _draw_ice(TestUtils.mu, X, [2], smooth=True)[0]
        for left, right in zip(unsmoothed.lines, smoothed.lines, strict=True):
            assert_array_equal(left.get_xdata(), right.get_xdata())
            assert_array_equal(left.get_ydata(), right.get_ydata())
            assert left.get_marker() == right.get_marker()
            assert left.get_linestyle() == right.get_linestyle()
            assert left.get_color() == right.get_color()
            assert left.get_alpha() == right.get_alpha()

    @pytest.mark.parametrize("var_idx", [[2, 0], [0, 2]])
    @pytest.mark.parametrize("smooth", [False, True])
    def test_mixed_variable_mapping(self, var_idx, smooth):
        X = TestUtils.X
        expected = _ice_oracle(TestUtils.mu, X, var_idx)
        axes = _draw_ice(TestUtils.mu, X, var_idx, smooth=smooth, grid=(1, 2))
        for axis, var, values in zip(axes, var_idx, expected, strict=True):
            assert axis.get_xlabel() == f"X_{var}"
            if var == 2:
                _assert_discrete_artists(axis, X[:, var], values[:, :, 0])
            else:
                _assert_continuous_artists(axis, X[:, var], values[:, :, 0], smooth=smooth)
        assert axes[0].figure.texts[0].get_text() == "Partial Y"

    @pytest.mark.parametrize("smooth", [False, True])
    def test_continuous_unchanged(self, smooth):
        X = TestUtils.X
        expected = _ice_oracle(TestUtils.mu, X, [0, 1, 2])
        axes = pmb.plot_ice(
            TestUtils.mu, X=X, instances=3, samples=10, random_seed=29, smooth=smooth
        )
        for var, axis in enumerate(axes):
            _assert_continuous_artists(axis, X[:, var], expected[var][:, :, 0], smooth=smooth)

    def test_unique_covariate_discrete(self):
        X = TestUtils.X
        expected = _ice_oracle(TestUtils.mu, X, [0])[0][:, :, 0]
        axis = pmb.plot_ice(
            TestUtils.mu,
            X=X,
            var_idx=[0],
            var_discrete=[0],
            instances=3,
            samples=10,
            random_seed=29,
        )[0]
        _assert_discrete_artists(axis, X[:, 0], expected)

    def test_supplied_axes(self):
        X = TestUtils.X
        _, axis = plt.subplots()
        result = _draw_ice(TestUtils.mu, X, [2], ax=axis)
        assert result[0] is axis
        _assert_discrete_artists(axis, X[:, 2], _ice_oracle(TestUtils.mu, X, [2])[0][:, :, 0])
        _, axes = plt.subplots(1, 2)
        result = _draw_ice(TestUtils.mu, X, [2, 0], ax=axes, grid=(1, 2))
        assert result[0] is axes[0]
        assert result[1] is axes[1]
        _assert_discrete_artists(axes[0], X[:, 2], _ice_oracle(TestUtils.mu, X, [2, 0])[0][:, :, 0])


def _assert_continuous_artists(axis, x, values, *, smooth):
    if smooth:
        expected_x, expected_y = pmb.utils._smooth_mean(x, values, "ice")
        expected_mean = expected_y.mean(1)
    else:
        order = np.argsort(x)
        expected_x, expected_y = x[order], values.T[order]
        expected_mean = values.mean(0)[order]
    assert len(axis.lines) == 4
    assert_array_equal(axis.lines[0].get_xdata(), expected_x)
    assert_array_equal(axis.lines[0].get_ydata(), expected_mean)
    for line, expected in zip(axis.lines[1:], expected_y.T, strict=True):
        assert line.get_linestyle() == "-"
        assert line.get_marker() == "None"
        assert_array_equal(line.get_xdata(), expected_x)
        assert_array_equal(line.get_ydata(), expected)


@pytest.fixture(scope="module")
def multioutput_discrete_model():
    """Fit actual posterior trees for distinct outputs with a known binary effect."""
    rng = np.random.default_rng(912)
    X = rng.normal(size=(50, 3))
    X[:, 2] = np.tile([1, 0], 25)
    signal = 3 * X[:, 2] + 0.2 * X[:, 0]
    Y = np.stack([signal, -signal]) + rng.normal(scale=0.1, size=(2, 50))
    with pm.Model():
        mu = pmb.BART("mu", X, Y[0], m=20, shape=(2, 50))
        pm.Normal("observed", mu, 0.1, observed=Y)
        pm.sample(tune=200, draws=200, chains=2, cores=1, random_seed=912)
    return mu, X


@pytest.mark.parametrize("var_idx", [[2, 0], [0, 2]])
@pytest.mark.parametrize("centered", [False, True])
def test_ice_multioutput_mapping(multioutput_discrete_model, var_idx, centered):
    mu, X = multioutput_discrete_model
    expected = _ice_oracle(mu, X, var_idx, centered=centered)
    axes = _draw_ice(mu, X, var_idx, centered=centered, smooth=False)
    assert len(axes) == 2 * len(var_idx)
    discrete = expected[var_idx.index(2)]
    assert not np.array_equal(discrete[:, :, 0], discrete[:, :, 1])
    for index, var in enumerate(var_idx):
        for output in range(2):
            axis = axes[2 * index + output]
            assert axis.get_xlabel() == f"X_{var}"
            if var == 2:
                _assert_discrete_artists(axis, X[:, var], expected[index][:, :, output])
            else:
                _assert_continuous_artists(
                    axis, X[:, var], expected[index][:, :, output], smooth=False
                )


def test_ice_discrete_recovers_effect(multioutput_discrete_model):
    mu, X = multioutput_discrete_model
    axes = _draw_ice(mu, X, [2])
    for output, sign in enumerate([1, -1]):
        x, y = axes[output].lines[0].get_data()
        effect = sign * (y[x == 1].mean() - y[x == 0].mean())
        assert 2 < effect < 4
        for line in axes[output].lines[1:]:
            assert np.all(np.diff(line.get_xdata()) >= 0)
