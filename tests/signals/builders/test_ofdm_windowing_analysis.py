"""Regression gates for the reproducible OFDM windowing analysis."""

from benchmarks.optional.ofdm_windowing_analysis import analyze_ofdm_windowing


def test_ofdm_windowing_quality_characterization() -> None:
    results = analyze_ofdm_windowing()
    assert results["cola"]["adjacent_channel_power_db"] < results["none"]["adjacent_channel_power_db"] - 5
    assert results["blackman_overlap_add"]["adjacent_channel_power_db"] < results["cola"]["adjacent_channel_power_db"]
    assert results["cola"]["multipath_evm"] < 1e-5
    assert results["cola"]["boundary_discontinuity_rms"] < results["none"]["boundary_discontinuity_rms"]
    assert all(abs(values["boundary_power_variation_db"]) < 3 for values in results.values())
