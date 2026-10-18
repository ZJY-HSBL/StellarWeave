"""Synthetic fixtures only; tests do not constitute telescope performance."""
import json
import numpy as np
import pytest

from stellarweave.spatial_inference import (
    BOOTSTRAP_REPLICATES, _bootstrap_tile_mean, validate_observed_report,
    analyze_report, build_report,
)
from stellarweave.crowding_injections import BANDS, TILES, FLUX_RMS_MULTIPLIERS


def _fixture(root,cluster):
    tiles=[]
    rows=[]
    for tile in TILES:
        tiles.append({'tile':tile,'status':'EVALUATED',
                      'bins':{b:2 for b in BANDS}})
        for bi,band in enumerate(BANDS):
            for site in range(2):
                for f in FLUX_RMS_MULTIPLIERS:
                    # Low-flux near positions are deliberately more often missed.
                    detected=not (band=='near_4_8' and site==0 and f==80.)
                    rows.append({
                        'cluster':cluster,'tile_index':tile,'band':band,
                        'site_index':site,'x':30+bi*30+site*7,
                        'y':45+tile*20,
                        'nearest_original_detected_peak_px':(
                            BANDS[band][0]+BANDS[band][1])/2,
                        'flux_over_tile_robust_pixel_rms':f,
                        'detected':detected,
                        'forced_local_abs_rel_error':.1+bi*.04,
                        'forced_center_abs_rel_error':.12+bi*.04})
    d={
        'kind':'REAL_HST_EXPANDED_PREDECLARED_CROWDING_INJECTIONS',
        'cluster':cluster,'bands':{k:list(v) for k,v in BANDS.items()},
        'all_injection_sites_chosen_before_outcomes':True,
        'full_test_set_retained':True,
        'all_models_fitted_on_noninjected_training_stars_only':True,
        'same_injection_positions_shared_by_flux_levels':True,
        'mosaic_noise_physically_calibrated':False,
        'stellar_population_completeness_estimated':False,
        'injected_poisson_noise':False,
        'distinct_selected_injection_positions':48,
        'injection_attempts':len(rows),'recovered':sum(x['detected'] for x in rows),
        'fits_sha256':'f'*64,
        'lineage_audit':{'underlying_exposure_ids_verified':False,
                         'effective_exposure_map_verified':False},
        'tiles':tiles,'trials':rows}
    root.mkdir(exist_ok=True,parents=True)
    p=root/f'{cluster}.json'
    p.write_text(json.dumps(d))
    return p


def test_resample_eight_tiles_reproducibly():
    arr=[0.,0.,0.,0.,1.,1.,1.,1.]
    a=_bootstrap_tile_mean(arr,seed=42,iterations=200)
    b=_bootstrap_tile_mean(arr,seed=42,iterations=200)
    assert a==b
    assert a[0]<.5<a[1]
    assert _bootstrap_tile_mean([1.,0.,1.]) is None


def test_true_distinct_site_identity_and_fixed_flux_pairing(tmp_path):
    path=_fixture(tmp_path,'ngc0104')
    raw,sites=validate_observed_report(path)
    assert len(sites)==48
    tile,contrast,nonmonotone=analyze_report(raw,sites)
    assert len(tile)==9
    assert len(contrast)==6
    assert len(nonmonotone)==3
    lowest=next(x for x in contrast if
                x['far_band']=='outer_12_16' and x['flux_over_tile_rms']==80.)
    assert lowest['mean_tile_far_minus_near_recovery']==pytest.approx(.5)
    assert lowest['tile_bootstrap_95pct_far_minus_near']==pytest.approx([.5,.5])
    assert lowest['paired_evaluated_tiles']==8
    assert sum(x['nonmonotone_detectability_sites'] for x in nonmonotone)==0


def test_true_three_cluster_charts_and_reproduction_from_archives(tmp_path):
    paths=[_fixture(tmp_path,c) for c in ('ngc6397','ngc6752','ngc0104')]
    out=tmp_path/'plots'
    d=build_report(paths,out,run_id='synthetic-test')
    assert d['original_total_unique_sites']==144
    assert d['original_total_trials']==432
    assert len(d['spatial_tile_contrasts'])==18
    assert len(d['tile_stats'])==27
    assert d['site_flux_repeats_treated_as_independent'] is False
    assert d['tile_bootstrap_intervals_are_population_CIs'] is False
    for name in ('summary.json','tile_statistics.csv','distance_contrasts.csv',
                 'same_site_flux_checks.csv',
                 'tile_block_recovery_intervals.png',
                 'spatial_contrast_uncertainty.png',
                 'prf_error_tile_uncertainty.png'):
        assert (out/name).stat().st_size>100
    again=build_report(sorted((out/'source_reports').glob('*.json')),
                       tmp_path/'again')
    assert again['original_total_unique_sites']==144


def test_reject_missing_or_relabelled_original_trials(tmp_path):
    path=_fixture(tmp_path,'ngc6397')
    d=json.loads(path.read_text())
    d['trials'].pop()
    path.write_text(json.dumps(d))
    with pytest.raises(ValueError,match='Missing|dropped'):
        validate_observed_report(path)
    d=json.loads(_fixture(tmp_path,'ngc6397').read_text())
    d['trials'][0]['x']+=1
    path.write_text(json.dumps(d))
    with pytest.raises(ValueError,match='changed location'):
        validate_observed_report(path)
    d=json.loads(_fixture(tmp_path,'ngc6397').read_text())
    d['tiles'][0]['bins']['near_4_8']=99
    path.write_text(json.dumps(d))
    with pytest.raises(ValueError,match='site inventory'):
        validate_observed_report(path)
