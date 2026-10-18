"""v0.18 observational spatial-block uncertainty audit for v0.17 HST injections.

The 864 *trials* arise from just 288 physical planting locations; three
fluxes reuse each position. This module never re-trains or re-selects any
source. Its resampling unit is the predeclared disjoint 512x512 HST tile
(eight spatial blocks per cluster). Bootstrap percentile bounds describe
resampling sensitivity CONFINED TO THOSE EIGHT TILES, not independent
telescope fields, a source-population confidence interval, or calibration.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
import numpy as np

from .crowding_injections import BANDS, CLUSTERS, TILES, FLUX_RMS_MULTIPLIERS
from .real_hst import sha256_file

BOOTSTRAP_REPLICATES = 4000
BOOTSTRAP_SEED = 20261018
DISTANCE_PAIRS = (('near_4_8', 'outer_12_16'),
                  ('near_4_8', 'middle_8_12'))
LABELS = {'ngc6397':'NGC 6397', 'ngc6752':'NGC 6752',
          'ngc0104':'NGC 104'}
DISTANCE_LABELS = {'near_4_8':'4–8 px', 'middle_8_12':'8–12 px',
                   'outer_12_16':'12–16 px'}


def validate_observed_report(path):
    """Verify 3 paired flux values at every original pixel site, all tiles.

    Reject incomplete reports, duplicated trials and any altered
    preselected geometry. Preserve sparse cells explicitly.
    """
    p = Path(path)
    d = json.loads(p.read_text(encoding='utf-8'))
    expected_bands = {name:list(limits) for name,limits in BANDS.items()}
    if (d.get('cluster') not in CLUSTERS
            or d.get('kind') != 'REAL_HST_EXPANDED_PREDECLARED_CROWDING_INJECTIONS'
            or d.get('bands') != expected_bands
            or d.get('all_injection_sites_chosen_before_outcomes') is not True
            or d.get('full_test_set_retained') is not True
            or d.get('all_models_fitted_on_noninjected_training_stars_only') is not True
            or d.get('same_injection_positions_shared_by_flux_levels') is not True
            or d.get('mosaic_noise_physically_calibrated') is not False
            or d.get('stellar_population_completeness_estimated') is not False
            or d.get('injected_poisson_noise') is not False):
        raise ValueError(f'Unverified telescope-source evidence: {p}')
    rows = d.get('trials',[])
    if len(rows) != d.get('injection_attempts') or sum(bool(r['detected']) for r in rows) != d.get('recovered'):
        raise ValueError('Missing or altered planted-source outcomes')
    tile_meta={int(t['tile']):t for t in d.get('tiles',[])}
    if set(tile_meta) != set(TILES) or len(d['tiles']) != len(TILES):
        raise ValueError('All eight disjoint spatial tiles must be accounted for')
    sites = {}
    for row in rows:
        if (row.get('cluster') != d['cluster']
                or int(row['tile_index']) not in TILES
                or row['band'] not in BANDS
                or float(row['flux_over_tile_robust_pixel_rms']) not in FLUX_RMS_MULTIPLIERS):
            raise ValueError('Unexpected star/tile/crowding/flux')
        limits=BANDS[row['band']]
        nearest=float(row['nearest_original_detected_peak_px'])
        if not limits[0] <= nearest < limits[1]:
            raise ValueError('HST star was retrospectively changed to another band')
        site=(int(row['tile_index']),row['band'],int(row['site_index']))
        star={
            'x':int(row['x']),'y':int(row['y']),
            'nearest':nearest,
        }
        element=sites.setdefault(site,{'identity':star,'flux_rows':{}})
        if element['identity']!=star:
            raise ValueError('Same planting site changed location or distance across fluxes')
        f=float(row['flux_over_tile_robust_pixel_rms'])
        if f in element['flux_rows']:
            raise ValueError('Duplicate star at the same injected flux')
        for v in ('forced_local_abs_rel_error','forced_center_abs_rel_error'):
            if not np.isfinite(float(row[v])) or float(row[v])<0:
                raise ValueError('Nonfinite/negative forced PRF error')
        element['flux_rows'][f]=row
    if (len(sites)!=d.get('distinct_selected_injection_positions') or
            len(rows)!=len(sites)*len(FLUX_RMS_MULTIPLIERS)):
        raise ValueError('A planted site was dropped or added after experiment')
    if any(set(v['flux_rows'])!=set(FLUX_RMS_MULTIPLIERS) for v in sites.values()):
        raise ValueError('Missing a predeclared flux for a physical site')
    for tile,t in tile_meta.items():
        for band in BANDS:
            count=sum(key[0]==tile and key[1]==band for key in sites)
            if count!=t['bins'][band]:
                raise ValueError('Per-tile site inventory does not match source metadata')
    return d,sites


def _bootstrap_tile_mean(values,seed=BOOTSTRAP_SEED,iterations=BOOTSTRAP_REPLICATES):
    """Exploratory tile percentile bounds on the tile-mean statistic."""
    x=np.asarray(values,float)
    x=x[np.isfinite(x)]
    if len(x)<4:
        return None
    rng=np.random.default_rng(seed)
    draws=rng.integers(len(x),size=(iterations,len(x)))
    reps=np.mean(x[draws],axis=1)
    lo,hi=np.percentile(reps,[2.5,97.5])
    return [float(lo),float(hi)]


def _tile_group_metric(rows,metric):
    """Evaluate a statistic within one tile/flux/distance band."""
    if not rows:return None
    if metric=='recovery':
        return float(np.mean([bool(r['detected']) for r in rows]))
    if metric=='paired_prf_abs_error':
        return float(np.median([float(r['forced_local_abs_rel_error'])-
                                float(r['forced_center_abs_rel_error']) for r in rows]))
    raise ValueError(f'Unknown tile summary metric: {metric}')


def analyze_report(report,sites):
    """All computations are spatially blocked; 3 fluxes at a site remain paired."""
    cluster=report['cluster']
    rows=report['trials']
    ntiles=len(TILES)
    tile_stats=[]
    for band_idx,band in enumerate(BANDS):
        for flux_idx,f in enumerate(FLUX_RMS_MULTIPLIERS):
            tile_rates=[]
            tile_prf=[]
            for tile in TILES:
                group=[r for r in rows if int(r['tile_index'])==tile
                       and r['band']==band and
                       float(r['flux_over_tile_robust_pixel_rms'])==f]
                tile_rates.append(_tile_group_metric(group,'recovery'))
                tile_prf.append(_tile_group_metric(group,'paired_prf_abs_error'))
            finite_rates=[x for x in tile_rates if x is not None]
            finite_prf=[x for x in tile_prf if x is not None]
            tile_stats.append({
                'cluster':cluster,'band':band,'flux_over_tile_rms':f,
                'sites':len(finite_rates) and sum(
                    key[1]==band for key in sites) or 0,
                'evaluated_tiles':len(finite_rates),
                'tile_ids':list(TILES),
                'tile_recovery_fraction':tile_rates,
                'tile_median_paired_local_minus_center_abs_error':tile_prf,
                'mean_tile_recovery_fraction':float(np.mean(finite_rates)) if finite_rates else None,
                'tile_bootstrap_95pct_recovery':_bootstrap_tile_mean(
                    finite_rates,seed=BOOTSTRAP_SEED+band_idx*13+flux_idx) if finite_rates else None,
                'mean_tile_median_paired_abs_error':float(np.mean(finite_prf)) if finite_prf else None,
                'tile_bootstrap_95pct_mean_tile_paired_abs_error':_bootstrap_tile_mean(
                    finite_prf,seed=BOOTSTRAP_SEED+400+band_idx*13+flux_idx) if finite_prf else None,
            })
    contrasts=[]
    for distance_idx,(near,far) in enumerate(DISTANCE_PAIRS):
        for flux_idx,f in enumerate(FLUX_RMS_MULTIPLIERS):
            rate_near=next(x for x in tile_stats if x['band']==near and
                           x['flux_over_tile_rms']==f)
            rate_far=next(x for x in tile_stats if x['band']==far and
                          x['flux_over_tile_rms']==f)
            differences=[]
            for rn,rf in zip(rate_near['tile_recovery_fraction'],
                             rate_far['tile_recovery_fraction']):
                differences.append(float(rf-rn) if rn is not None and rf is not None else None)
            valid=[x for x in differences if x is not None]
            contrasts.append({
                'cluster':cluster,'near_band':near,'far_band':far,'flux_over_tile_rms':f,
                'paired_evaluated_tiles':len(valid),
                'far_minus_near_recovery_per_tile':differences,
                'mean_tile_far_minus_near_recovery':float(np.mean(valid)) if valid else None,
                'tile_bootstrap_95pct_far_minus_near':_bootstrap_tile_mean(
                    valid,seed=BOOTSTRAP_SEED+900+distance_idx*13+flux_idx) if valid else None,
                'leave_one_tile_out_mean_range':[
                    float(min(np.mean([v for j,v in enumerate(valid) if j!=i])
                              for i in range(len(valid)))),
                    float(max(np.mean([v for j,v in enumerate(valid) if j!=i])
                              for i in range(len(valid))))] if len(valid)>1 else None,
            })
    # Check monotonic recovery at the SAME site across increased injected flux.
    # Violations are expected with a peak-detector threshold, blending and centroid shifts.
    monotonic=[]
    for band in BANDS:
        chosen=[r for (tile,b,k),r in sites.items() if b==band]
        violations=sum(any(
            int(s['flux_rows'][FLUX_RMS_MULTIPLIERS[i]]['detected'])>
            int(s['flux_rows'][FLUX_RMS_MULTIPLIERS[i+1]]['detected'])
            for i in range(len(FLUX_RMS_MULTIPLIERS)-1)) for s in chosen)
        monotonic.append({
            'cluster':cluster,'band':band,'physical_sites':len(chosen),
            'nonmonotone_detectability_sites':violations,
            'fraction_nonmonotone':violations/len(chosen) if chosen else None})
    return tile_stats,contrasts,monotonic


def build_report(paths,out_dir,*,run_id=None,source_commit=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker

    reports={};source_files={};all_stats=[];contrasts=[];monotonic=[];clusters=[]
    for path in paths:
        d,sites=validate_observed_report(path)
        c=d['cluster']
        if c in reports:raise ValueError('Duplicate HST cluster source')
        reports[c]=d;source_files[c]=Path(path)
        t,diff,mono=analyze_report(d,sites)
        all_stats.extend(t);contrasts.extend(diff);monotonic.extend(mono)
        clusters.append({'cluster':c,'distinct_site_count':len(sites),
                         'attempted':d['injection_attempts'],
                         'original_HST_FITS_sha256':d['fits_sha256'],
                         'input_source_report_sha256':sha256_file(path),
                         'exposure_lineage_verified':d['lineage_audit']['underlying_exposure_ids_verified'],
                         'effective_exposure_map_verified':d['lineage_audit']['effective_exposure_map_verified']})
    if set(reports)!=set(CLUSTERS):
        raise ValueError('Require all three actual archived HST fields')
    out=Path(out_dir)
    out.mkdir(parents=True,exist_ok=True)
    raw=out/'source_reports';raw.mkdir(exist_ok=True)
    for c in CLUSTERS:shutil.copyfile(source_files[c],raw/f'{c}.json')

    result={'version':'0.18.0',
            'kind':'THREE_CLUSTER_HST_TILE_BLOCK_BOOTSTRAP_PLANTED_STARS',
            'source_github_actions_run_id':str(run_id or ''),
            'source_commit':str(source_commit or ''),
            'clusters':clusters,
            'bootstrap_random_seed':BOOTSTRAP_SEED,
            'tile_bootstrap_draws':BOOTSTRAP_REPLICATES,
            'resampling_unit':'physically disjoint original 512x512 HST tile, 8 per cluster',
            'site_flux_repeats_treated_as_independent':False,
            'tile_bootstrap_intervals_are_population_CIs':False,
            'fixed_original_HST_background':True,
            'calibrated_noise_covariance':False,
            'external_astrometry_verified':False,
            'instrumental_photometry_verified':False,
            'original_total_unique_sites':sum(d['distinct_selected_injection_positions'] for d in reports.values()),
            'original_total_trials':sum(d['injection_attempts'] for d in reports.values()),
            'tile_stats':all_stats,
            'spatial_tile_contrasts':contrasts,
            'same_site_flux_nonmonotonicity':monotonic,
            'limits':['Eight HST tiles per cluster do not amount to eight independent visits or telescope exposures',
                      'Percentile resampling limits are exploratory sensitivity ranges conditioned on site-selection protocol',
                      'Every source site has three flux trials and must not be counted three times as an independent star',
                      'Nearest image peak is a crowding proxy, not truth-level stellar separation',
                      'Known-coordinate forced PRF fluxes are not calibrated photometry',
                      'No verified constituent exposures, per-pixel detector electron maps or science-grade Drizzle covariance']}
    (out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False),
                                    encoding='utf-8')
    for name,data in [('tile_statistics.csv',all_stats),('distance_contrasts.csv',contrasts),
                      ('same_site_flux_checks.csv',monotonic)]:
        with (out/name).open('w',newline='',encoding='utf-8') as f:
            # Nested sequences stored as JSON string cells by DictWriter.
            fields=list(data[0])
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
            for item in data:
                w.writerow({k:json.dumps(v,allow_nan=False) if isinstance(v,(list,dict))
                            else v for k,v in item.items()})

    colors=plt.rcParams['axes.prop_cycle'].by_key()['color']
    fig,axs=plt.subplots(1,3,figsize=(14,4.5),sharey=True)
    for idx,c in enumerate(CLUSTERS):
        ax=axs[idx]
        for bi,band in enumerate(BANDS):
            rr=[r for r in all_stats if r['cluster']==c and r['band']==band]
            xs=np.array(FLUX_RMS_MULTIPLIERS,float)
            ys=np.array([r['mean_tile_recovery_fraction'] for r in rr],float)
            ci=np.array([r['tile_bootstrap_95pct_recovery'] for r in rr],float)
            low=ys-ci[:,0]
            high=ci[:,1]-ys
            ax.errorbar(xs,ys,yerr=[low,high],capsize=3,marker='o',
                        label=DISTANCE_LABELS[band],color=colors[bi])
        ax.set(title=LABELS[c],xlabel='Injected flux / robust tile pixel RMS',ylim=(0,1.04))
        ax.grid(alpha=.2)
    axs[0].set_ylabel('Mean of eight tile recovery fractions')
    axs[0].legend(frameon=False,fontsize=8)
    fig.suptitle('Real HST planted peaks: tile-resampled exploratory intervals, not population CI')
    fig.tight_layout()
    fig.savefig(out/'tile_block_recovery_intervals.png',dpi=160)
    plt.close(fig)

    fig,ax=plt.subplots(figsize=(10,5))
    xpos=np.arange(3)
    for ci,c in enumerate(CLUSTERS):
        rr=[r for r in contrasts if r['cluster']==c and
            r['near_band']=='near_4_8' and r['far_band']=='outer_12_16']
        for fi,r in enumerate(rr):
            x=ci*4+fi*.85
            y=r['mean_tile_far_minus_near_recovery']
            limits=r['tile_bootstrap_95pct_far_minus_near']
            if limits is not None:
                ax.errorbar([x],[y],yerr=[[y-limits[0]],[limits[1]-y]],
                            capsize=4,marker='o',color=colors[fi],markersize=7)
            else:
                ax.scatter([x],[y],color=colors[fi])
    ax.axhline(0,color='black',linestyle='--',linewidth=1)
    ax.set_xticks([ci*4+.85 for ci in range(3)],[LABELS[c] for c in CLUSTERS])
    ax.set(ylabel='Outer 12–16 px minus near 4–8 px detection probability',
           title='Spatially paired tile-block uncertainty of HST crowding-proxy contrast')
    ax.grid(axis='y',alpha=.2)
    for i,f in enumerate(FLUX_RMS_MULTIPLIERS):
        ax.plot([],[],color=colors[i],marker='o',linestyle='none',label=f'{int(f)} × tile RMS')
    ax.legend(frameon=False,fontsize=9)
    fig.tight_layout()
    fig.savefig(out/'spatial_contrast_uncertainty.png',dpi=160)
    plt.close(fig)

    fig,axs=plt.subplots(1,3,figsize=(14,4.5),sharey=True)
    for ci,c in enumerate(CLUSTERS):
        ax=axs[ci]
        for bi,band in enumerate(BANDS):
            rr=[r for r in all_stats if r['cluster']==c and r['band']==band]
            xs=np.array(FLUX_RMS_MULTIPLIERS,float)
            ys=np.array([r['mean_tile_median_paired_abs_error'] for r in rr])
            ci_values=np.array([r['tile_bootstrap_95pct_mean_tile_paired_abs_error'] for r in rr])
            ax.errorbar(xs,ys,yerr=[ys-ci_values[:,0],ci_values[:,1]-ys],
                        marker='o',capsize=3,color=colors[bi],label=DISTANCE_LABELS[band])
        ax.axhline(0,color='black',linestyle='--',linewidth=1)
        ax.set(title=LABELS[c],xlabel='Injected flux / robust tile pixel RMS')
        ax.grid(alpha=.2)
    axs[0].set_ylabel('Mean tile median paired |local| − |center| amplitude error')
    axs[0].legend(frameon=False,fontsize=8)
    fig.suptitle('Real HST forced known-position model contrast (negative favors local)')
    fig.tight_layout()
    fig.savefig(out/'prf_error_tile_uncertainty.png',dpi=160)
    plt.close(fig)
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description='HST spatial-block inference without pseudo-replication')
    p.add_argument('reports',nargs='+')
    p.add_argument('--out',required=True)
    p.add_argument('--run-id')
    p.add_argument('--source-commit')
    a=p.parse_args(argv)
    d=build_report(a.reports,a.out,run_id=a.run_id,source_commit=a.source_commit)
    print(json.dumps({
        'unique_sites':d['original_total_unique_sites'],
        'flux_trials':d['original_total_trials'],
        'spatial_contrasts':d['spatial_tile_contrasts'],
        'confidence_intervals_are_conditional':True},indent=2))


if __name__=='__main__':
    main()
