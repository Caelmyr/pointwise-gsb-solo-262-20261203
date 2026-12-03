"""Independently re-image a physical visit and predict its original pickup waveforms."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter

from .inventory import FitOptions, Recovery, compile_band, invert
from .magnetics import waveform_resolution
from .tracking import Geometry
from .units import Invalid, choice, real


@dataclass(frozen=True)
class ReturnSettings:
    need_common_reach: float
    mass_tolerance: float
    holdout_sigma: float
    share: str

    @classmethod
    def read(cls,doc):
        use=doc or {}
        if not isinstance(use,dict) or set(use)-{'minimum_common_reach','mass_difference_limit_mg','cross_sigma_limit','reference_lattice'}:
            raise Invalid('Specify only defined physical comparison tolerances.')
        return cls(real(use.get('minimum_common_reach',.12),'Minimum independent common reach',.0,.85),
                   real(use.get('mass_difference_limit_mg',.07),'Maximum practical area-mass difference in mg',.002,100.),
                   real(use.get('cross_sigma_limit',5.5),'Cross-visit independent waveform sigma',1.1,25.),
                   choice(use.get('reference_lattice','primary'),'Physical comparison lattice',('primary','return')))


def independent(primary,later):
    if primary.id==later.id or primary.visit==later.visit:
        raise Invalid('The return needs a different physical acquisition visit.')
    if primary.fixture!=later.fixture:
        raise Invalid('The independent originals are not observations of the same physical fixture.')
    if primary.datum!=later.datum:
        raise Invalid('The two capture manifests do not share a physically verified survey coordinate frame.')
    if np.array_equal(primary.parts['receiver_adc'],later.parts['receiver_adc']):
        raise Invalid('The purported second visit uses the same measured coil words.')
    if np.array_equal(primary.parts['receiver_clock_s'],later.parts['receiver_clock_s']):
        raise Invalid('The purported second visit does not have independent raw acquisition clocks.')
    if set(one.id for one in primary.tracers)!=set(one.id for one in later.tracers):
        raise Invalid('The return covers a different set of physical material standards.')


def near_frequency(later,hz):
    selection=[i for i,one in enumerate(later.drives) if abs(one.hz-hz)<=max(hz*1e-8,1e-7)]
    if len(selection)!=1:
        raise Invalid(f'The independent return has no original at the true {hz:g} Hz drive.')
    return selection[0]


def _get(native,band,settings,grid,chosen):
    actual=compile_band(native,band,settings,grid=grid)
    if tuple(one.id for one in actual.materials)!=chosen:
        raise Invalid('The normal material layers do not refer to the same order of physically matched references.')
    X,y=actual.design
    result=invert(X,y,grid,len(actual.materials),settings)
    return Recovery(result,actual.materials,grid,(actual,),{'role':'independently reconstructed visit','archive':native.id})


def _cross(specimen_source,predict_against,limit):
    model=predict_against.work[0]
    coeff=specimen_source.computed.values
    report=[item.diagnostics(coeff,with_rows=False) for item in model.held]
    if not report:
        raise Invalid('This return has no independent holdout waveform to compare.')
    grade=max(item['actual_noise_scaled_RMS'] for item in report)
    real=max(item['measured_RMS_uv'] for item in report)
    return {'from_material_image_archive':specimen_source.work[0].archive.id,
            'other_independent_held_archive':model.archive.id,
            'measured_RMS_uv_max':real,'actual_worst_waveform_noise_scaled_RMS':grade,
            'measured_wave_rows':sum(item['physical_measurements_used'] for item in report),
            'pass':bool(grade<=limit),'independent_report':report}


def _matched_resolution(first,second,kind):
    resolution=[]
    for recorded in (first,second):
        model=recorded.work[0]
        data=model.archive
        material=recorded.kinds[kind]
        band=data.drives[model.band]
        excitation=float(np.linalg.norm(data.hall.gradient[0]))
        response=waveform_resolution(band.hz,material.tau_us,band.half_span_mm,material.saturation_mT,excitation)
        resolution.append(response['intrinsic_1d_spread_full_half_max_mm'])
    return max(resolution)/2.355


def _common_image(original,returned,parameters):
    grid=original.grid
    left=original.masks&(original.reach>=parameters.need_common_reach)
    right=returned.masks&(returned.reach>=parameters.need_common_reach)
    good=left&right
    total=good.any(axis=0)
    orig=original.maps
    later=returned.maps
    mask_a=left.any(axis=0)
    mask_b=right.any(axis=0)
    older=np.where(good,orig,0.)
    current=np.where(good,later,0.)
    differences=current-older
    out={}
    for i,item in enumerate(original.kinds):
        a,b=older[i],current[i]
        spec=good[i]
        gap=differences[i]
        j=(grid.y[1]-grid.y[0],grid.x[1]-grid.x[0])
        resolution_sigma=_matched_resolution(original,returned,i)
        physical=gaussian_filter(gap,tuple(resolution_sigma/value for value in j),mode='reflect')
        strength=float(np.abs(physical[spec]).sum())
        out[item.id]={'original_shared_mass_mg':float(a.sum()),'return_shared_mass_mg':float(b.sum()),
                      'l1_spatial_mass_difference_mg':strength,'native_grid_unmatched_scale_difference_mg':float(np.abs(gap).sum()),
                      'common_observed_intrinsic_resolution_sigma_mm':resolution_sigma,
                      'cellwise_common_area_mm2':float(spec.sum()*grid.cell_mm2),
                      'pass':bool(strength<=parameters.mass_tolerance),
                      'largest_mag_point_mg':float(np.max(np.abs(gap)))}
    image=grid.public()
    zones=np.zeros(grid.shape)
    zones[mask_a]=1.
    zones[mask_b]=2.
    zones[mask_a&mask_b]=3.
    return {'shared_cell_area_mm2':float(total.sum()*grid.cell_mm2),'only_prior_cell_count':int((mask_a&~mask_b).sum()),
            'only_return_cell_count':int((~mask_a&mask_b).sum()),'shared_cell_count':int(total.sum()),
            'per_material_mass_recheck':out,'shared_qualification_basis':'Common supported material image evaluated at the weaker calibrated intrinsic spatial resolution.',
            'images':{'prior_common':image|{'image':older.sum(axis=0).tolist(),'support':total.tolist(),'unit':'mg per cell'},
                      'current_common':image|{'image':current.sum(axis=0).tolist(),'support':total.tolist(),'unit':'mg per cell'},
                      'difference':image|{'image':differences.sum(axis=0).tolist(),'support':total.tolist(),'unit':'mg per cell'},
                      'physically_sharing':image|{'image':zones.tolist(),'support':(mask_a|mask_b).tolist(),'unit':'native overlap categories'}}}


def review_return(primary,retake,band,fit_options=None,parameters=None):
    independent(primary,retake)
    fit=FitOptions.read(fit_options)
    scope=ReturnSettings.read(parameters)
    other=near_frequency(retake,primary.drives[band].hz)
    geometry=Geometry(primary,band) if scope.share=='primary' else Geometry(retake,other)
    canvas=fit.grid(geometry)
    chosen=fit.materials or tuple(row.id for row in primary.tracers)
    xopt=fit.public()
    xopt['material_ids']=list(chosen)
    xopt['extents_mm']=list(xopt['extents_mm']) if xopt['extents_mm'] is not None else None
    options=FitOptions.read(xopt)
    original=_get(primary,band,options,canvas,chosen)
    returned=_get(retake,other,options,canvas,chosen)
    common=_common_image(original,returned,scope)
    if common['shared_cell_count']<10:
        raise Invalid('The returns do not physically observe enough common points to compare the material maps.')
    a=_cross(original,returned,scope.holdout_sigma)
    b=_cross(returned,original,scope.holdout_sigma)
    agree=all(one['pass'] for one in common['per_material_mass_recheck'].values())
    reports=(a,b)
    passed=bool(agree and all(one['pass'] for one in reports))
    return {'qualification':'agrees with independent return' if passed else 'return requires physical investigation',
            'pass':passed,'independent_archives':[primary.public(),retake.public()],
            'physical_band':primary.drives[band].public(),
            'common_source_reach_limit':scope.need_common_reach,'actual_mass_tolerance_mg':scope.mass_tolerance,
            'cross_sigma_limit':scope.holdout_sigma,'independent_cross_predictions':list(reports),
            'first_visit_internal':original.public()['separately_observed_bands'],
            'returned_internal':returned.public()['separately_observed_bands']}|common
