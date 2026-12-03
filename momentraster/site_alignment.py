"""Diagnose observed physical translation across independent magnetic images."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize

from .inventory import FitOptions, Recovery, compile_band, invert
from .resolution import scalars
from .return_check import independent,near_frequency
from .tracking import Geometry
from .units import Invalid,real


@dataclass(frozen=True)
class ShiftDesign:
    grid: object
    before: np.ndarray
    after: np.ndarray
    previous_mask: np.ndarray
    next_mask: np.ndarray
    examples: np.ndarray
    fit_indices: np.ndarray

    @classmethod
    def from_results(cls,a,b):
        grid=a.grid
        index=np.indices(grid.shape).astype(float)
        tile=(np.floor(index[0]/3)+np.floor(index[1]/4))%4
        includes=(tile!=1)
        return cls(grid,a.maps,b.maps,a.masks,b.masks,index,includes)

    def field_shift(self,image,support,physical):
        converted=np.array([physical[1]/(self.grid.y[1]-self.grid.y[0]),physical[0]/(self.grid.x[1]-self.grid.x[0])])
        destination=self.examples-converted[:,None,None]
        numerical=map_coordinates(image,destination,order=1,mode='constant',cval=0.,prefilter=False)
        qualified=map_coordinates(support.astype(float),destination,order=1,mode='constant',cval=0.,prefilter=False)
        return numerical,qualified>=.999

    def evaluate(self,distance,physical_support,holdout=False):
        deltas=[]
        actual=[]
        allowed=[]
        for left,right,a,b in zip(self.before,self.after,self.previous_mask,self.next_mask):
            shift,valid=self.field_shift(left,a,distance)
            ok=valid&b&physical_support
            if holdout:
                ok&=~self.fit_indices
            else:
                ok&=self.fit_indices
            deltas.append(shift-right)
            actual.append(shift)
            allowed.append(ok)
        return np.stack(actual),np.stack(deltas),np.stack(allowed)


def _construct(native,band,grid,settings):
    derived=compile_band(native,band,settings,grid)
    native_rows,signal=derived.design
    values=invert(native_rows,signal,grid,len(derived.materials),settings)
    return Recovery(values,derived.materials,grid,(derived,),{})


def _residue(shift,survey,eligible):
    _,change,support=survey.evaluate(shift,eligible)
    if support.sum()<np.asarray(eligible).sum()*.43:
        return 1e4
    core=change[support]
    weight=np.maximum(np.abs(survey.after[support]),.001)
    error=float(np.sqrt(np.sum(weight*core**2)/weight.sum()))
    return error


def _held_pixels(survey,coordinate,eligible):
    _,remaining,spatial=survey.evaluate(coordinate,eligible,True)
    if spatial.sum()<16:
        raise Invalid('The independent comparison has insufficient unused physical pixels.')
    delta=remaining[spatial]
    return {'matched_held_spatial_cells':int(spatial.sum()),'observed_independent_image_RMS_mg':float(np.sqrt(np.mean(delta*delta))),
            'actual_spatial_held_mean_absolute_mass_mg':float(np.mean(abs(delta))),
            'total_local_physical_loss_mg':float(abs(delta).sum())}


def _weighted_positions(paper,moved,positions,limit):
    modes=[]
    for row in positions:
        point=np.asarray(row)
        strength=_residue(point,paper,moved)
        modes.append((strength,point))
    modes.sort(key=lambda item:item[0])
    chosen=[]
    for item in modes:
        if not chosen or all(np.linalg.norm(item[1]-seen[1])>limit for seen in chosen):
            chosen.append(item)
    return chosen


def _inventories(model,physical,represented):
    forecast=[]
    for source in model.held:
        base=source.diagnostics(physical)
        alt=source.diagnostics(represented)
        forecast.append({'physical_receiver':source.receiver,'sweep_used':source.sweep_id,
                         'never_fitted_native_holdout_count':len(source.values_uv),
                         'unshifted_source_image_held_rms_uv':base['measured_RMS_uv'],
                         'matching_candidate_held_rms_uv':alt['measured_RMS_uv'],
                         'unshifted_held_noise_units':base['actual_noise_scaled_RMS'],
                         'shifted_held_noise_units':alt['actual_noise_scaled_RMS']})
    return forecast


def translation_diagnostic(primary,retake,band,options=None,maximum_shift_mm=1.8,minimum_reach=.12):
    independent(primary,retake)
    bound=real(maximum_shift_mm,'Maximum allowed physical diagnostic translation in mm',.18,6.)
    reach=real(minimum_reach,'Minimum common physical measurement reach',.01,.95)
    other=near_frequency(retake,primary.drives[band].hz)
    config=FitOptions.read(options)
    result_grid=config.grid(Geometry(primary,band))
    first=_construct(primary,band,result_grid,config)
    after=_construct(retake,other,result_grid,config)
    if tuple(x.id for x in first.kinds)!=tuple(x.id for x in after.kinds):
        raise Invalid('Physical matching needs identical actual magnetic material standards.')
    source=ShiftDesign.from_results(first,after)
    support=(first.reach>=reach)&(after.reach>=reach)
    eligible=support.all(axis=0)
    if eligible.sum()<22:
        raise Invalid('Too little common observed physical space remains for a translation diagnostic.')
    a=np.linspace(-bound,bound,13)
    matches=np.stack(np.meshgrid(a,a),axis=-1).reshape(-1,2)
    choice=_weighted_positions(source,eligible,matches,bound*.30)
    baseline=np.zeros(2)
    minimum=min((bound*.19),.22)
    refined=[]
    for pre_cost,pick in choice[:5]:
        box=[(max(-bound,i-bound*.22),min(bound,i+bound*.22)) for i in pick]
        fine=minimize(lambda x:_residue(x,source,eligible),pick,method='Powell',bounds=box,
                      options={'maxiter':32,'xtol':.003,'ftol':.001})
        result=np.asarray(fine.x if fine.fun<pre_cost else pick)
        grade=_residue(result,source,eligible)
        if not any(np.linalg.norm(old[1]-result)<minimum for old in refined):
            refined.append((grade,result))
    if not refined:
        raise Invalid('No stable translation solution was supported by the actual spatial data.')
    refined.sort(key=lambda one:one[0])
    top_score,chosen=refined[0]
    unused=_held_pixels(source,chosen,eligible)
    original=_held_pixels(source,baseline,eligible)
    integrity=[]
    mask=[]
    for a,b in zip(source.before,source.previous_mask):
        region,known=source.field_shift(a,b,chosen)
        integrity.append(np.where(known,region,0.))
        mask.append(known)
    raw=np.asarray(integrity)
    observed=np.stack(mask)&source.next_mask
    service=after.work[0]
    hardware=_inventories(service,first.computed.values,raw.reshape(-1))
    aligned=float(unused['observed_independent_image_RMS_mg'])
    initial=float(original['observed_independent_image_RMS_mg'])
    statuses=[x['matching_candidate_held_rms_uv']<x['unshifted_source_image_held_rms_uv'] for x in hardware]
    uncertain=len(refined)>1 and refined[1][0]<=top_score*1.08
    confirmed=bool(aligned<initial*.90 and all(statuses) and not uncertain)
    proof={'diagnostic_offset_xy_mm':chosen.tolist(),'whole_shift_evidence':confirmed,
           'strongly_aliased_candidate_directions':uncertain,
           'before_that_same_holdout':original,'independent_after_spatial_holdout':unused,
           'competing_candidate_physical_shifts':[{'shift_xy_mm':point.tolist(),'fitted_spatial_residual_mg':score} for score,point in refined],
           'second_actual_coil_holdout_forecast':hardware,'mean_actual_support_threshold':reach,
           'basis':'Physically compare a proposed translation. The independent-return decision retains the independently surveyed input coordinates.',
           'actual_duration_basis':[primary.visit,retake.visit]}
    raster=raw.sum(axis=0)
    residual=sum(np.where(observed,raw-after.maps,0.))
    common=observed.all(axis=0)
    return proof|{'registered_candidate_plane':scalars(result_grid,raster,common,'mg per cell'),
                  'candidate_difference_supported':scalars(result_grid,residual,common,'mg per cell')}
