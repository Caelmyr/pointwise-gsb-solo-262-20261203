"""Measure the real waveform and spatial authority lost at a receiver stop band."""

from dataclasses import dataclass

import numpy as np

from .inventory import FitOptions, Recovery, compile_band, invert
from .receive import Receive, fit_harmonics
from .resolution import scalars
from .units import Invalid, integer


@dataclass(frozen=True)
class Projection:
    group: np.ndarray
    fitted: np.ndarray
    mask: np.ndarray
    orders: tuple
    retained_count: int

    def public(self):
        known=self.mask
        maximum=float(np.max(abs(self.fitted[known])))
        return {'physically_matched_harmonics':list(self.orders),'supported_fit_observations':self.retained_count,
                'original_samples_of_temporal_line':len(known),'retained_component_maximum_uv':maximum,
                'coefficient_amplitude_uv':np.hypot(self.group[1::2],self.group[2::2]).tolist(),
                'baseline_removed_uv':float(self.group[0])}


def _remove_specific(signal,t,support,frequency,orders):
    rel=(t-t[0])*2*np.pi*frequency
    pieces=[np.ones(len(rel))]
    for h in orders:
        if np.median(np.diff(t))*frequency*h>.47:
            raise Invalid('One selected stop-band harmonic exceeds its actual recorded cadence.')
        pieces.extend([np.cos(rel*h),np.sin(rel*h)])
    A=np.column_stack(pieces)
    subset=A[support]
    if len(subset)<max(20,4*len(pieces)):
        raise Invalid('The stop-band fit is not supported by the actual physical samples.')
    x,_,rank,values=np.linalg.lstsq(subset,signal[support],rcond=1e-9)
    if rank!=len(pieces) or values[0]/values[-1]>80.:
        raise Invalid('The real mask cannot resolve all the declared physical stop-band harmonics.')
    return Projection(x,A@x,support,orders,int(support.sum()))


def analyze_wave_stopband(native,band,sweep,row,channel,orders):
    if not isinstance(orders,list) or not 1<=len(orders)<=8:
        raise Invalid('Give one to eight measured physical harmonics to compare for removal.')
    omit=tuple(sorted({integer(one,'Physical harmonic',1,24) for one in orders}))
    obs=Receive(native,band)
    original=obs.line(sweep,row,channel)
    known=original.support
    raw=original.signal_uv
    f=native.drives[band].hz
    clock=original.clock
    projection=_remove_specific(raw,clock,known,f,omit)
    remaining=raw-projection.fitted
    upper=max(9,max(omit))
    before=fit_harmonics(clock,raw,known,f,upper,noise_floor=original.blank.measured_noise_uv,keep_holdout=False)
    after=fit_harmonics(clock,remaining,known,f,upper,noise_floor=original.blank.measured_noise_uv,keep_holdout=False)
    measured_write=[]
    for i,(original_h,removed_h) in enumerate(zip(before.phasors,after.phasors),1):
        peak=max(float(abs(original_h)),1e-9)
        measured_write.append({'order':i,'true_hz':i*f,'measured_voltage_norm_uv':peak,
                               'residual_harmonic_uv':float(abs(removed_h)),'retained_fraction':float(abs(removed_h)/peak),
                               'specified_in_stopband':i in omit})
    delta=float(np.linalg.norm(remaining[known])/max(np.linalg.norm(raw[known]),1e-8))
    return {'actual_pickup_source':native.sweeps[sweep].public(),'actual_instrument_channel':native.receivers[channel].public(),
            'true_frequency_hz':f,'specimen_original_time_s':clock.tolist(),'raw_before_stopband_uv':raw.tolist(),
            'calibrated_after_stopband_uv':remaining.tolist(),'original_support':known.tolist(),
            'physical_stopband_fit':projection.public(),'retained_l2_signal_fraction':delta,
            'actual_independent_spectrum_comparison':measured_write,'actual_independent_blank_noise_uv':original.blank.measured_noise_uv}


def _inverse_model(native,band,fit,canvas=None):
    model=compile_band(native,band,fit,grid=canvas)
    A,y=model.design
    response=invert(A,y,model.grid,len(model.materials),fit)
    return model,Recovery(response,model.materials,model.grid,(model,),{})


def _matrix_orders(a,b,shape):
    norm1=np.linalg.norm(a,axis=0)
    norm2=np.linalg.norm(b,axis=0)
    ratios=norm2/np.maximum(norm1,1e-12)
    return ratios.reshape(shape)


def compare_stopband(native,band,settings=None,upper=1):
    import dataclasses
    k=integer(upper,'Number of unavailable low harmonics',1,4)
    raw=FitOptions.read(settings)
    before=dataclasses.replace(raw,erase=0)
    chosen=dataclasses.replace(raw,erase=k)
    a,x=_inverse_model(native,band,before)
    b,y=_inverse_model(native,band,chosen,a.grid)
    grid=a.grid
    covered=x.masks&y.masks
    normal=x.maps
    filtered=y.maps
    ratios=_matrix_orders(a.design[0],b.design[0],normal.shape)
    summaries=[]
    for i,rec in enumerate(a.materials):
        active=covered[i]
        difference=filtered[i,active]-normal[i,active]
        data={'actual_material':rec.id,'retained_actual_cells':int(active.sum()),
              'original_raw_inverse_mass_mg':float(normal[i,active].sum()),
              'inferred_stopband_mass_mg':float(filtered[i,active].sum()),
              'true_spatial_absolute_mass_difference_mg':float(np.sum(abs(difference))),
              'median_remaining_detector_sensitivity':float(np.median(ratios[i,active])) if active.any() else None}
        summaries.append(data)
    common=covered.any(axis=0)
    if not common.any():
        raise Invalid('No physically identifiable image support appears under both receiver responses.')
    image=filtered.sum(axis=0)-normal.sum(axis=0)
    original_test=x.public()['separately_observed_bands'][0]['actual_held_readings']
    new_test=y.public()['separately_observed_bands'][0]['actual_held_readings']
    positive=ratios.mean(axis=0)
    return {'true_frequency_hz':native.drives[band].hz,'analytical_stopband_upper_harmonic':k,
            'real_retained_forward_image':scalars(grid,filtered.sum(axis=0),common,'mg per cell'),
            'difference_using_same_physical_receivers':scalars(grid,image,common,'mg per cell'),
            'retained_subspace_relative_image':scalars(grid,positive,common,'relative measured induction sensitivity'),
            'normal_whole_band_actual_holdout':original_test,'filtered_physical_band_filtered_holdout':new_test,
            'observed_material_inversion_impact':summaries,
            'meaning':'The modeled loss of harmonic observations is applied to the actual sample support and held data. The input bytes remain intact.'}
