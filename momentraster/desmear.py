"""Bounded causal deblurring on actual raw receiver timing and physical scan coordinates."""

from dataclasses import dataclass

import numpy as np

from .magnetics import receiver_gain
from .reference import Calibration
from .receive import Receive, fit_harmonics, iq
from .tracking import Geometry
from .units import Invalid, integer, real
from .xspace import Accumulator, SpatialOptions, make_xspace


@dataclass(frozen=True)
class Restored:
    voltage_uv: np.ndarray
    characterized_uv: np.ndarray
    used: np.ndarray
    method: tuple
    source_harmonics: np.ndarray
    restored_harmonics: np.ndarray
    predictive_error_uv: float
    actual_std_uv: float
    independent_noise_ratio: float
    last_accepted_order: int

    def public(self,clock):
        return {'time_s':clock.tolist(),'raw_supported':[float(v) if ok else None for v,ok in zip(self.voltage_uv,self.used)],
                'temporally_conditioned_uv':[float(v) if ok else None for v,ok in zip(self.characterized_uv,self.used)],
                'actual_receiver_support':self.used.tolist(),'accepted_spectral_terms':list(self.method),
                'measured_audited_harmonics_iq_uv':iq(self.source_harmonics).tolist(),
                'restored_harmonics_iq_uv':iq(self.restored_harmonics).tolist(),
                'time_waveform_forward_replay_error_uv':self.predictive_error_uv,
                'independent_original_noise_uv':self.actual_std_uv,'forward_replay_standard_error':self.independent_noise_ratio,
                'largest_used_physical_harmonic':self.last_accepted_order}


def resample_phasors(clock,fundamental,phasors):
    phase=2*np.pi*fundamental*(clock-clock[0])
    lines=phase[:,None]*np.arange(1,len(phasors)+1)
    return np.real(np.exp(1j*lines)@phasors)


def _regularized_transfer(phasors,uncertainty,frequency,coil,decay,ceiling,multiple):
    index=np.arange(1,len(phasors)+1)
    angular=2*np.pi*frequency*index
    operator=np.exp(-1j*angular*coil.delay_s)/(1+1j*angular*(decay*1e-6))
    active_strength=abs(phasors)
    needed=uncertainty*multiple
    physical=active_strength>=needed
    regularization=np.divide(needed**2,np.maximum(active_strength**2,1e-14))
    unconstrained=np.conj(operator)/(abs(operator)**2+regularization*.35)
    norm=abs(unconstrained)
    damp=np.minimum(1.,ceiling/np.maximum(norm,1e-12))
    inverse=unconstrained*damp
    ready=physical&(abs(operator)>=1e-4)
    restored=np.where(ready,phasors*inverse,0.)
    return restored,operator,np.where(ready,norm*damp,0.),ready


def restore_waveform(line,clock,coil,actual_hz,material,order=13,maximum_gain=4.5,snr=3.):
    through=integer(order,'Upper physical frequency multiple for relaxation recovery',3,23)
    ceiling=real(maximum_gain,'Maximum measured temporal inverse amplification',1.,40.)
    snr=real(snr,'Minimum independent harmonic SNR',1.1,20.)
    native=fit_harmonics(clock,line.signal_uv,line.support,actual_hz,through,0.,line.blank.measured_noise_uv,False)
    restored,trans,gain,ready=_regularized_transfer(native.phasors,native.phasor_sigma,actual_hz,coil,
                                                   material.tau_us,ceiling,snr)
    if ready.sum()<2:
        raise Invalid('Too few actual receiver harmonics remain suitable for a resolved temporal response.')
    predicted=resample_phasors(clock,actual_hz,restored*trans)+native.constant
    reconstructed=resample_phasors(clock,actual_hz,restored)
    noise=line.blank.measured_noise_uv
    actual_rms=float(np.sqrt(np.mean((line.signal_uv[line.support]-predicted[line.support])**2)))
    options=[]
    for h,(a,s,g,b) in enumerate(zip(native.phasors,native.phasor_sigma,gain,ready),1):
        options.append({'harmonic':h,'actual_hz':actual_hz*h,'fitted_polluted_amplitude_uv':float(abs(a)),
                        'reported_harmonic_sigma_uv':float(s),'applied_inverse_amplitude':float(g),
                        'retained_independently_measured_harmonic':bool(b)})
    return Restored(line.signal_uv,reconstructed,line.support,tuple(options),native.phasors,restored,actual_rms,noise,
                    actual_rms/noise,int(np.flatnonzero(ready)[-1]+1))


def compensated_xspace(native,band,material_id,opts=None,through=13,inverse_cap=4.5,minimum_snr=3.):
    chosen,_=native.material(material_id)
    known=Calibration(native,band)
    qualification=known.material(chosen)
    if not qualification.accepted:
        raise Invalid('The actual calibration reference could not support a physical relaxation estimate.')
    material=qualification.learned
    spatial=SpatialOptions.create(native,known.geometry,opts)
    grid=spatial.grid
    evidence=Accumulator.allocate(grid)
    options_count=[]
    channels=range(len(native.receivers)) if spatial.receiver is None else (native.receiver(spatial.receiver)[0],)
    f=native.drives[band].hz
    physical_threshold=spatial.lower_relative_speed*native.drives[band].half_span_mm*2*np.pi*f
    withheld=[]
    for sweep,root in enumerate(native.sweeps):
        geometry=known.geometry.sweep(sweep)
        for ri,track in enumerate(geometry.tracks):
            for channel in channels:
                coil=native.receivers[channel]
                source=known.receive.line(sweep,ri,channel)
                use=track.known&source.support&(np.abs(track.velocity[:,0])>=physical_threshold)
                if spatial.direction!='both':
                    use&=track.velocity[:,0]*(1. if spatial.direction=='increasing x' else -1.)>0
                if use.sum()<25:
                    continue
                try:
                    actual=restore_waveform(source,track.clock,coil,f,material,through,inverse_cap,minimum_snr)
                except Invalid as error:
                    withheld.append({'sweep':root.id,'native_row':ri,'receiver':coil.id,'reason':str(error)})
                    continue
                views=track.model[use]
                velocities=track.velocity[:,0][use]
                sensitivity=receiver_gain(coil,views)
                source_normal=actual.characterized_uv[use]/(velocities*sensitivity)
                kept=[row['applied_inverse_amplitude'] for row in actual.method if row['retained_independently_measured_harmonic']]
                reported=max(float(np.linalg.norm(kept)/np.sqrt(len(kept))),1.)
                sigma=actual.actual_std_uv*reported/(abs(velocities)*sensitivity)
                evidence.record(grid,views,source_normal,velocities,sigma)
                options_count.append({'sweep_id':root.id,'independent_receiver':coil.id,'native_row_number':ri,
                                      'maximum_used_harmonic':actual.last_accepted_order,'physical_samples':int(use.sum()),
                                      'verified_replay_RMS_uv':actual.predictive_error_uv,'amplification_rms':reported})
    result=evidence.output(grid,spatial.minimum_points)
    if not result.mask.any():
        raise Invalid('No physical grid cell had enough original support after bounded temporal recovery.')
    untreated,_=make_xspace(native,band,opts)
    jointly=untreated.mask&result.mask
    residual=result.values-untreated.values
    comparison=float(np.sqrt(np.mean(residual[jointly]**2))) if jointly.any() else None
    return {'independent_reference_model':qualification.public(False),'received_frequency':native.drives[band].public(),
            'uncompensated_image':untreated.public(),'image':result.public(),'material_scope':material.public(),
            'actual_coil_time_replay':options_count,'physical_recovery_held_lines':withheld,
            'jointly_supported_image_cells':int(jointly.sum()),'measured_xspace_difference_RMS':comparison,
            'physically_limited_cancellation':'Causal voltage phase restoration under a mass reference. Unsupported physical sites remain missing.',
            'maximum_inverse_noise_amplification':inverse_cap}


def time_recovery_report(native,band,sweep,row,coil,material,through=13,maximum_gain=4.5):
    rule=Calibration(native,band)
    measured=rule.material(material)
    witness=rule.receive.line(sweep,row,coil)
    positions=rule.geometry.sweep(sweep).tracks[row]
    trace=restore_waveform(witness,positions.clock,native.receivers[coil],native.drives[band].hz,
                           measured.learned,through,maximum_gain)
    return {'material':measured.learned.public(),'measured_direction':native.sweeps[sweep].public(),
            'independent_held_material_check':measured.accepted,'direct_position_proof':positions.public(),
            'actual_voltage':trace.public(positions.clock),'observer_noise_check':witness.blank.public()}
