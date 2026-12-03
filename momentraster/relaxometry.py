"""Inspect independent harmonic evidence for physical material relaxation."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .magnetics import Material
from .reference import Calibration,collect
from .receive import fit_harmonics,iq
from .units import Invalid, integer,real


@dataclass(frozen=True)
class ShapeObservation:
    sweep: str
    coil: str
    analogue_omega: np.ndarray
    observed_index: np.ndarray
    true_harmonics: np.ndarray
    physical_template: np.ndarray
    estimate_uncertainty_uv: np.ndarray
    supported_hz: float
    which: str

    def forward(self,tau,gain):
        time=tau*1e-6
        return gain*self.physical_template/(1+1j*self.analogue_omega*time)

    def residual(self,tau,gain):
        pred=self.forward(tau,gain)
        return (pred-self.true_harmonics)/self.estimate_uncertainty_uv

    def detail(self,tau,gain):
        pred=self.forward(tau,gain)
        delta=self.residual(tau,gain)
        return {'sweep':self.sweep,'receiver':self.coil,'actual_band_hz':self.supported_hz,'capture_role':self.which,
                'observed_phase_lag_deg':np.degrees(np.angle(self.true_harmonics*np.conj(self.physical_template))).tolist(),
                'modeled_phase_lag_deg':np.degrees(np.angle(pred*np.conj(self.physical_template))).tolist(),
                'harmonic_orders_used':self.observed_index.tolist(),
                'independent_weighted_wave_RMS':float(np.sqrt(np.mean(abs(delta)**2))),
                'actually_held_native_harmonics_iq_uv':iq(self.true_harmonics).tolist(),
                'forward_modeled_harmonics_iq_uv':iq(pred).tolist(),
                'known_original_division_noise_std_uv':self.estimate_uncertainty_uv.tolist()}


def _by_phase(reference,limit,capacity,width):
    frequency=reference.actual_hz
    observed=reference.observed
    kind=reference.scope
    coil=reference.coil
    physical=Material('near-static-response',width,.001,1.)
    baseline=reference.response(physical)
    source=fit_harmonics(observed.clock,observed.signal_uv,reference.support,frequency,limit,0.,reference.sigma,False)
    model=fit_harmonics(observed.clock,baseline,reference.support,frequency,limit,0.,reference.sigma,False)
    valid=(abs(source.phasors)>source.phasor_sigma*capacity)&(abs(model.phasors)>source.phasor_sigma*capacity)
    if valid.sum()<2:
        return None
    axis=np.arange(1,limit+1)
    omega=(2*np.pi*frequency*axis)[valid]
    return ShapeObservation(kind.id,coil.id,omega,axis[valid],source.phasors[valid],model.phasors[valid],
                            source.phasor_sigma[valid],frequency,reference.role)


def _solve(lines,first):
    guess=np.asarray([np.log(first),0.])
    def residual(value):
        tau,gain=np.exp(value)
        collect=np.concatenate([line.residual(tau,gain) for line in lines])
        return iq(collect).ravel()
    window=(np.log([.001,.35]),np.log([8000.,3.]))
    hit=least_squares(residual,guess,bounds=window,max_nfev=30,ftol=1e-6,gtol=1e-8)
    covariance=np.linalg.pinv(hit.jac.T@hit.jac,hermitian=True)
    scale=float(np.dot(hit.fun,hit.fun)/max(len(hit.fun)-2,1))
    if np.linalg.matrix_rank(hit.jac)<2:
        raise Invalid('The actual physical harmonic evidence cannot separate reference gain and relaxation.')
    return np.exp(hit.x),covariance*max(scale,1.),hit



def harmonic_relaxation(native,band,material,order=11,minimum_snr=4.):
    maximum=integer(order,'Highest physically retained material harmonic',4,22)
    snr=real(minimum_snr,'Minimum measured SNR of each harmonic',2.,16.)
    context=Calibration(native,band)
    measurement=context.material(material)
    if not measurement.accepted:
        raise Invalid('A physical harmonic relaxation estimate needs an independently checked material width.')
    reference=measurement.learned
    origin=collect(native,band,material,context.geometry,context.receive)
    segments=[]
    deferred=[]
    for raw in origin:
        chapter=_by_phase(raw,maximum,snr,reference.saturation_mT)
        if chapter is None:
            continue
        if chapter.which=='held':
            deferred.append(chapter)
        elif chapter.which=='training':
            segments.append(chapter)
    if len({x.sweep for x in segments})<2 or not deferred:
        raise Invalid('Harmonic evidence lacks independent forward, reverse and withheld native references.')
    (tau,gain),cov,answer=_solve(segments,reference.tau_us)
    sigma=float(np.sqrt(cov[0,0])*tau)
    training=[line.detail(tau,gain) for line in segments]
    hold=[line.detail(tau,gain) for line in deferred]
    out={'actual_frequency_hz':native.drives[band].hz,'magnetic_axis_reference':reference.public(),
         'same_material_estimated_relaxation_us':float(tau),'harmonic_derived_signal_coefficient':float(gain),
         'observed_parameter_relaxation_std_us':sigma,'weighted_log_parameter_covariance':cov.tolist(),
         'physical_maximum_harmonic':maximum,'measured_independent_minimum_harmonic_snr':snr,
         'actual_training_harmonic_examples':training,'actual_held_harmonic_comparisons':hold,
         'joint_harmonic_held_error_sigma_max':max(line['independent_weighted_wave_RMS'] for line in hold),
         'actual_numeric_evaluations':int(answer.nfev),
         'observed_distinct_sweep_directions':[d.sweep for d in segments]}
    other=[x['independent_weighted_wave_RMS'] for x in hold]
    return out|{'qualification':bool(max(other)<=5.),
                'calibration_basis':'Complex harmonic phase and amplitude against the retained direction-specific quasi-static response, not an independently refitted delay.'}


def _harmonic_range(contrasts):
    value=np.asarray(contrasts,dtype=float)
    return float(np.sqrt(np.mean(value**2))) if len(value) else None


def compare_harmonic_order(native,band,material,orders):
    if not isinstance(orders,list) or not 2<=len(orders)<=5:
        raise Invalid('Compare two to five independently resolvable harmonic processing windows.')
    indices=sorted({integer(value,'Actual harmonic window upper order',4,22) for value in orders})
    if len(indices)<2:
        raise Invalid('At least two distinct upper harmonic orders are needed.')
    results=[harmonic_relaxation(native,band,material,k) for k in indices]
    widths=[row['same_material_estimated_relaxation_us'] for row in results]
    avg=float(np.mean(widths))
    window=[]
    for k,report in zip(indices,results):
        calibration=report['magnetic_axis_reference']
        difference=report['same_material_estimated_relaxation_us']-calibration['verified_relaxation_us']
        gate={'last_harmonic':k,'raw_material_relaxation_us':report['same_material_estimated_relaxation_us'],
              'offset_to_reference_width_us':difference,
              'independent_held_max_sigma':report['joint_harmonic_held_error_sigma_max'],
              'current_harmonic_path_qualified':report['qualification']}
        window.append(gate)
    return {'independent_true_frequency_hz':native.drives[band].hz,'reported_windows':window,
            'relative_spread_across_measured_windows':float(np.ptp(widths)/avg),
            'raw_rms_time_window_shift_us':_harmonic_range([v-avg for v in widths])}
