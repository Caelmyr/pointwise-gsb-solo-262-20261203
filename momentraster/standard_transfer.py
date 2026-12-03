"""Qualify observed material references across frequency drives and separate visits."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .magnetics import Material
from .reference import Calibration,collect
from .return_check import independent,near_frequency
from .units import Invalid, real


@dataclass(frozen=True)
class JointReference:
    estimates: tuple
    material: Material
    covariance: np.ndarray
    calibration_band_ids: tuple
    complete_checks: tuple
    normalized_rank: int
    validation_limit: float

    @property
    def last_comparison(self):
        return tuple(one for one in self.complete_checks if one['summarized_role']=='frequency holdout')

    @property
    def passed(self):
        return bool(self.last_comparison and all(one['passes'] for one in self.last_comparison))

    def public(self):
        return {'common_material_calibration':self.material.public(),
                'physical_bands_actually_fitted':list(self.calibration_band_ids),'independent_reference_count':len(self.estimates),
                'recorded_joint_parameter_covariance':self.covariance.tolist(),'fitted_independent_directions_rank':self.normalized_rank,
                'frequency_measurements':list(self.complete_checks),'independent_frequency_qualification':self.passed,
                'physical_noise_sigma_limit':self.validation_limit,'estimate_basis':'One field law calibrated using measured references with true physical held frequencies.'}


def _fit_params(value,base):
    v=np.exp(value)
    return Material(base.id,float(v[0]),float(v[1]),float(v[2]))


def _summarize_band(native,index,rows,material):
    band=native.drives[index]
    log=[one.summary(material) for one in rows]
    return {'physical_band':band.public(),'response_receipts':log,
            'strongest_validation_noise_ratio':max(one['withheld_noise_ratio'] for one in log),
            'physically_resolved_total_sample_count':sum(one['original_supported_samples'] for one in log)}


def combined_reference(native,standard,limit=3.5):
    requirement=real(limit,'Maximum independently held voltage residual in noise units',.9,12.)
    if len(native.drives)<3 or not any(one.hold for one in native.drives):
        raise Invalid('A broadband material calibration needs two actual fitting bands and an independent frequency original.')
    nominal=Material.from_reference(native.tracers[standard])
    draft=[]
    checks=[]
    for index,band in enumerate(native.drives):
        current=collect(native,index,standard)
        use=tuple(one for one in current if one.role=='training')
        held=tuple(one for one in current if one.role=='held')
        if not use or not held:
            raise Invalid('Frequency material calibration needs supported coil traces in all claimed bands.')
        if not band.hold:
            draft.append((index,use))
        checks.append((index,current if band.hold else held))
    if len(draft)<2:
        raise Invalid('The true fitting recordings span fewer than two actual frequencies.')
    train=tuple(value for _,rows in draft for value in rows)
    origin=np.log([nominal.saturation_mT,nominal.tau_us,1.])
    margin=np.log([2.6,5.,1.7])
    def evaluate(params):
        model=_fit_params(params,nominal)
        return np.r_[np.concatenate([one.residual(model) for one in train]),(params-origin)/(margin*2)]
    fit=least_squares(evaluate,origin,bounds=(origin-margin,origin+margin),max_nfev=25,ftol=1e-7)
    if np.linalg.matrix_rank(fit.jac)<3:
        raise Invalid('The actual shared reference data cannot resolve three physical response parameters.')
    whitened=np.dot(fit.fun,fit.fun)/max(len(fit.fun)-3,1)
    covariance=np.linalg.pinv(fit.jac.T@fit.jac,hermitian=True)*max(float(whitened),1.)
    chosen=_fit_params(fit.x,nominal)
    reads=[]
    for ix,rows in checks:
        package=_summarize_band(native,ix,rows,chosen)
        package['summarized_role']='frequency holdout' if native.drives[ix].hold else 'independent direction at fitting frequency'
        package['passes']=bool(package['strongest_validation_noise_ratio']<=requirement)
        reads.append(package)
    return JointReference(train,chosen,covariance,tuple(native.drives[index].id for index,_ in draft),tuple(reads),3,requirement)


def _prediction_table(reference,actual,channel,limit):
    entries=[]
    for target in actual.data+actual.independent:
        if target.coil.id!=channel and channel is not None:
            continue
        using=target.summary(reference.learned)
        old=target.summary(actual.learned)
        status=using['withheld_noise_ratio']<=limit
        entries.append({'measured_direction':target.scope.direction,'actual_channel':target.coil.id,
                        'native_usage':target.role,'current_actually_calibrated_rms_uv':old['true_RMS_uv'],
                        'borrowed_material_parameters_rms_uv':using['true_RMS_uv'],
                        'baseline_normalization_noise_uv':using['raw_independent_blank_noise_uv'],
                        'comparison_sigma':using['withheld_noise_ratio'],
                        'borrowed_qualification':bool(status),'actual_receipt_times_s':[using['first_clock_s'],using['last_clock_s']]})
    if not entries:
        raise Invalid('The requested material retake channel is not physically recorded.')
    return entries


def transferred_reference(primary,target,band,material,maximum=3.7,channel=None):
    independent(primary,target)
    other=near_frequency(target,primary.drives[band].hz)
    old=Calibration(primary,band)
    later=Calibration(target,other)
    a=old.material(material)
    main=primary.tracers[material]
    target_id,selection=target.material(main.id)
    b=later.material(target_id)
    gap=abs(main.temperature_C-selection.temperature_C)
    cap=real(maximum,'Independent material transfer voltage limit in noise units',.6,20.)
    if not a.accepted or not b.accepted:
        raise Invalid('The original and second material calibration must each validate on their own independent waveform.')
    result=_prediction_table(a,b,channel,cap)
    reverse=_prediction_table(b,a,channel,cap)
    reported=[v for v in result+reverse if v['native_usage']=='held']
    outcome=bool(reported and all(v['borrowed_qualification'] for v in reported))
    relative=(b.learned.tau_us-a.learned.tau_us)
    return {'family':main.id,'original_material_reference':a.learned.public(),'new_independent_material_reference':b.learned.public(),
            'stated_temperatures_C':[main.temperature_C,selection.temperature_C],'native_temperature_delta_c':gap,
            'reference_relaxation_difference_us':relative,'same_frequency_hz':primary.drives[band].hz,
            'source_acquisition_identities':[primary.id,target.id],'source_coil_gain_separate_in_each_visit':True,
            'second_actual_held_xspace_forecast':result,'first_actual_held_xspace_forecast':reverse,
            'admitted_with_independent_current_material_readback':outcome,
            'receipt_basis':'Each material model is compared against the other native coils, field trajectory and clocks.'}
