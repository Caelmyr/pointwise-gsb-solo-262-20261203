"""Estimate the actual material/receiver response from separately scanned calibration pellets."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .magnetics import Material, acquired_unit_signals, waveform_resolution
from .receive import Receive, fit_harmonics, iq
from .tracking import Geometry
from .units import Invalid, real


@dataclass(frozen=True)
class ReferenceLine:
    scope: object
    coil: object
    coordinates: np.ndarray
    observed: object
    truth_mass: float
    role: str
    actual_hz: float
    field: np.ndarray
    point: np.ndarray
    support: np.ndarray

    @property
    def sigma(self):
        return self.observed.blank.measured_noise_uv

    @property
    def supported_samples(self):
        return int(self.support.sum())

    def response(self,material):
        clock=self.observed.clock[None,:]
        columns=acquired_unit_signals(self.coordinates[None,:,:],clock,self.actual_hz,
                               self.point[None,:],self.field,self.coil,material)[0,:,0]
        return self.truth_mass*columns

    def residual(self,material):
        model=self.response(material)
        delta=model-self.observed.signal_uv
        return delta[self.support]/self.sigma

    def summary(self,material):
        model=self.response(material)
        truth=self.observed.signal_uv
        mask=self.support
        delta=truth-model
        spread=float(np.sqrt(np.mean(delta[mask]**2)))
        return {'scope_id':self.scope.id,'use':self.role,'receiver':self.coil.id,'original_supported_samples':self.supported_samples,
                'raw_independent_blank_noise_uv':self.sigma,'true_RMS_uv':spread,'withheld_noise_ratio':spread/self.sigma,
                'first_clock_s':float(self.observed.clock[0]),'last_clock_s':float(self.observed.clock[-1]),
                'largest_true_moment_voltage_uv':float(max(abs(truth[mask]))),
                'first_qualified_source_sample_s':float(self.observed.clock[np.flatnonzero(mask)[0]])}

    def phasors(self,material,order):
        model=self.response(material)
        clock=self.observed.clock
        opts=dict(actual_hz=self.actual_hz,through=order,delay=self.coil.delay_s,noise_floor=self.sigma,keep_holdout=False)
        measured=fit_harmonics(clock,self.observed.signal_uv,self.support,**opts)
        predicted=fit_harmonics(clock,model,self.support,**opts)
        ratio=np.divide(measured.phasors,predicted.phasors,out=np.zeros_like(predicted.phasors),
                        where=abs(predicted.phasors)>self.sigma/20)
        return {'receiver':self.coil.id,'direction':self.scope.direction,
                'measured_with_electronic_phase_removed':measured.public(),
                'predicted_with_electronic_phase_removed':predicted.public(),
                'observed_to_predicted_iq':iq(ratio).tolist()}


def collect(native,band,standard,geometry=None,receive=None):
    field=Geometry(native,band) if geometry is None else geometry
    evidence=Receive(native,band) if receive is None else receive
    main=native.tracers[standard]
    near=int(np.argmin(abs(native.parts['row_station_mm']-main.xy_mm[1])))
    lines=[]
    for si,source in enumerate(native.sweeps):
        motion=field.sweep(si).tracks[near]
        if not motion.admitted:
            continue
        for ci,receiver in enumerate(native.receivers):
            raw=evidence.material(si,standard,ci)
            known=motion.known&raw.support
            if known.sum()<48:
                continue
            lines.append(ReferenceLine(source,receiver,motion.model,raw,main.mass_mg,source.use,
                              native.drives[band].hz,np.asarray(native.hall.gradient),np.asarray(main.xy_mm),known))
    return tuple(lines)


@dataclass(frozen=True)
class ReferenceFit:
    normal: Material
    learned: Material
    errors: np.ndarray
    weighted_condition: float
    independent: tuple
    data: tuple
    original_sigma_s: np.ndarray
    frequency: float
    captures: dict
    allowed_weighted_rms: float
    evaluated: int

    @property
    def holdout(self):
        return tuple(line.summary(self.learned) for line in self.independent)

    @property
    def accepted(self):
        report=self.holdout
        return bool(report and max(row['withheld_noise_ratio'] for row in report)<=self.allowed_weighted_rms)

    def public(self,harmonic_detail=False):
        core={'frequency_hz':self.frequency,'material':self.learned.public(),'original_priors':self.normal.public(),
              'model_parameter_log_covariance':self.errors.tolist(),'param_std_estimate':self.original_sigma_s.tolist(),
              'regularized_material_fit_condition':self.weighted_condition,'observed_inversion_count':self.evaluated,
              'qualified':self.accepted,'held_sigma_limit':self.allowed_weighted_rms,'calibration_records':self.captures,
              'independent_held_configuration_count':len(self.independent),'independent_held_receipts':list(self.holdout),
              'fitting_receipts':[one.summary(self.learned) for one in self.data]}
        if harmonic_detail and self.independent:
            core['held_harmonic_measurements']=self.independent[0].phasors(self.learned,9)
        return core


def calibrate(native,band,standard,maximum_error=3.8,geometry=None,receive=None):
    source=native.tracers[standard]
    initial=Material.from_reference(source)
    options=collect(native,band,standard,geometry,receive)
    cap=real(maximum_error,'Independent material qualification standardized RMS',.7,10.)
    held=tuple(one for one in options if one.role=='held')
    train=tuple(one for one in options if one.role=='training')
    if len(train)<2 or not held or len({one.scope.id for one in train})<2:
        raise Invalid('Material calibration needs independently recorded forward, reverse and held physical sweeps.')
    start=np.log([source.saturation_mT,source.tau_us,1.])
    width=np.log([3.,4.,1.5])
    def gains(point):
        m,s,k=np.exp(point)
        return Material(source.id,float(m),float(s),float(k))
    def residual(point):
        candidate=gains(point)
        raw=np.concatenate([line.residual(candidate) for line in train])
        return np.r_[raw,(point-start)/width*.44]
    optimum=least_squares(residual,start,bounds=(start-width,start+width),max_nfev=25,ftol=2e-6,xtol=1e-7)
    singular=np.linalg.svd(optimum.jac,compute_uv=False)
    if singular[-1]<=1e-8:
        raise Invalid('Actual calibration does not separately resolve magnetic width, relaxation and receiver strength.')
    condition=float(singular[0]/singular[-1])
    n=len(optimum.fun)
    covariance=np.linalg.pinv(optimum.jac.T@optimum.jac,hermitian=True)*max(float(optimum.fun@optimum.fun/(n-3)),1.)
    normalized=gains(optimum.x)
    out=np.sqrt(np.maximum(np.diag(covariance),0))*np.exp(optimum.x)
    return ReferenceFit(initial,normalized,covariance,condition,held,train,out,native.drives[band].hz,
                        {'training_sweeps':sorted({line.scope.id for line in train}),
                         'held_sweeps':sorted({line.scope.id for line in held}),
                         'actual_control_mass_mg':source.mass_mg,'actual_control_temperature_C':source.temperature_C,
                         'reference_native_site_mm':source.xy_mm,'phase_axis_basis':native.hall.sensor_id},
                        cap,int(optimum.nfev))


class Calibration:
    def __init__(self,native,band,geometry=None,receive=None):
        self.native=native
        self.band=band
        self.geometry=geometry if geometry is not None else Geometry(native,band)
        self.receive=receive if receive is not None else Receive(native,band)
        self._storage={}

    def material(self,standard):
        if standard not in self._storage:
            self._storage[standard]=calibrate(self.native,self.band,standard,geometry=self.geometry,receive=self.receive)
        return self._storage[standard]

    def qualified(self,standards):
        valid=[]
        withheld=[]
        for item in standards:
            read=self.material(item)
            if read.accepted:
                valid.append(read)
            else:
                withheld.append(self.native.tracers[item].name)
        if not valid:
            raise Invalid('Selected material waveforms disagree with independent held physical standards.')
        return tuple(valid),withheld


def material_report(original,band,standard):
    local=calibrate(original,band,standard)
    chosen=local.learned
    numeric=waveform_resolution(original.drives[band].hz,chosen.tau_us,original.drives[band].half_span_mm,
                               chosen.saturation_mT,float(np.linalg.norm(original.hall.gradient[0])))
    return local.public(harmonic_detail=True)|{'analytical_spatial_resolution':numeric,'certificate':original.tracers[standard].public()}


def independent_reference_sweep(native,standard):
    directions=[]
    for j,band in enumerate(native.drives):
        case=calibrate(native,j,standard)
        fields=case.public(False)
        directions.append({'band':band.public(),'estimated_material_parameters':case.learned.public(),
                           'qualification':case.accepted,'limiting_residual_std':max(m['withheld_noise_ratio'] for m in fields['independent_held_receipts']),
                           'tau_standard_error_us':float(case.original_sigma_s[1])})
    tau=[group['estimated_material_parameters']['verified_relaxation_us'] for group in directions if group['qualification']]
    norm=max(np.mean(tau),1e-8) if len(tau)>0 else None
    return {'independent_material_frequency_series':directions,
            'materials_consistent_relative_tau_span':None if norm is None else float(np.ptp(tau)/norm),
            'matched_native_material_id':native.tracers[standard].id}
