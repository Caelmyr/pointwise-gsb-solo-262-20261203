"""Calibrated raw induction phasors and physical independent blank subtraction."""

from dataclasses import dataclass

import numpy as np

from .units import Invalid, integer, real


def iq(values):
    chosen=np.asarray(values,complex)
    return np.stack((chosen.real,chosen.imag),axis=-1)


def aps(signal,raw,limit):
    return np.asarray(raw,bool)&(np.abs(signal.astype(np.int32))<limit)


def time_basis(seconds,frequency,through,offset=0.):
    phase=(seconds-seconds[0])*2*np.pi*frequency+offset
    target=np.arange(1,through+1)
    return np.column_stack((np.ones(len(seconds)),np.cos(phase[:,None]*target),np.sin(phase[:,None]*target)))


@dataclass(frozen=True)
class Harmonics:
    physical_hz: float
    design_order: int
    constant: float
    phasors: np.ndarray
    phasor_sigma: np.ndarray
    predicted: np.ndarray
    residual: np.ndarray
    rank: int
    condition: float
    supported: int
    withheld: int
    withheld_rms: float
    used_rms: float

    def public(self,unit='µV'):
        magnitudes=abs(self.phasors)
        return {
            'actual_fundamental_hz':self.physical_hz,'maximum_harmonic':self.design_order,
            'dc_offset':self.constant,'noise_scale_unit':unit,
            'phasors':[{'harmonic':i,'actual_hz':i*self.physical_hz,'physical_value_iq':iq(raw).tolist(),
                        'magnitude':float(mag),'signed_phase_deg':float(np.degrees(np.angle(raw))),
                        'estimated_standard_error':float(sigma)}
                       for i,(raw,mag,sigma) in enumerate(zip(self.phasors,magnitudes,self.phasor_sigma),1)],
            'physical_design_rank':self.rank,'numerical_condition':self.condition,'fit_support_count':self.supported,
            'withheld_support_count':self.withheld,'actual_held_rms':self.withheld_rms,'used_rms':self.used_rms,
        }


def fit_harmonics(seconds,values,support,actual_hz,through,delay=0.,noise_floor=0.,keep_holdout=True):
    upper=integer(through,'Largest measured harmonic order',1,25)
    t=np.asarray(seconds,float)
    values=np.asarray(values,float)
    mask=np.asarray(support,bool)
    if t.ndim!=1 or t.shape!=mask.shape or t.shape!=values.shape or len(t)<29:
        raise Invalid('Harmonic reading requires aligned samples, timing and original support.')
    bracket=np.diff(t)
    if np.min(bracket)<=0 or np.median(bracket)*actual_hz*upper>=.47 or np.ptp(t[mask])<.7/actual_hz:
        raise Invalid('Actual receiver timing cannot resolve the requested harmonic order.')
    design=time_basis(t,actual_hz,upper)
    order=np.arange(len(t))
    held=mask&(order%11==3) if keep_holdout else mask.copy()
    used=mask&~held if keep_holdout else mask.copy()
    if used.sum()<2*(1+2*upper) or held.sum()<6:
        raise Invalid('The original support does not cover enough independent parts of the physical period.')
    active=design[used]
    fit,_,rank,scales=np.linalg.lstsq(active,values[used],rcond=1e-9)
    condition=float(scales[0]/max(scales[-1],1e-15))
    if rank!=design.shape[1] or condition>150:
        raise Invalid('The physically supported clock samples do not span this harmonic basis.')
    predicted=design@fit
    residual=values-predicted
    training=float(np.sqrt(np.mean(residual[used]**2)))
    forecast=float(np.sqrt(np.mean(residual[held]**2)))
    variance=max(np.dot(residual[used],residual[used])/max(1,used.sum()-rank),noise_floor**2)
    covariance=np.linalg.pinv(active.T@active,hermitian=True)*variance
    scale=np.diag(covariance)
    coefficients=(fit[1:1+upper]-1j*fit[1+upper:])*np.exp(2j*np.pi*actual_hz*delay*np.arange(1,upper+1))
    sigma=np.sqrt(scale[1:1+upper]+scale[1+upper:])
    return Harmonics(actual_hz,upper,float(fit[0]),coefficients,sigma,predicted,residual,int(rank),condition,int(used.sum()),int(held.sum()),forecast,training)


@dataclass(frozen=True)
class BlankProfile:
    frequency_hz: float
    means: np.ndarray
    covariance: np.ndarray
    accepted_repeats: tuple
    held_repeats: tuple
    held_trace_error_uv: float
    direct_harmonic_uv: float
    measured_noise_uv: float
    receiver_id: str

    def predict(self,clock):
        basis=time_basis(clock,self.frequency_hz,(len(self.means)-1)//2)
        return basis@self.means

    def public(self):
        return {'actual_hz':self.frequency_hz,'receiver':self.receiver_id,
                'current_independent_fit_repeats':list(self.accepted_repeats),'held_independent_blank_repeats':list(self.held_repeats),
                'held_blank_RMS_uv':self.held_trace_error_uv,'measured_background_residual_standard_uv':self.measured_noise_uv,
                'direct_feedthrough_fundamental_uv':self.direct_harmonic_uv,
                'baseline_uv':float(self.means[0]),'mean_model_coefficient_variance':np.diag(self.covariance).tolist()}


def _repeats(native,band,sweep,receiver,through):
    a=native.parts['blank_adc'][band,sweep,:,:,receiver]
    b=native.parts['blank_support'][band,sweep,:,:,receiver]
    t=native.parts['blank_clock_s'][band,sweep]
    config=native.receivers[receiver]
    sample=aps(a,b,config.adc_full_scale)
    data=a.astype(float)*config.uv_per_code
    capture=native.drives[band].hz
    manifest=[]
    for i,observed in enumerate(sample):
        if observed.sum()<max(20,3*(1+2*through)):
            continue
        phase=time_basis(t[i],capture,through)
        if np.ptp(t[i,observed])*capture<.7:
            continue
        X=phase[observed]
        row,_,rank,_=np.linalg.lstsq(X,data[i,observed],rcond=1e-9)
        if rank!=X.shape[1]:
            continue
        manifest.append((i,row,phase,observed,data[i]))
    return manifest


def blank_fit(native,band,sweep,receiver,through=5):
    selected=integer(through,'Blank pickup harmonic count',1,12)
    rows=_repeats(native,band,sweep,receiver,selected)
    if len(rows)<2:
        raise Invalid('This actual coil has too few independent timed blank captures for evaluation.')
    unused=rows[1::4]
    fits=[row for i,row in enumerate(rows) if i%4!=1]
    means=np.stack([one[1] for one in fits])
    avg=means.mean(axis=0)
    config=native.receivers[receiver]
    propagated=np.cov(means.T,ddof=1)/len(means) if len(means)>1 else np.eye(len(avg))*config.noise_uv**2
    errors=[]
    rank=[]
    for member,contour in ((fits,errors),(unused,rank)):
        for _,_,design,mask,voltage in member:
            error=voltage[mask]-design[mask]@avg
            contour.extend(error.tolist())
    if not rank:
        raise Invalid('The independent blank prediction needs a separate withheld original cycle.')
    actual=float(np.sqrt(np.mean(np.square(rank))))
    sigma=max(config.noise_uv,float(np.sqrt(np.mean(np.square(errors)))),actual*.65)
    return BlankProfile(native.drives[band].hz,avg,propagated,
                        tuple(one[0] for one in fits),tuple(one[0] for one in unused),actual,
                        float(np.hypot(avg[1],avg[1+selected])),sigma,config.id)


@dataclass(frozen=True)
class RecordedLine:
    raw_voltage_uv: np.ndarray
    signal_uv: np.ndarray
    support: np.ndarray
    clock: np.ndarray
    blank_uv: np.ndarray
    blank: BlankProfile
    source_id: str
    channel_id: str
    native_words: np.ndarray
    rail: np.ndarray

    def public(self):
        public=self.blank.public()
        values={'physical_receiver_time_s':self.clock.tolist(),'original_adc_codes':self.native_words.tolist(),
                'original_support':self.support.tolist(),'full_scale_capped':self.rail.tolist(),
                'gain_calibrated_raw_uv':self.raw_voltage_uv.tolist(),
                'predicted_independent_blank_uv':self.blank_uv.tolist(),
                'usable_signal_after_blank_uv':[float(value) if keep else None for value,keep in zip(self.signal_uv,self.support)],
                'source_sweep':self.source_id,'receiver_channel':self.channel_id,'blank_record':public}
        return values


class Receive:
    def __init__(self,original,band):
        self.original=original
        self.band=band
        self._reference={}

    def blank(self,sweep,channel):
        coordinate=sweep,channel
        if coordinate not in self._reference:
            self._reference[coordinate]=blank_fit(self.original,self.band,sweep,channel)
        return self._reference[coordinate]

    def line(self,sweep,row,channel):
        original=self.original
        config=original.receivers[channel]
        lines=original.parts
        raw=lines['receiver_adc'][self.band,sweep,row,:,channel]
        mask=lines['receiver_support'][self.band,sweep,row,:,channel]
        t=lines['receiver_clock_s'][self.band,sweep,row]
        measured=raw.astype(float)*config.uv_per_code
        baseline=self.blank(sweep,channel)
        background=baseline.predict(t)
        supported=aps(raw,mask,config.adc_full_scale)
        caps=~aps(raw,np.ones_like(mask),config.adc_full_scale)
        return RecordedLine(measured,measured-background,supported,t,background,baseline,
                            original.sweeps[sweep].id,config.id,raw,caps)

    def material(self,sweep,standard,channel):
        original=self.original
        cfg=original.receivers[channel]
        address=self.band,standard,sweep
        native=original.parts
        pair=native['reference_adc'][address][:,channel]
        mask=native['reference_support'][address][:,channel]
        t=native['reference_clock_s'][address]
        v=pair.astype(float)*cfg.uv_per_code
        blank=self.blank(sweep,channel)
        baseline=blank.predict(t)
        known=aps(pair,mask,cfg.adc_full_scale)
        return RecordedLine(v,v-baseline,known,t,baseline,blank,original.sweeps[sweep].id,cfg.id,
                            pair,abs(pair.astype(np.int32))>=cfg.adc_full_scale)

    def plane(self,sweep,channel,part='native'):
        current=self.original
        row=[]
        for index in range(current.nrows):
            data=self.line(sweep,index,channel)
            center=data.native_words if part=='native' else data.signal_uv
            row.append((np.asarray(center),data.support))
        observed=np.stack([one[0] for one in row])
        support=np.stack([one[1] for one in row])
        return {'values':observed.tolist(),'support':support.tolist(),'kind':part,
                'points_in_one_period':current.native_points,'row_station_mm':current.parts['row_station_mm'].tolist(),
                'frequency_hz':current.drives[self.band].hz,
                'unit':'signed ADC counts' if part=='native' else 'µV'}

    def blank_device(self):
        lines=[]
        for sweep in range(len(self.original.sweeps)):
            for channel in range(len(self.original.receivers)):
                report=self.blank(sweep,channel).public()
                report['sweep_id']=self.original.sweeps[sweep].id
                lines.append(report)
        return lines


def actual_harmonics(native,band,sweep,row,channel,through=9):
    original=Receive(native,band)
    raw=original.line(sweep,row,channel)
    hardware=native.receivers[channel]
    trial=fit_harmonics(raw.clock,raw.signal_uv,raw.support,native.drives[band].hz,through,hardware.delay_s,raw.blank.measured_noise_uv)
    full=trial.public()
    picking=trial.phasors
    even=np.abs(picking[1::2])
    odd=np.abs(picking[::2])
    report={'fundamental_removed_by_blank_model':raw.blank.direct_harmonic_uv,
            'physical_residual_odd_harmonic_norm_uv':float(np.linalg.norm(odd)),
            'physical_residual_even_harmonic_norm_uv':float(np.linalg.norm(even)),
            'receiver_phase_delay_subtracted_s':hardware.delay_s,'raw_coil':hardware.public(),
            'directional_sweep':native.sweeps[sweep].public(),'raw_coil_line':raw.public()}
    return full|report


def saturation_inventory(native,band):
    observed=native.parts['receiver_adc'][band]
    support=native.parts['receiver_support'][band]
    limits=np.asarray([one.adc_full_scale for one in native.receivers])
    capped=abs(observed.astype(np.int32))>=limits
    useful=support&~capped
    report=[]
    for j,tunnel in enumerate(native.sweeps):
        by_coil=[]
        for i,coil in enumerate(native.receivers):
            kept=useful[j,:,:,i]
            results=support[j,:,:,i]
            unfit=results&capped[j,:,:,i]
            by_coil.append({'channel':coil.id,'physical_samples':int(kept.size),'observed_without_clipping':int(kept.sum()),
                            'measured_clipped':int(unfit.sum()),'source_support_missing':int((~results).sum()),
                            'supported_line_positions':np.where(kept.sum(axis=1)>=28)[0].tolist()})
        report.append({'actual_sweep':tunnel.id,'entries':by_coil})
    return {'actual_frequency_hz':native.drives[band].hz,'sweep_preservation_summary':report}
