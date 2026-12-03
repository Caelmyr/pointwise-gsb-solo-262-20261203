"""Reserved hardware phase references, correlated receiver noise and shared waveform checks."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.stats import chi2

from .receive import Receive, fit_harmonics, iq
from .units import Invalid, integer


@dataclass(frozen=True)
class NoiseCoupling:
    archive_id: str
    covariance_uv2: np.ndarray
    shrinkage: float
    accepted: tuple
    held: tuple
    held_energy: np.ndarray
    held_count: int
    common_reference_floor: float
    restricted_std: np.ndarray

    @property
    def calculated(self):
        return np.sqrt(np.maximum(np.diag(self.covariance_uv2),1e-12))

    @property
    def correlation(self):
        scales=self.calculated
        return self.covariance_uv2/np.outer(scales,scales)

    def public(self,labels):
        relative=np.linalg.eigvalsh(self.covariance_uv2)
        return {'archive_id':self.archive_id,'coil_channels':list(labels),'regularized_covariance_uv2':self.covariance_uv2.tolist(),
                'held_observed_energy_per_channel':self.held_energy.tolist(),'training_sample_count_by_channel':self.restricted_std.tolist(),
                'raw_noise_uv':self.calculated.tolist(),'native_blank_used_indices':list(self.accepted),
                'native_blank_held_indices':list(self.held),'joint_native_held_count':self.held_count,
                'joint_noise_correlation':self.correlation.tolist(),'correlated_shrink_ratio':self.shrinkage,
                'eigenvalue_range_uv2':[float(relative.min()),float(relative.max())],
                'relative_receiver_correlation_condition':float(relative.max()/max(relative.min(),1e-18)),
                'minimum_stated_signal_variance_uv2':self.common_reference_floor**2}


def _blank_stack(native,band,sweep,receive):
    cols=len(native.receivers)
    data=native.parts
    time=data['blank_clock_s'][band,sweep]
    arrays=data['blank_adc'][band,sweep]
    support=data['blank_support'][band,sweep].copy()
    width=len(time[0])
    raw=np.zeros((native.nblanks,width,cols))
    for c,coil in enumerate(native.receivers):
        source=arrays[:,:,c]
        use=(abs(source.astype(np.int32))<coil.adc_full_scale)&support[:,:,c]
        profile=receive.blank(sweep,c)
        caps=source.astype(float)*coil.uv_per_code
        baseline=np.stack([profile.predict(times) for times in time])
        residual=caps-baseline
        support[:,:,c]=use
        raw[:,:,c]=residual
    return raw,support


def _weighted_covariance(records,channels,support,floor):
    n=len(channels)
    result=np.zeros((n,n))
    weight=np.zeros((n,n))
    raw_std=[]
    for i in range(n):
        one=support[...,i]
        active=records[...,i][one]
        if len(active)<60:
            raise Invalid('The independent blank needs 60 original samples on each physical coil.')
        level=np.std(active,ddof=1)
        result[i,i]=max(level,channels[i].noise_uv,floor)**2
        weight[i,i]=len(active)
        raw_std.append(level)
        for j in range(i):
            joint=one&support[...,j]
            if joint.sum()>=40:
                peer=np.vstack((records[...,i][joint],records[...,j][joint]))
                cov=np.cov(peer,ddof=1)[0,1]
                result[i,j]=result[j,i]=cov
                weight[i,j]=weight[j,i]=int(joint.sum())
    shape=np.diag(np.diag(result))
    diagonal=np.sqrt(np.diag(result))
    pair=result/np.outer(diagonal,diagonal)
    weakest=np.linalg.eigvalsh(pair)[0]
    mix=float(max(.08,min(.94,(.10-weakest)/(1-weakest)))) if weakest<.10 else .08
    covariance=(1.-mix)*result+mix*shape
    return covariance,weight,mix,raw_std


def independent_noise(native,band,sweep):
    receive=Receive(native,band)
    voltages,mask=_blank_stack(native,band,sweep,receive)
    select=np.arange(native.nblanks)%4!=1
    if select.sum()<2 or (~select).sum()<1:
        raise Invalid('The noise qualification needs distinct training and held empty-fixture cycles.')
    quiet=min(one.noise_uv for one in native.receivers)
    result,weights,scale,_=_weighted_covariance(voltages[select],native.receivers,mask[select],max(quiet*.5,1e-8))
    held=np.flatnonzero(~select)
    accepted=np.flatnonzero(select)
    support_all=mask[held].all(axis=2)
    count=int(support_all.sum())
    if count<30:
        raise Invalid('No jointly supported independent held noise samples across the selected coils.')
    tested=voltages[held][support_all]
    factor=np.linalg.cholesky(result)
    score=np.linalg.solve(factor,tested.T)
    return NoiseCoupling(native.id,result,scale,tuple(accepted.tolist()),tuple(held.tolist()),np.mean(score**2,axis=1),count,
                         quiet*.5,np.diag(weights).astype(int))


def _score_relative(a,b,sign,chosen):
    energy=np.mean(a[chosen]*a[chosen])
    overlap=np.mean(a[chosen]*b[chosen]*sign)
    curvature=np.mean(b[chosen]*b[chosen])
    denominator=max(np.sqrt(energy*curvature),1e-12)
    gain=overlap/max(curvature,1e-12)
    error=np.sqrt(np.mean((a[chosen]-gain*b[chosen]*sign)**2))
    return float(gain),float(error),float(overlap/denominator)


def _compare_phases(left,right,frequency,coil_a,coil_b,order,mask):
    first=fit_harmonics(left.clock,left.signal_uv,mask,frequency,order,coil_a.delay_s,left.blank.measured_noise_uv,False)
    second=fit_harmonics(right.clock,right.signal_uv,mask,frequency,order,coil_b.delay_s,right.blank.measured_noise_uv,False)
    result=[]
    for i,(a,b,va,vb) in enumerate(zip(first.phasors,second.phasors,first.phasor_sigma,second.phasor_sigma),1):
        if abs(a)<=5*va or abs(b)<=5*vb:
            result.append({'physical_harmonic':i,'both_supported_by_noise':False,'true_harmonic_hz':frequency*i})
            continue
        ratio=b/a
        taken=(va/abs(a))**2+(vb/abs(b))**2
        result.append({'physical_harmonic':i,'true_harmonic_hz':frequency*i,
                       'both_supported_by_noise':True,'reverse_to_forward_harmonic_ratio':float(abs(ratio)),
                       'phase_difference_after_separate_calibrations_deg':float(np.degrees(np.angle(ratio))),
                       'joint_small_angle_std_deg':float(np.degrees(np.sqrt(taken))),
                       'physical_ratio_iq':iq(ratio).tolist(),
                       'receiver_phasor_uv':[iq(a).tolist(),iq(b).tolist()]})
    return result


def receiver_agreement(native,band,sweep,row,order=9):
    bar=integer(order,'Upper common observed harmonic',3,21)
    if len(native.receivers)<2:
        raise Invalid('Receiver agreement requires two separately calibrated original coils.')
    support=Receive(native,band)
    frequency=native.drives[band].hz
    verified=independent_noise(native,band,sweep)
    involved=[]
    data=[support.line(sweep,row,c) for c,_ in enumerate(native.receivers)]
    for indices in combinations(range(len(native.receivers)),2):
        i,j=indices
        one,two=data[i],data[j]
        common=one.support&two.support
        if common.sum()<max(48,3*(2*bar+1)):
            continue
        A,B=native.receivers[i],native.receivers[j]
        gain,residual,correlation=_score_relative(one.signal_uv,two.signal_uv,1.,common)
        h=_compare_phases(one,two,frequency,A,B,bar,common)
        shared=sum(row['both_supported_by_noise'] for row in h)
        clock_error=float(np.max(np.abs(one.clock[common]-two.clock[common])))
        covariance=verified.covariance_uv2[np.ix_([i,j],[i,j])]
        contrast=np.asarray([1.,-gain])
        expected=float(np.sqrt(contrast@covariance@contrast))
        metric=residual/max(expected,1e-12)
        significance=float(chi2.sf(metric**2*common.sum(),int(common.sum())))
        involved.append({'coil_pair_ids':[A.id,B.id],'clock_axis_peak_offset_s':clock_error,
                 'actual_samples_compared':int(common.sum()),'shared_instrument_calibrated_harmonics':shared,
                 'signal_waveform_relative_gain':gain,'native_time_waveform_correlation':correlation,
                 'native_unit_scaled_RMS_uv':residual,'held_blank_contrast_std_uv':expected,
                 'measured_deviation_significance_in_noise_only_model':significance,'matched_captured_harmonics':h})
    if not involved:
        raise Invalid('The original receiver channels have too little common actual support.')
    return {'physical_band':native.drives[band].public(),'sweep':native.sweeps[sweep].public(),
            'measured_y_mm':float(native.parts['row_station_mm'][row]),'independent_noise':
            verified.public([x.id for x in native.receivers]),'receiver_pair_measurements':involved}
