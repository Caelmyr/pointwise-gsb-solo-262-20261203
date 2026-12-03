"""Independent pulse chronology, physical trigger uncertainty and phase coverage."""

from dataclasses import dataclass

import numpy as np

from .receive import Receive, fit_harmonics
from .tracking import Geometry
from .units import Invalid, real


@dataclass(frozen=True)
class ClockStatistics:
    epoch: float
    last: float
    actual_duration_s: float
    nominal_tick_s: float
    typical_sample_frequency_hz: float
    sample_error_rms_s: float
    median_jitter_s: float
    max_interval_s: float
    minimum_interval_s: float
    circular_largest_phase_gap_rad: float
    time_support: np.ndarray

    @classmethod
    def create(cls,raw,support,fundamental):
        t=np.asarray(raw)
        used=np.asarray(support,bool)
        if t.ndim!=1 or t.shape!=used.shape or int(used.sum())<12:
            raise Invalid('Actual timing statistics require at least twelve measured clock supports.')
        distances=np.diff(t)
        step=float(np.median(distances))
        ages=np.arange(len(t))*step+t[0]
        delta=(t-ages)
        physical=delta[used]
        angles=np.sort(np.mod((t[used]-t[0])*fundamental,1.))
        spans=np.diff(np.r_[angles,angles[0]+1])
        return cls(float(t[0]),float(t[-1]),float(np.ptp(t)),step,1/step,
                   float(np.sqrt(np.mean(physical**2))),float(np.median(abs(physical-np.median(physical)))),
                   float(distances.max()),float(distances.min()),float(spans.max()*2*np.pi),used)

    def public(self):
        return {'first_actual_sample_s':self.epoch,'last_actual_sample_s':self.last,'timing_window_s':self.actual_duration_s,
                'median_inter_sample_step_s':self.nominal_tick_s,'nominal_observed_hz':self.typical_sample_frequency_hz,
                'original_adjusted_clock_jitter_RMS_s':self.sample_error_rms_s,'median_clock_jitter_s':self.median_jitter_s,
                'actual_max_min_step_s':[self.max_interval_s,self.minimum_interval_s],
                'largest_unmeasured_circular_phase_gap_rad':self.circular_largest_phase_gap_rad,
                'actual_usable_times':int(self.time_support.sum())}


def _center_crossings(clock,position,velocity,support):
    used=support[:-1]&support[1:]
    coordinates=position[:,0]
    split=(coordinates[:-1]*coordinates[1:])<=0
    index=np.flatnonzero(used&split&(abs(np.diff(coordinates))>.0002))
    output=[]
    for at in index:
        a,b=coordinates[at:at+2]
        phase=-a/(b-a)
        when=clock[at]+(clock[at+1]-clock[at])*phase
        current=velocity[at,0]*(1-phase)+velocity[at+1,0]*phase
        yp=position[at,1]*(1-phase)+position[at+1,1]*phase
        output.append({'interpolated_held_crossing_s':float(when),'underlying_original_sample_indexes':[int(at),int(at+1)],
                       'crossing_direction':'increasing x' if current>0 else 'decreasing x',
                       'instantaneous_x_velocity_mm_s':float(current),'absolute_y_mm':float(yp)})
    return output


def _clock_spectrum(signed,basis,coils,native_f,tolerance):
    field=[]
    for c,(track,meta) in enumerate(zip(signed,coils)):
        common=track.support&basis
        choice=(np.arange(len(track.clock))%13==4)|~common
        first=fit_harmonics(track.clock,track.signal_uv,common,native_f,9,meta.delay_s,track.blank.measured_noise_uv,False)
        second=fit_harmonics(track.clock,track.signal_uv,~choice,native_f,9,meta.delay_s,track.blank.measured_noise_uv,False)
        used=abs(first.phasors)>8*first.phasor_sigma
        relative=np.degrees(np.angle(first.phasors*np.conj(second.phasors)))
        error=float(np.max(abs(relative[used]))) if used.any() else None
        outcome=bool(error is not None and error<=tolerance)
        field.append({'physical_receiver_id':meta.id,'number_of_originally_resolved_harmonics':int(used.sum()),
                      'same_support_holdback_phase_error_deg':error,'qualification':outcome,
                      'calibrated_receiving_delay_s':meta.delay_s,
                      'held_primary_phase_offset_deg':[float(v) if ok else None for v,ok in zip(relative,used)],
                      'withheld_actual_clock_points':int((common&choice).sum())})
    return field


def timing_report(native,band,sweep,row,phase_limit_deg=2.9):
    benchmark=real(phase_limit_deg,'Maximum independent clock phase disagreement in degrees',.05,45.)
    track=Geometry(native,band).sweep(sweep).tracks[row]
    intake=Receive(native,band)
    coils=native.receivers
    obs=[intake.line(sweep,row,i) for i in range(len(coils))]
    data=native.parts
    clocks=data['hall_clock_s'][band,sweep,row]
    frequency=native.drives[band].hz
    p=ClockStatistics.create(clocks,track.field_known,frequency)
    q=ClockStatistics.create(track.clock,track.known,frequency)
    motion=_center_crossings(track.clock,track.model,track.velocity,track.known)
    tx=_clock_spectrum(obs,track.known,coils,frequency,benchmark)
    gap=min(p.circular_largest_phase_gap_rad,q.circular_largest_phase_gap_rad)
    sigma=native.hall.clock_sigma_s
    jitter=np.hypot(p.sample_error_rms_s,q.sample_error_rms_s)
    combined=np.hypot(jitter,sigma)
    return {'actual_band':native.drives[band].public(),'sweep':native.sweeps[sweep].public(),'native_y_mm':float(data['row_station_mm'][row]),
            'receiver_clock':q.public(),'independent_hall_clock':p.public(),'supported_geometric_center_crossings':motion,
            'first_receiver_after_hall_start_s':float(track.clock[0]-clocks[0]),
            'combined_independent_clock_std_s':float(combined),'combined_phase_std_deg_fundamental':float(360*frequency*combined),
            'blind_coil_harmonic_time_split':tx,'actual_phase_agreement_limit_deg':benchmark,
            'lowest_maximum_reported_clock_phase_gap_rad':float(gap),
            'valid_native_close_sweeps':bool(len(motion)>=1 and all(row['qualification'] for row in tx))}


def audit_rows(native,band,sweep,gap_rad=.55):
    gap=real(gap_rad,'Maximum physical circular phase gap in radians',.04,np.pi)
    physics=Geometry(native,band).sweep(sweep)
    actual=native.drives[band].hz
    readings=[]
    columns=np.zeros((native.nrows,native.native_points))
    choices=np.zeros_like(columns,dtype=bool)
    for index,row in enumerate(physics.tracks):
        data=row.known
        clocks=row.clock
        if data.sum()<20:
            readings.append({'row':index,'physically_qualified':False,'message':'Not enough actual field and receiver times.'})
            continue
        measured=ClockStatistics.create(clocks,data,actual)
        approved=measured.circular_largest_phase_gap_rad<=gap
        columns[index]=360*actual*(clocks-clocks[0])-360*np.arange(len(clocks))/len(clocks)
        choices[index]=data
        readings.append({'row':index,'actual_station_y_coordinate_mm':float(native.parts['row_station_mm'][index]),
                         'actual_phase_gap_rad':measured.circular_largest_phase_gap_rad,
                         'available_center_crossings':_center_crossings(clocks,row.model,row.velocity,data),
                         'actual_supplied_original_fraction':float(np.mean(data)),
                         'physically_qualified':bool(approved)})
    return {'physical_band_hz':actual,'source_sweep':native.sweeps[sweep].public(),
            'native_log':readings,'fraction_of_actual_rows_meeting_qualification':sum(one['physically_qualified'] for one in readings)/len(readings),
            'actual_native_phase_deviation':{'values':columns.tolist(),'support':choices.tolist(),
                                           'row_station_mm':native.parts['row_station_mm'].tolist(),'unit':'degrees'},
            'max_acceptable_actual_phase_gap_rad':gap}
