"""Independently measured field-free trajectories and actual time-to-plane support."""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator

from .units import Invalid, integer, real


@dataclass(frozen=True)
class PositionTrack:
    clock: np.ndarray
    positions: np.ndarray
    model: np.ndarray
    velocity: np.ndarray
    known: np.ndarray
    field_known: np.ndarray
    admitted: bool
    fitted_rms_mm: float
    true_holdout_rms_mm: float | None
    native_probe_support: int
    residual_limit_mm: float

    @property
    def counts(self):
        return int(self.known.sum()),int(self.field_known.sum())

    def public(self,take=True):
        fit,count=self.counts
        result={'receiver_position_support':fit,'native_probe_position_support':count,
                'supported_native_probe_samples':self.native_probe_support,
                'measured_geometric_fit_RMS_mm':self.fitted_rms_mm,
                'held_probe_residual_RMS_mm':self.true_holdout_rms_mm,
                'allowed_probe_residual_mm':self.residual_limit_mm,
                'decision':'physical track admitted' if self.admitted else 'physical track residual exceeds its survey support'}
        if take:
            result|={'native_time_s':self.clock.tolist(),'interpolated_probe_position_mm':_masked(self.positions,self.known),
                     'independent_fit_position_mm':_masked(self.model,self.known),
                     'instantaneous_velocity_mm_per_s':_masked(self.velocity,self.known),'physical_track_support':self.known.tolist(),
                     'probe_support':self.field_known.tolist()}
        return result


def _masked(values,support):
    return [line if used else None for line,used in zip(np.asarray(values).tolist(),support)]


def measured_field(adc,calibration):
    offset=np.asarray(calibration.dc_offset)
    step=np.asarray(calibration.field_per_code)
    mixed=(adc-offset)*step
    inverse=np.linalg.inv(calibration.coupling)
    return mixed@inverse.T


def field_free_location(field,calibration):
    """Hall probe is at the surveyed datum. The driven offset moves the field zero."""
    restore=np.linalg.inv(calibration.gradient)
    return np.asarray(calibration.field_zero_mm)-field@restore.T


def field_supported(native,stated,limit):
    return np.asarray(stated,bool)&(np.abs(native.astype(np.int32))<limit)


def _duration(time):
    if len(time)<2:
        return 0.
    return float(np.median(np.diff(time)))


def _physical_scale(meta):
    matrix=np.linalg.inv(np.asarray(meta.gradient))
    return float(np.linalg.norm(matrix,ord=2)*meta.accuracy_mT)


def _parts(time,origin,omega,harmonics,differentiate=False):
    phase=(time-origin)*omega
    terms=phase[:,None]*np.arange(1,harmonics+1)
    if differentiate:
        rate=omega*np.arange(1,harmonics+1)
        return np.column_stack((np.zeros(len(time)),np.cos(terms)*rate,-np.sin(terms)*rate))
    return np.column_stack((np.ones(len(time)),np.sin(terms),np.cos(terms)))


def _validated_fit(clock,source,known,origin,frequency,harmonics):
    omega=2*np.pi*frequency
    trend=_parts(clock,origin,omega,harmonics)
    sequence=np.arange(len(clock))
    training=known&(sequence%7!=3)
    held=known&~training
    need=2*(1+2*harmonics)
    if training.sum()<need or held.sum()<4 or np.ptp(clock[training])*frequency<.72:
        raise Invalid('Field tracking requires independently supported probe times across most of a drive period.')
    rows=trend[training]
    xyz,_,rank,singular=np.linalg.lstsq(rows,source[training],rcond=1e-9)
    if rank!=rows.shape[1] or singular[0]/singular[-1]>50.:
        raise Invalid('The independent probe times cannot resolve the drive and its trajectory harmonics.')
    pred=trend@xyz
    training_rms=float(np.sqrt(np.mean((pred[training]-source[training])**2)))
    hold_rms=float(np.sqrt(np.mean((pred[held]-source[held])**2)))
    return xyz,training_rms,hold_rms


def _local_brackets(field_time,known,receiver,max_gap):
    if known.sum()<5:
        raise Invalid('Two-axis Hall order has too few physically valid probe anchors.')
    available=field_time[known]
    index=np.searchsorted(available,receiver,side='right')
    interior=(index>0)&(index<len(available))
    left=np.clip(index-1,0,len(available)-1)
    right=np.clip(index,0,len(available)-1)
    nominal=_duration(field_time)
    gap=(available[right]-available[left])
    valid=interior&(gap<=max_gap+nominal*1e-8)
    return valid


def _interpolate_raw(field_times,coordinates,known,receiver,resolved):
    t=field_times[known]
    q=coordinates[known]
    fit=PchipInterpolator(t,q,axis=0,extrapolate=False)(receiver[resolved])
    result=np.zeros((len(receiver),2))
    result[resolved]=fit
    return result


def reconstruct_track(native,band,sweep,row,harmonics=3,allow_gap_multiple=6.,maximum_rms=None):
    count=integer(harmonics,'Physical field trajectory harmonic count',1,9)
    maximum_gap=real(allow_gap_multiple,'Maximum independent probe gap factor',1.1,25.)
    field_original=native.parts['hall_adc'][band,sweep,row]
    field_valid=native.parts['hall_support'][band,sweep,row]
    field_time=native.parts['hall_clock_s'][band,sweep,row]
    received=native.parts['receiver_clock_s'][band,sweep,row]
    mask=field_supported(field_original,field_valid,native.hall.maximum_code).all(axis=-1)
    field=measured_field(field_original,native.hall)
    positions=field_free_location(field,native.hall)
    actual=native.drives[band]
    basis,fit,error=_validated_fit(field_time,positions,mask,received[0],actual.hz,count)
    gap_limit=maximum_gap*_duration(field_time)
    supported=_local_brackets(field_time,mask,received,gap_limit)
    solution=_interpolate_raw(field_time,positions,mask,received,supported)
    drift_limit=max(4.5*_physical_scale(native.hall),.025) if maximum_rms is None else real(maximum_rms,'Measured field trajectory RMS limit in mm',.0002,30.)
    physical=_parts(received,received[0],2*np.pi*actual.hz,count)@basis
    velocity=_parts(received,received[0],2*np.pi*actual.hz,count,True)@basis
    gate=error<=drift_limit
    if gate:
        deviation=np.linalg.norm(solution-physical,axis=1)
        supported&=(deviation<=max(drift_limit*2,.07))
    return PositionTrack(received,solution,physical,velocity,supported&gate,mask,gate,fit,error,int(mask.sum()),drift_limit)


@dataclass(frozen=True)
class RasterTrajectory:
    tracks: tuple[PositionTrack,...]

    @property
    def positions(self):
        return np.stack([line.model for line in self.tracks])

    @property
    def raw_positions(self):
        return np.stack([line.positions for line in self.tracks])

    @property
    def velocity(self):
        return np.stack([line.velocity for line in self.tracks])

    @property
    def covered(self):
        return np.stack([line.known for line in self.tracks])

    @property
    def physical_sheet_bounds(self):
        actual=self.positions[self.covered]
        if not len(actual):
            raise Invalid('This sweep has no supported survey coordinates.')
        return [actual.min(axis=0).tolist(),actual.max(axis=0).tolist()]

    def public(self,native,band,sweep):
        rows=[{'survey_station_mm':float(native.parts['row_station_mm'][i])}|track.public(False)
              for i,track in enumerate(self.tracks)]
        ranges=self.physical_sheet_bounds
        velocity=np.linalg.norm(self.velocity[self.covered],axis=-1)
        return {'physical_band':native.drives[band].public(),'independent_sweep':native.sweeps[sweep].public(),
                'row_validations':rows,'receiver_native_range_mm':ranges,
                'velocity_median_mm_s':float(np.median(velocity)),'maximum_speed_mm_s':float(velocity.max()),
                'physically_supported_path_points':int(self.covered.sum()),
                'weak_or_off_clock_samples':int((~self.covered).sum()),
                'means_by_station':[x.true_holdout_rms_mm for x in self.tracks]}


class Geometry:
    def __init__(self,original,band,harmonic=3):
        self.native=original
        self.band=band
        self.harmonic=harmonic
        self._cache={}

    def sweep(self,ix):
        if ix not in self._cache:
            points=[]
            for row in range(self.native.nrows):
                physical=reconstruct_track(self.native,self.band,ix,row,self.harmonic)
                points.append(physical)
            self._cache[ix]=RasterTrajectory(tuple(points))
        return self._cache[ix]

    def context(self):
        passable=[]
        for index,one in enumerate(self.native.sweeps):
            raw=self.sweep(index)
            passable.append(raw.public(self.native,self.band,index))
        return {'native_band_id':self.native.drives[self.band].id,'sweeps':passable,'stage_hash':self.native.stage_hash}


def _reference_fit(offered,truth,sigmas,train):
    field=np.column_stack((np.ones(len(offered)),offered))
    out=[]
    columns=[]
    for axis in range(2):
        sigma=sigmas[train,axis]
        X=field[train]/sigma[:,None]
        y=truth[train,axis]/sigma
        q,_,rank,_=np.linalg.lstsq(X,y,rcond=1e-10)
        if rank<3:
            raise Invalid('The survey marks do not separately constrain origin and each physical axis.')
        output=field@q
        out.append(output)
        columns.append(q)
    return np.stack(out,axis=1),np.stack(columns,axis=1)


def reconcile_landmarks(native):
    fields=native.parts
    needed=('calibration_site_mm','field_marks_mm','field_marks_sigma_mm')
    if not all(key in fields for key in needed):
        raise Invalid('This visit needs the native independent field marker record.')
    offered,positions,uncertainty=(fields[key] for key in needed)
    if len(positions)<6:
        raise Invalid('Independent landmark registration needs six locations and a separately held pair.')
    train=np.arange(len(positions))%4!=1
    pred,transform=_reference_fit(offered,positions,uncertainty,train)
    diff=pred-positions
    residual=diff/uncertainty
    direct=np.linalg.det(transform[1:])
    withheld=np.flatnonzero(~train)
    summary={'normalized_held_RMS':float(np.sqrt(np.mean(residual[~train]**2))),
             'physical_RMS_mm':float(np.sqrt(np.mean(diff[~train]**2))),
             'smallest_axis_gain':float(np.linalg.svd(transform[1:],compute_uv=False)[-1]),
             'right_handed':bool(direct>0)}
    return {'calibration':native.hall.sensor_id,'number_of_measured_sites':len(positions),'nominal_to_actual_mark_transform':transform.tolist(),
            'qualified':summary['normalized_held_RMS']<=3.5 and summary['right_handed'],
            'withheld_witness_site_indexes':withheld.tolist(),'reference_validation':summary,
            'site_records':[{'nominal_mm':raw.tolist(),'retained_mark_mm':marked.tolist(),'forecast_mark_mm':model.tolist(),
                            'physical_sigma_mm':bound.tolist(),'used_for_fitting':bool(keep),
                            'physical_offset_mm':resid.tolist()} for raw,marked,model,bound,keep,resid in
                            zip(offered,positions,pred,uncertainty,train,diff)]}
