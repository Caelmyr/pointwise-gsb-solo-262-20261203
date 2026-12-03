"""Read physical magnetic field support and compare independent scanned trajectories."""

from dataclasses import dataclass

import numpy as np

from .magnetics import PhysicalGrid
from .resolution import scalars
from .return_check import independent,near_frequency
from .tracking import Geometry,field_supported,measured_field
from .units import Invalid, integer, real


@dataclass(frozen=True)
class NativeField:
    observation: object
    band_id: int
    sweep_id: int
    row_id: int

    @property
    def raw(self):
        return self.observation.parts['hall_adc'][self.band_id,self.sweep_id,self.row_id]

    @property
    def mask(self):
        native=self.observation
        original=native.parts['hall_support'][self.band_id,self.sweep_id,self.row_id]
        return field_supported(self.raw,original,native.hall.maximum_code)

    @property
    def timeline_s(self):
        return self.observation.parts['hall_clock_s'][self.band_id,self.sweep_id,self.row_id]

    @property
    def units(self):
        return measured_field(self.raw,self.observation.hall)

    def public(self):
        present=self.mask
        raw=self.raw.tolist()
        report={'physically_recorded_hall_origins_s':self.timeline_s.tolist(),'native_hall_adc_xy':raw,
                'native_hall_support_xy':present.tolist(),'real_field_mT':[v if ok else None for v,ok in zip(self.units.tolist(),present.all(axis=1))],
                'physical_unit':'mT','field_probe_calibration':self.observation.hall.public()}
        return report


def map_field(native,band,sweep,row,sample,width=35,height=27):
    step=integer(sample,'Sample index in the observed receiver cycle',0,native.native_points-1)
    track=Geometry(native,band).sweep(sweep)
    line=track.tracks[row]
    if not line.known[step]:
        raise Invalid('No independently observed field-zero position supports the selected physical instant.')
    bounds=track.physical_sheet_bounds
    grid=PhysicalGrid.initialize([bounds[0][0],bounds[1][0]],[bounds[0][1],bounds[1][1]],width,height)
    physical=line.model[step]
    deltas=grid.positions-physical
    G=np.asarray(native.hall.gradient)
    channel=deltas@G.T
    B=np.linalg.norm(channel,axis=-1)
    tau=np.arctan2(channel[:,1],channel[:,0])
    fine=np.ones(grid.size,bool)
    raw=NativeField(native,band,sweep,row)
    anchor=raw.mask.all(axis=-1)
    closest=int(np.argmin(abs(raw.timeline_s-line.clock[step])+np.where(anchor,0.,100.)))
    physical_witness=raw.units[closest]
    station_field=(np.asarray(native.hall.field_zero_mm)-physical)@G.T
    uncertainty=float(abs(line.clock[step]-raw.timeline_s[closest]))
    field_measured_difference=float(np.linalg.norm(station_field-physical_witness))
    condition=float(np.linalg.cond(G))
    directions={'method':'Local x/y selection field inferred from surveyed gradients and the currently observed field-free point.',
                'absolute_receiver_time_s':float(line.clock[step]),'active_x_y_field_zero_mm':physical.tolist(),
                'instantaneous_field_zero_velocity_mm_s':line.velocity[step].tolist(),
                'observed_target_physical_stage_mm':native.hall.field_zero_mm,
                'measured_field_from_independent_station_mT':physical_witness.tolist(),
                'closest_independent_hall_time_s':float(raw.timeline_s[closest]),
                'distance_to_actual_sampling_s':uncertainty,'time_offset_uncorrected_field_norm_mT':field_measured_difference,
                'gradient_conditioning':condition,
                'source_field_context':raw.public(),'absolute_spatial_field_x':scalars(grid,channel[:,0],fine,'mT'),
                'absolute_spatial_field_y':scalars(grid,channel[:,1],fine,'mT'),
                'available_both_axes_magnitude':scalars(grid,B,fine,'mT'),
                'available_field_angle':scalars(grid,np.degrees(tau),fine,'degrees relative to survey x')}
    return directions


def _at_phase(clock,data,support,frequency,phase):
    x=(clock-clock[0])*frequency
    measured=x[support]
    values=data[support]
    if len(measured)<18:
        return np.zeros((len(phase),data.shape[-1])),np.zeros(len(phase),bool)
    near=np.searchsorted(measured,phase,side='right')
    mask=(near>=1)&(near<len(measured))
    left=np.clip(near-1,0,len(measured)-1)
    right=np.clip(near,0,len(measured)-1)
    intervals=measured[right]-measured[left]
    native=np.median(np.diff(x))
    mask&=intervals<=native*4.
    estimate=np.zeros((len(phase),values.shape[-1]))
    if mask.any():
        numerator=(phase[mask]-measured[left[mask]])
        fraction=numerator/intervals[mask]
        estimate[mask]=values[left[mask]]*(1-fraction[:,None])+values[right[mask]]*fraction[:,None]
    return estimate,mask


def _rows_match(a,b):
    checklist=[]
    for ix,y in enumerate(a.parts['row_station_mm']):
        found=int(np.argmin(abs(b.parts['row_station_mm']-y)))
        if abs(y-b.parts['row_station_mm'][found])<=.06:
            checklist.append((ix,found))
    if len(checklist)<4:
        raise Invalid('Independent stationary track comparison needs four shared surveyed stages.')
    return checklist


def compare_actual_tracks(primary,returned,band,sweep,maximum=.15):
    independent(primary,returned)
    actual=near_frequency(returned,primary.drives[band].hz)
    f=primary.drives[band].hz
    correspondence=returned.sweep(primary.sweeps[sweep].id)[0]
    if primary.sweeps[sweep].direction!=returned.sweeps[correspondence].direction:
        raise Invalid('The two native original tracks do not describe the same physical forward or reverse setup.')
    limit=real(maximum,'Maximum physical track change in mm',.002,10.0)
    head=Geometry(primary,band).sweep(sweep)
    tail=Geometry(returned,actual).sweep(correspondence)
    phase=np.linspace(.002,.98,min(primary.native_points,returned.native_points))
    result=[]
    footprints=[]
    for a,b in _rows_match(primary,returned):
        h,k=head.tracks[a],tail.tracks[b]
        r,v=_at_phase(h.clock,h.model,h.known,f,phase)
        s,w=_at_phase(k.clock,k.model,k.known,f,phase)
        both=v&w
        if both.sum()<16:
            continue
        offsets=s[both]-r[both]
        amplitudes=np.linalg.norm(offsets,axis=-1)
        baseline=float(np.sqrt(np.mean(amplitudes**2)))
        result.append({'original_row':a,'independent_row':b,'actual_y_mm':float(primary.parts['row_station_mm'][a]),
                       'origin_raw_clock_s':float(h.clock[0]),'retake_raw_clock_s':float(k.clock[0]),
                       'shared_support':int(both.sum()),'track_rms_difference_mm':baseline,
                       'measured_xy_mean_difference_mm':offsets.mean(axis=0).tolist(),'max_independent_displacement_mm':float(amplitudes.max()),
                       'authority_at_requested_limit':bool(baseline<=limit)})
        native=np.zeros(offsets.shape[:1])
        native[:]=np.linalg.norm(offsets,axis=-1)
        footprints.append((both,native))
    if len(result)<4:
        raise Invalid('The physically shared track sections do not support independent comparison.')
    difference=np.zeros((len(result),len(phase)))
    combined=np.stack([x[0] for x in footprints])
    for i,one in enumerate(footprints):
        difference[i,one[0]]=one[1]
    gate=all(one['authority_at_requested_limit'] for one in result)
    return {'actual_fitted_and_held_acquisition':[primary.id,returned.id],'frequency_hz':f,
            'physical_sweep':primary.sweeps[sweep].public(),'requested_track_repeat_tolerance_mm':limit,
            'acquisition_drive_registration_consistent':gate,'native_station_pairs':result,
            'shared_phase_difference_plot':{'values':difference.tolist(),'support':combined.tolist(),
                                            'row_station_mm':[one['actual_y_mm'] for one in result],'unit':'mm'},
            'observed_common_cyclic_record_samples':int(combined.sum()),
            'largest_measured_track_deflection_mm':float(np.max(difference))}
