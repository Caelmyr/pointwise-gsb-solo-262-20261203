"""Replay a fitted or declared magnetic mass through independently held hardware settings."""

from dataclasses import dataclass

import numpy as np

from .inventory import reconstruct
from .magnetics import acquired_unit_signals
from .reference import Calibration
from .resolution import scalars
from .units import Invalid, choice, real, sequence, table


@dataclass(frozen=True)
class Placement:
    identity: str
    location: np.ndarray
    mass_mg: float

    @classmethod
    def read(cls,value,allowed):
        row=table(value,'Known static magnetic load')
        if set(row)!={'material','position_mm','mass_mg'}:
            raise Invalid('Declare each known source with measured material, physical position and mass.')
        material=choice(row.get('material'),'Calibrated material label',allowed)
        coords=sequence(row.get('position_mm'),'Known load coordinates in mm',2,2)
        return cls(material,np.asarray([real(one,'Known magnetic load location',-1e4,1e4) for one in coords]),
                   real(row.get('mass_mg'),'Static magnetic load mg',1e-7,1000.))

    def public(self):
        return {'material':self.identity,'physical_xy_mm':self.location.tolist(),'actual_mass_mg':self.mass_mg}


def _capture_direction(native,band,calibrate):
    all_=tuple(range(len(native.tracers)))
    state=Calibration(native,band)
    if not calibrate:
        from .magnetics import Material
        entries=tuple(Material.from_reference(x) for x in native.tracers)
        return state,dict((x.id,x) for x in entries)
    refs,withheld=state.qualified(all_)
    return state,{one.learned.id:one.learned for one in refs}


def _read_template(raw_material,allowed,actual):
    if not isinstance(raw_material,list) or not 1<=len(raw_material)<=32:
        raise Invalid('Use one to thirty-two independent known physical loads for direct waveform prediction.')
    model=tuple(Placement.read(item,tuple(allowed)) for item in raw_material)
    low,high=np.asarray(actual.physical_sheet_bounds)
    for load in model:
        if (load.location<low-.75).any() or (load.location>high+.75).any():
            raise Invalid('A declared magnetic load lies beyond the known physical scan.')
    return model


def _time_windows(difference,mask,frequency,clock,blank):
    duration=1/frequency
    local=clock-clock[:,0,None]
    phase=(local/duration)%1
    pieces=[]
    for i in range(8):
        supports=mask&(phase>=i/8)&(phase<(i+1)/8)
        if not supports.any():
            pieces.append({'cycle_interval':[i/8,(i+1)/8],'support':0})
            continue
        source=difference[supports]
        pieces.append({'phase_period_interval':[i/8,(i+1)/8],'observed_mean_uv':float(source.mean()),
                       'observed_RMS_uv':float(np.sqrt(np.mean(source**2))),
                       'actual_noise_relative_rms':float(np.sqrt(np.mean((source/blank[supports])**2))),
                       'original_sample_count':int(supports.sum())})
    return pieces


def _aggregate(native,report,mask,noise,geometry):
    if not mask.any():
        return {'qualification':'no support for the declared coil'}
    raw=report[mask]
    success=bool(np.sqrt(np.mean((raw/noise[mask])**2))<4.)
    weighted=(raw*raw)/np.maximum(noise[mask]**2,1e-12)
    error=np.sqrt(weighted.mean())
    tracking=geometry.positions
    cov_by_row=[]
    for i in range(report.shape[0]):
        valid=mask[i]
        if not valid.any():
            continue
        r=report[i,valid]
        covered=tracking[i,valid,0]
        cov_by_row.append({'native_row':i,'y_mm':float(native.parts['row_station_mm'][i]),
                           'raw_volt_residual_rms_uv':float(np.sqrt(np.mean(r*r))),
                           'spatial_x_support_mm':[float(covered.min()),float(covered.max())],
                           'strongest_residual_phase':int(np.flatnonzero(valid)[np.argmax(abs(r))])})
    return {'physical_samples_compared':len(raw),'raw_rms_uv':float(np.sqrt(np.mean(raw**2))),
            'native_relative_whitened_rms':float(error),'qualification':'available predicted physical pattern' if success else 'measured waveform disagrees',
            'supported_textbook_gate':success,'image_rms_by_native_position':cov_by_row,
            'measured_mean_power_residual_uv2':float(np.mean(raw**2))}


def predict_native(native,band,sweep,channel,placements,calibration=True):
    c=native.receivers[channel]
    f=native.drives[band].hz
    context,eligible=_capture_direction(native,band,calibration)
    external=context.geometry.sweep(sweep)
    canvas=_read_template(placements,eligible,external)
    ticks=np.stack([one.clock for one in external.tracks])
    result=np.zeros(ticks.shape)
    readings=[]
    for one in canvas:
        kind=eligible[one.identity]
        x=acquired_unit_signals(external.positions,ticks,f,one.location[None,:],native.hall.gradient,c,kind)
        result+=x[:,:,0]*one.mass_mg
        readings.append(one.public()|{'maximum_absolute_model_contribution_uv':float(np.max(abs(x[:,:,0]*one.mass_mg))),
                                      'actual_saturating_reference':kind.public()})
    measurement=np.zeros_like(result)
    keep=external.covered.copy()
    noise=np.zeros_like(result)
    for i in range(len(keep)):
        line=context.receive.line(sweep,i,channel)
        measurement[i]=line.signal_uv
        keep[i]&=line.support
        noise[i]=line.blank.measured_noise_uv
    delta=(measurement-result)
    rate={key:{'values':np.where(keep,data,0.).tolist(),'support':keep.tolist(),'row_station_mm':native.parts['row_station_mm'].tolist(),'unit':'µV'}
          for key,data in (('predicted_pickup',result),('observed_pickup',measurement),('actual_pickup_error',delta))}
    return {'independent_source':native.sweeps[sweep].public(),'actual_band':native.drives[band].public(),
            'declared_physical_loads':readings,'measured_coil':c.public(),
            'active_actual_qualification':_aggregate(native,delta,keep,noise,external),
            'phase_interval_dependence':_time_windows(delta,keep,f,ticks,noise)}|rate


def _sorted_focus(model,output):
    raw=output.computed.values
    solved=model.training+model.held
    bucket={}
    for row in solved:
        prediction=row.forecast(raw)
        score=(prediction-row.values_uv)/row.raw_noise_uv
        parts=np.column_stack((row.coordinates,np.abs(score),np.full(len(score),row.role=='held')))
        bucket[row.sweep_id+'-'+row.receiver]=parts
    return bucket


def _data_grids(recovered,settings):
    source=recovered.work[0]
    grid=recovered.grid
    values=np.zeros(grid.shape)
    holder=np.zeros(grid.shape)
    peak=np.zeros(grid.shape)
    ext=(grid.x[1]-grid.x[0],grid.y[1]-grid.y[0])
    data=_sorted_focus(source,recovered)
    for array in data.values():
        if not array[0,3]:
            continue
        pts=array[:,:2]
        col=np.rint((pts[:,0]-grid.x[0])/ext[0]).astype(int)
        row=np.rint((pts[:,1]-grid.y[0])/ext[1]).astype(int)
        ok=(col>=0)&(row>=0)&(col<len(grid.x))&(row<len(grid.y))
        where=row[ok],col[ok]
        events=array[ok,2]
        np.add.at(values,where,events**2)
        np.add.at(holder,where,1)
        np.maximum.at(peak,where,events)
    support=holder>=settings
    with np.errstate(invalid='ignore',divide='ignore'):
        scale=np.sqrt(np.divide(values,holder,where=holder>0,out=np.zeros_like(values)))
    return grid,scale,peak,holder,support


def held_residual_image(native,band,raw=None,minimum_events=3):
    from .units import integer
    during=integer(minimum_events,'Actual held time samples per position',1,120)
    result=reconstruct(native,band,raw)
    grid,average,peak,hold,view=_data_grids(result,during)
    if not view.any():
        raise Invalid('The independent withheld waveforms do not cover the requested physical residual lattice.')
    model=result.work[0]
    physical={'independently_held_physical_source_blocks':[one.sweep_id+' / '+one.receiver for one in model.held],
              'measured_spatial_fraction':float(np.mean(view)),'held_raw_waveform_RMS_per_cell_std':scalars(grid,average,view,'blank-noise units'),
              'largest_held_actual_offset_per_cell_std':scalars(grid,peak,view,'blank-noise units'),
              'true_held_sample_counts':scalars(grid,hold,view,'physically withheld observations per surveyed point'),
              'derived_original_mean_peak_std':float(np.mean(peak[view])),
              'physical_reach_certificate':'These are residuals of original measured electromagnetic induction at the actual field-zero location.'}
    return physical
