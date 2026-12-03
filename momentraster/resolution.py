"""Measured system-matrix resolution and physically supported field coverage."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.ndimage import label
from scipy.spatial import cKDTree

from .inventory import FitOptions, compile_band, space_penalty
from .magnetics import acquired_unit_signals
from .tracking import Geometry
from .units import Invalid, real


def _finite_focus(command,grid):
    if not isinstance(command,list) or len(command)!=2:
        raise Invalid('Supply one surveyed focus coordinate in mm.')
    target=np.asarray([real(raw,'Surveyed focus',-1e4,1e4) for raw in command])
    if not grid.x[0]<=target[0]<=grid.x[-1] or not grid.y[0]<=target[1]<=grid.y[-1]:
        raise Invalid('The proposed focus lies outside the measured reference plane.')
    distance=np.linalg.norm(grid.positions-target,axis=1)
    index=int(np.argmin(distance))
    return target,index,float(distance[index])


def scalars(grid,values,mask,unit):
    return grid.public()|{'image':np.asarray(values).reshape(grid.shape).tolist(),
                          'support':np.asarray(mask).reshape(grid.shape).tolist(),'unit':unit}


def _noise_information(matrix,grid,columns,smooth):
    block=matrix.T@matrix
    norm=np.sqrt(np.maximum(np.diag(block),0))
    median=float(np.percentile(norm,85))
    link=space_penalty(grid,columns)
    strength=max(smooth*median**2,median**2*1e-7)
    regularization=(link.T@link).toarray()*strength
    normal=block+regularization
    size=len(block)
    normal.flat[::size+1]+=max(median**2*1e-6,1.e-9)
    return block,normal,norm,median,strength


def _half_width(grid,core,focus):
    intensity=np.asarray(core).reshape(grid.shape)
    ix,iy=int(focus%len(grid.x)),int(focus//len(grid.x))
    physical=np.abs(intensity)
    threshold=max(physical.max()*.5,1e-15)
    includes=physical>=threshold
    islands,_=label(includes)
    peak=np.unravel_index(np.argmax(physical),physical.shape)
    blob=(islands==islands[peak])&(islands>0)
    loc=np.column_stack(np.where(blob))
    if not len(loc):
        return {'physically_supported_lobe':False}
    yy=grid.y[loc[:,0]]
    xx=grid.x[loc[:,1]]
    dx,dy=grid.x[1]-grid.x[0],grid.y[1]-grid.y[0]
    coordinate=grid.positions[focus]
    center=[float(np.mean(xx)),float(np.mean(yy))]
    strength=float(np.linalg.norm(physical[blob]))
    elsewhere=float(np.linalg.norm(physical[~blob]))
    return {'true_peak_xy_mm':[float(grid.x[peak[1]]),float(grid.y[peak[0]])],
           'offset_from_injected_site_mm':float(np.linalg.norm(np.asarray([grid.x[peak[1]],grid.y[peak[0]]])-coordinate)),
           'half_amplitude_main_component_area_mm2':float(blob.sum()*dx*dy),
           'half_amplitude_width_x_mm':float(np.ptp(xx)+dx),'half_amplitude_width_y_mm':float(np.ptp(yy)+dy),
           'main_lobe_centroid_mm':center,'fractional_outside_main_lobe_energy':elsewhere/max(elsewhere+strength,1e-20),
           'signed_value_at_source_mm':float(intensity[iy,ix]),'mass_response_peak_dimensionless':float(physical.max())}


def _matrix_validation(native,band,model,candidate,column):
    exposure=Geometry(native,band)
    held=model.held[0]
    slot=native.sweep(held.sweep_id)[0]
    coil=native.receiver(held.receiver)[0]
    motion=exposure.sweep(slot)
    x=model.grid.positions[column%model.grid.size]
    part=model.materials[column//model.grid.size]
    current=native.drives[band].hz
    clocks=np.stack([line.clock for line in motion.tracks])
    normal=acquired_unit_signals(motion.positions,clocks,current,x[None,:],native.hall.gradient,native.receivers[coil],part)
    explicit=normal[:,:,0][held.expected_support] if not model.options.erase else None
    design=held.matrix[:,column]
    if explicit is None:
        return {'explicit_raw_operator_usable':False,'reason':'Explicit numerical test needs the full band model.'}
    reevaluate=held.matrix@candidate
    truth_diff=np.linalg.norm(explicit-design)/max(np.linalg.norm(explicit),1e-10)
    return {'direct_voltage_column_relative_error':float(truth_diff),'held_physical_sweep':held.sweep_id,'actual_receiver':held.receiver,
            'calculated_unit_pulse_held_max_uv':float(np.max(np.abs(reevaluate))),
            'held_measurement_addresses':int(len(design)),
            'separately_observed_holdout_range_uv':[float(held.values_uv.min()),float(held.values_uv.max())]}


def resolution_image(native,band,physical_site,material,raw=None):
    scope=FitOptions.read(raw)
    view=compile_band(native,band,scope)
    grid=view.grid
    provided,focus,shift=_finite_focus(physical_site,grid)
    identities=[one.id for one in view.materials]
    if material is None:
        material=identities[0]
    if material not in identities:
        raise Invalid('The selected spatial point spread needs a physically fitted material in the operator.')
    choose=identities.index(material)
    seen,_=view.design
    G,estimated,local,scale,strength=_noise_information(seen,grid,len(identities),scope.smoothing)
    is_present=local>=scale*scope.resolution_limit
    column=choose*grid.size+focus
    if not is_present[column]:
        raise Invalid('The requested actual site has insufficient measured source sensitivity.')
    initial=np.zeros(len(local))
    initial[column]=1.
    shape=cho_factor(estimated,check_finite=False)
    wave=cho_solve(shape,G[:,column],check_finite=False)
    influence=cho_solve(shape,initial,check_finite=False)
    independent_noises=float(np.linalg.norm(seen@influence))
    answer={'input_actual_coordinate_mm':provided.tolist(),'used_native_grid_point_mm':grid.positions[focus].tolist(),
            'actual_coordinate_rounding_mm':shift,'material_used':view.materials[choose].public(),
            'local_1sigma_mass_mg':independent_noises,'computed_regularized_operator_strength':strength,
            'training_observed_samples':len(seen),'held_source_evidence':_matrix_validation(native,band,view,initial,column),
            'absolute_impulse_predictive_power_uv_per_mg':float(np.sum(np.square(seen[:,column]))),
            'source_coherence_explanation':'Point response includes tested waveform, native coil gains and actual calibrated material, plus chosen spatial regularization.'}
    implants=wave.reshape(len(identities),grid.size)
    reports={}
    for ii,kind in enumerate(identities):
        kind_mask=is_present.reshape(len(identities),grid.size)[ii]
        reports[kind]=scalars(grid,implants[ii],kind_mask,'relative response to one mg virtual point')
    answer['material_leakage_integral']=dict(zip(identities,np.sum(np.abs(implants),axis=-1).tolist()))
    answer['imaged_single_site_response']=_half_width(grid,implants[choose],focus)
    answer['actual_point_responses']=reports
    answer['actual_focus_response_image']=reports[material]
    answer['relative_sensitivity_image']=scalars(grid,(local/scale).reshape(len(identities),grid.size)[choose],
                                                is_present.reshape(len(identities),grid.size)[choose],
                                                'relative material sensitivity')
    return answer


def observed_site_correlation(native,band,selected,opts=None):
    if not isinstance(selected,list) or not 2<=len(selected)<=12:
        raise Invalid('Choose two to twelve independently placed physical image sites to compare.')
    options=FitOptions.read(opts)
    model=compile_band(native,band,options)
    grid=model.grid
    possible={one.id:i for i,one in enumerate(model.materials)}
    address=[]
    location=[]
    for entry in selected:
        if not isinstance(entry,dict) or set(entry)!={'position_mm','material_id'} or entry['material_id'] not in possible:
            raise Invalid('Each conditioning site needs actual coordinates and a calibrated material.')
        _,index,offset=_finite_focus(entry['position_mm'],grid)
        slot=grid.size*possible[entry['material_id']]+index
        address.append(slot)
        location.append({'position_mm':grid.positions[index].tolist(),'actual_requested_offset_mm':offset,
                         'material_id':entry['material_id']})
    if len(set(address))!=len(address):
        raise Invalid('The chosen two material sites occupy the same physically sampled image cell.')
    X,_=model.design
    selected_matrix=X[:,address]
    U,s,V=np.linalg.svd(selected_matrix,full_matrices=False)
    gram=selected_matrix.T@selected_matrix
    scale=np.sqrt(np.maximum(np.diag(gram),1e-15))
    unit=gram/np.outer(scale,scale)
    n=len(address)
    grade=int((s>=max(s[0]*1e-6,1e-12)).sum())
    windows=[]
    if grade==n:
        inv=np.linalg.inv(gram)
        windows=np.sqrt(np.maximum(0.,np.diag(inv))).tolist()
    return {'actual_sites':location,'actual_held_band':native.drives[band].public(),
            'local_noise_scaled_design_condition':float(s[0]/max(s[-1],1e-12)),
            'observed_spatial_spread_rank':grade,'measured_local_correlation_matrix':unit.tolist(),
            'regularizer_free_measured_standard_error_mg':windows,
            'hess_eigenvalues':(s*s).tolist(),'recorded_wave_count':len(selected_matrix)}


def _nearest_speed(cloud,speed,grid):
    tree=cKDTree(cloud)
    distances,index=tree.query(grid.positions)
    return distances,speed[index]


def trajectory_coverage(native,band,raw=None):
    options=FitOptions.read(raw)
    geometry=Geometry(native,band)
    grid=options.grid(geometry)
    full=[]
    directions=[]
    for ix,desc in enumerate(native.sweeps):
        active=geometry.sweep(ix)
        valid=active.covered
        vv=np.linalg.norm(active.velocity,axis=-1)
        ranges=active.positions[valid]
        if not len(ranges):
            continue
        distance,speed=_nearest_speed(ranges,vv[valid],grid)
        density=distance<=1.22*np.sqrt(grid.cell_mm2)
        full.append((distance,speed,density))
        directions.append({'sweep':desc.public(),'nearby_spatial_cells':int(density.sum()),
                           'nearest_physical_record_distance_range_mm':[float(distance.min()),float(distance.max())],
                           'maximum_supported_physical_sampling_speed_mm_s':float(speed[density].max()) if density.any() else None})
    if len(full)<2:
        raise Invalid('The observed coordinate capture lacks independent spatial trajectories for coverage.')
    matches=np.stack([item[2] for item in full])
    count=matches.sum(axis=0)
    direct=np.stack([item[0] for item in full]).min(axis=0)
    velocity=np.stack([item[1] for item in full]).max(axis=0)
    return {'native_band':native.drives[band].public(),'sweeps':directions,'observed_surface_area_mm2':float((count>0).sum()*grid.cell_mm2),
            'jointly_sampled_area_mm2':float((count>=2).sum()*grid.cell_mm2),
            'physically_recorded_direction_count_image':scalars(grid,count,count>0,'count of independent recorded trajectories'),
            'nearest_physical_gap_image':scalars(grid,direct,count>0,'mm'),
            'fastest_observed_local_sweep_image':scalars(grid,velocity,count>0,'mm/s')}
