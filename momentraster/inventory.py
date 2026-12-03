"""Infer supporting particle mass by fitting measured coil waveforms on a physical plane."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, block_diag
from scipy.optimize import minimize, nnls
from scipy.ndimage import maximum_filter

from .magnetics import Material, PhysicalGrid, acquired_unit_signals
from .reference import Calibration
from .receive import Receive
from .tracking import Geometry
from .units import Invalid, choice, integer, key, real, setting_fields


@dataclass(frozen=True)
class FitOptions:
    width: int
    height: int
    resolution_limit: float
    holdout_limit: float
    smoothing: float
    sparsity: float
    iterations: int
    stride: int
    materials: tuple | None
    calibrate: bool
    extents: tuple | None
    erase: int

    @classmethod
    def read(cls,raw=None):
        keys=('width','height','sensitivity_cutoff','held_sigma_limit','smooth','sparsity','iterations','sample_stride',
              'material_ids','calibration','extents_mm','drop_low_harmonics')
        choose=setting_fields(raw,keys,'Physical inventory reconstruction')
        available=choose.get('material_ids')
        if available is not None:
            if not isinstance(available,list) or not available or len(available)>8:
                raise Invalid('Choose up to eight actually acquired material standards.')
            available=tuple(dict.fromkeys(key(item,'Selected material ID') for item in available))
        known=choose.get('calibration','actual')
        if known not in ('actual','declared'):
            raise Invalid('Choose independent actual or original declared reference coefficients.')
        extent=choose.get('extents_mm')
        if extent is not None:
            if not isinstance(extent,list) or len(extent)!=4:
                raise Invalid('This reconstruction window needs four actual extent coordinates.')
            extent=tuple(real(v,'Physical image box in mm',-10000.,10000.) for v in extent)
        return cls(integer(choose.get('width',25),'Plane image width',8,50),integer(choose.get('height',13),'Plane image height',5,50),
                   real(choose.get('sensitivity_cutoff',.08),'Relative sensitivity threshold',0.,.70),
                   real(choose.get('held_sigma_limit',5.),'Maximum independent waveform deviation',1.2,20.),
                   real(choose.get('smooth',.000011),'Spatial roughness strength',0.,6.),
                   real(choose.get('sparsity',.000045),'Nonnegative mass sparsity strength',0.,.4),
                   integer(choose.get('iterations',140),'Iteration count',12,650),
                   integer(choose.get('sample_stride',3),'Stride across actual measured samples',1,12),
                   available,known=='actual',extent,integer(choose.get('drop_low_harmonics',0),'Physically excluded low harmonics',0,4))

    def public(self):
        return {'width':self.width,'height':self.height,'sensitivity_cutoff':self.resolution_limit,'held_sigma_limit':self.holdout_limit,
                'smooth':self.smoothing,'sparsity':self.sparsity,'iterations':self.iterations,'sample_stride':self.stride,
                'material_ids':self.materials,'calibration':'actual' if self.calibrate else 'declared',
                'extents_mm':self.extents,'drop_low_harmonics':self.erase}

    def grid(self,geometry):
        station=geometry.native.metadata.get('surveyed_imaging_window_mm')
        extent=self.extents
        if extent is None and isinstance(station,list) and len(station)==4:
            extent=tuple(real(i,'Native surveyed imaging window in mm',-10000.,10000.) for i in station)
        primary=np.asarray(geometry.sweep(0).physical_sheet_bounds)
        if extent is None:
            left,down=primary[0]+np.array([.33,.045])
            right,up=primary[1]-np.array([.33,.045])
        else:
            left,right,down,up=extent
            if (np.array([left,down])<primary[0]-.9).any() or (np.array([right,up])>primary[1]+.9).any():
                raise Invalid('The requested field extent exceeds the actual scout footprint.')
        return PhysicalGrid.initialize((left,right),(down,up),self.width,self.height)


@dataclass(frozen=True)
class WaveRows:
    sweep_id: str
    receiver: str
    role: str
    band_hz: float
    expected_support: np.ndarray
    values_uv: np.ndarray
    raw_noise_uv: np.ndarray
    coordinates: np.ndarray
    clock: np.ndarray
    row_index: np.ndarray
    matrix: np.ndarray

    @property
    def selected_count(self):
        return len(self.values_uv)

    @property
    def white(self):
        return self.matrix/self.raw_noise_uv[:,None],self.values_uv/self.raw_noise_uv

    def forecast(self,x):
        return self.matrix@x

    def spatial_ledger(self,residual):
        change=[]
        for native_row in np.unique(self.row_index):
            observed=self.row_index==native_row
            delta=residual[observed]
            known=self.coordinates[observed]
            clock=self.clock[observed]
            noise=self.raw_noise_uv[observed]
            in_time=int(np.argmax(np.abs(delta)))
            gap=float(np.max(np.diff(clock))) if len(clock)>1 else None
            raw=self.values_uv[observed]
            intensity=max(float(np.sum(np.square(raw))),1e-14)
            relative=float(np.sqrt(np.sum(np.square(delta))/intensity))
            displacement=np.abs(delta)/noise
            max_index=np.argsort(displacement)[-4:][::-1]
            change.append({
                'native_row_index':int(native_row),
                'count_actual_time_samples':int(observed.sum()),
                'measured_y_mm_mid':float(np.median(known[:,1])),
                'measured_field_x_limits_mm':[float(known[:,0].min()),float(known[:,0].max())],
                'observed_raw_mean_residual_uv':float(delta.mean()),
                'original_scaled_RMS':float(np.sqrt(np.mean(displacement**2))),
                'normalized_residual_relative_to_this_row_pickup_energy':relative,
                'largest_observed_gap_s':gap,
                'time_of_largest_residual_s':float(clock[in_time]),
                'strong_independent_residuals':[{
                    'actual_receiver_clock_s':float(clock[i]),
                    'physical_field_xy_mm':known[i].tolist(),
                    'actual_measured_voltage_uv':float(raw[i]),
                    'native_residual_uv':float(delta[i]),
                    'matched_background_standard_uv':float(noise[i]),
                } for i in max_index],
            })
        return change

    def measured_model_scale(self,forecast):
        base=self.values_uv
        capture=forecast
        noise=self.raw_noise_uv
        detrend=(np.dot(capture/noise,base/noise)/max(np.dot(capture/noise,capture/noise),1e-15))
        normalized=float(np.sqrt(np.mean(((base-detrend*capture)/noise)**2)))
        physically_capture=np.ptp(capture)>1e-10
        return {'diagnostic_relative_receiver_gain':float(detrend) if physically_capture else None,
                'alternative_unadopted_gain_noise_scaled_RMS':normalized if physically_capture else None,
                'gain_was_used_for_stored_held_residual':False,
                'diagnostic_basis':'Measured and computed held waveforms, with declared independent receiver noise for each row.'}

    def diagnostics(self,x,with_rows=False):
        expected=self.forecast(x)
        residual=self.values_uv-expected
        error=abs(residual)
        scaled=residual/self.raw_noise_uv
        rshape=self.expected_support.shape
        frame=np.zeros(rshape)
        measured=np.zeros(rshape)
        predicted=np.zeros(rshape)
        frame[self.expected_support]=residual
        measured[self.expected_support]=self.values_uv
        predicted[self.expected_support]=expected
        output={'sweep':self.sweep_id,'receiver':self.receiver,'physical_hz':self.band_hz,'role':self.role,
                'physical_measurements_used':len(residual),'median_absolute_error_uv':float(np.median(error)),
                'measured_RMS_uv':float(np.sqrt(np.mean(residual**2))),
                'relative_physical_rms':float(np.sqrt(np.sum(residual**2)/max(np.sum(self.values_uv**2),1e-14))),
                'actual_noise_scaled_RMS':float(np.sqrt(np.mean(scaled**2))),
                'largest_absolute_residual_uv':float(error.max()),
                'first_measured_source_time_s':float(self.clock.min()),'last_measured_source_time_s':float(self.clock.max()),
                'observed_independent_row_indexes':np.unique(self.row_index).tolist()}
        if self.role=='held':
            output['held_physical_row_ledger']=self.spatial_ledger(residual)
            output['gain_diagnostic']=self.measured_model_scale(expected)
        if with_rows:
            output|={'measured_uv':measured.tolist(),'predicted_uv':predicted.tolist(),
                     'physical_residual_uv':frame.tolist(),'support':self.expected_support.tolist()}
        return output


@dataclass(frozen=True)
class BandModel:
    archive: object
    band: int
    grid: PhysicalGrid
    materials: tuple
    independent_calibrations: tuple
    recordings: tuple[WaveRows,...]
    options: FitOptions

    @property
    def training(self):
        return tuple(one for one in self.recordings if one.role=='training')

    @property
    def held(self):
        return tuple(one for one in self.recordings if one.role=='held')

    @property
    def design(self):
        return compile_wave_rows(self.training)


def _time_projection(sample,model,mask,degree):
    """If low harmonics are unavailable, remove them from both measured and forward data."""
    if not degree:
        return sample,model
    order=np.arange(len(sample))
    phase=2*np.pi*order/len(sample)
    shape=phase[:,None]*np.arange(1,degree+1)
    fit=np.column_stack((np.ones(len(sample)),np.sin(shape),np.cos(shape)))
    selection=fit[mask]
    if len(selection)<5*(1+2*degree):
        raise Invalid('Original gaps leave too little support to remove the stated physical harmonics.')
    projection=np.linalg.pinv(selection,rcond=1e-8)
    observed=sample-fit@(projection@sample[mask])
    predicted=model-fit@(projection@model[mask])
    return observed,predicted


def _block(native,band,grid,solver,geometry,emf,materials,scope,channel):
    actual=geometry.sweep(scope)
    shape=actual.covered.shape
    coil=native.receivers[channel]
    clocks=np.stack([row.clock for row in actual.tracks])
    G=np.asarray(native.hall.gradient)
    f=native.drives[band].hz
    all_three=np.hstack([
        acquired_unit_signals(actual.positions,clocks,f,grid.positions,G,coil,item).reshape(-1,grid.size)
        for item in materials
    ]).reshape(*shape,-1)
    mask=np.zeros(shape,bool)
    signals=np.zeros(shape)
    uncertainty=np.zeros(shape)
    range_x=np.arange(shape[1])
    for i,selected in enumerate(actual.tracks):
        trace=emf.line(scope,i,channel)
        physically_admitted=trace.support&selected.known
        normal=(range_x+(3*i+scope+channel))%solver.stride==0
        if native.sweeps[scope].use=='held':
            normal=range_x%max(1,solver.stride//2)==0
        use=physically_admitted&normal
        if use.sum()<18:
            continue
        signal,all_three[i]=_time_projection(trace.signal_uv,all_three[i],physically_admitted,solver.erase)
        mask[i]=use
        signals[i]=signal
        uncertainty[i]=trace.blank.measured_noise_uv
    if mask.sum()<40:
        return None
    YY=np.broadcast_to(np.arange(shape[0])[:,None],shape)
    return WaveRows(native.sweeps[scope].id,coil.id,native.sweeps[scope].use,f,mask,signals[mask],uncertainty[mask],
                    actual.positions[mask],clocks[mask],YY[mask],all_three[mask])


def _current_materials(native,order):
    if order is None:
        return tuple(range(len(native.tracers)))
    desired=tuple(native.material(token)[0] for token in order)
    if not desired:
        raise Invalid('A coil scan needs at least one actual material response.')
    return desired


def compile_band(native,band,apply,grid=None,with_materials=None):
    geometry=Geometry(native,band)
    receive=Receive(native,band)
    canvas=apply.grid(geometry) if grid is None else grid
    order=_current_materials(native,apply.materials)
    cal=Calibration(native,band,geometry,receive)
    if with_materials is not None:
        materials=with_materials
        checks=()
    elif apply.calibrate:
        ref,skipped=cal.qualified(order)
        if skipped:
            raise Invalid('An indicated material has no independent standard compatible with this current scan.')
        materials=tuple(one.learned for one in ref)
        checks=tuple(one.public(False) for one in ref)
    else:
        materials=tuple(Material.from_reference(native.tracers[j]) for j in order)
        checks=()
    if canvas.size*len(materials)>900:
        raise Invalid('Use no more than 900 physical cell and material combinations for raw waveform inversion.')
    clock_sample=native.native_points*len(native.sweeps)*native.nrows*len(native.receivers)
    if clock_sample*canvas.size*len(materials)>39_000_000:
        raise Invalid('This actual waveform inversion exceeds 39 million physical design entries. Restrict the image domain.')
    outputs=[]
    for outer in range(len(native.sweeps)):
        for ci in range(len(native.receivers)):
            matrix=_block(native,band,canvas,apply,geometry,receive,materials,outer,ci)
            if matrix is not None:
                outputs.append(matrix)
    if not {row.role for row in outputs}>={'training','held'} or len({row.sweep_id for row in outputs if row.role=='training'})<2:
        raise Invalid('Reconstruction requires physical training and independent held sweep data for this actual plane.')
    return BandModel(native,band,canvas,materials,checks,tuple(outputs),apply)


def compile_wave_rows(rows):
    out=tuple(row.white for row in rows)
    return np.vstack([row[0] for row in out]),np.concatenate([row[1] for row in out])


def space_penalty(grid,n_materials):
    height,width=grid.shape
    full=np.arange(grid.size).reshape(grid.shape)
    left=np.r_[full[:,:-1].reshape(-1),full[:-1,:].reshape(-1)]
    right=np.r_[full[:,1:].reshape(-1),full[1:,:].reshape(-1)]
    nrow=len(left)
    ledger=np.arange(nrow)
    raw=coo_matrix((np.r_[np.ones(nrow),-np.ones(nrow)],(np.r_[ledger,ledger],np.r_[left,right])),
                   shape=(len(ledger),height*width)).tocsr()
    return block_diag([raw]*n_materials,format='csr')


@dataclass(frozen=True)
class InverseRun:
    values: np.ndarray
    history: tuple
    reach: np.ndarray
    normal_information: np.ndarray
    coefficients_supported: np.ndarray
    nonnegative_l1: float
    smoothness: float

    @property
    def nonzero(self):
        return int((self.values>1e-9).sum())


def sparse_seed(matrix,signal,visible,squared_norm,white_noise_stop=1.1,cap=42):
    """Resolve isolated strong material sites before the full nonnegative refinement."""
    count=matrix.shape[1]
    norm=np.sqrt(np.maximum(squared_norm,1e-15))
    residual=signal.copy()
    selected=[]
    value=np.zeros(count)
    for _ in range(min(cap,count)):
        improvement=matrix.T@residual/norm
        improvement[~visible]=-np.inf
        improvement[selected]=-np.inf
        target=int(np.argmax(improvement))
        if improvement[target]<2.6 or np.linalg.norm(residual)/np.sqrt(len(residual))<white_noise_stop:
            break
        selected.append(target)
        condensed=matrix[:,selected]
        try:
            masses,_=nnls(condensed,signal,maxiter=max(90,len(selected)*12))
        except RuntimeError:
            selected.pop()
            break
        residual=signal-condensed@masses
        value.fill(0)
        value[selected]=masses
    return value


def invert(matrix,signal,grid,n_materials,options):
    if matrix.ndim!=2 or len(matrix)<45 or matrix.shape[1]!=n_materials*grid.size:
        raise Invalid('Too few raw physical observations support this mass reconstruction.')
    entries=matrix.T@matrix
    offered=np.sqrt(np.maximum(np.diag(entries),0.))
    characteristic=max(float(np.percentile(offered,90)),1e-8)
    cut=offered>=characteristic*options.resolution_limit
    if not cut.any():
        raise Invalid('No point had sufficient measured field authority for the nonnegative image.')
    index=np.flatnonzero(cut)
    visible=entries[np.ix_(index,index)]
    to_smooth=space_penalty(grid,n_materials)[:,index]
    smoothing=options.smoothing*characteristic**2
    weight=options.sparsity*characteristic*np.linalg.norm(signal)/max(np.sqrt(len(signal)),1.)
    unit=visible+smoothing*(to_smooth.T@to_smooth).toarray()
    Lipschitz=float(np.max(np.sum(abs(unit),axis=1)))
    if Lipschitz<=1e-8:
        raise Invalid('There is insufficient physical sensitivity to recover a particle image.')
    right=(matrix.T@signal)[cut]
    seed=sparse_seed(matrix,signal,cut,np.diag(entries))
    previous=seed[cut]
    chosen=previous.copy()
    gain=1.
    fit_seed=matrix@seed-signal
    iterrows=[{'iteration':0,'solver':'supported sparse initialization','raw_white_residual_RMS':float(np.sqrt(np.mean(fit_seed**2))),
               'maximum_cell_mass_mg':float(seed.max()),'current_total_mass_mg':float(seed.sum()),'iteration_change_mg':0.}]
    for step in range(options.iterations):
        candidate=np.maximum(0.,chosen-(unit@chosen-right+weight)/Lipschitz)
        progress=float(np.linalg.norm(candidate-previous))
        soon=(1+np.sqrt(1+4*gain**2))/2
        if np.dot(chosen-candidate,candidate-previous)>0:
            gain=1.
            soon=1.
        chosen=candidate+(gain-1)/soon*(candidate-previous)
        previous=candidate
        gain=soon
        if step%12==0 or step+1==options.iterations:
            data=(candidate@visible@candidate-2*right@candidate+np.dot(signal,signal))
            iterrows.append({'iteration':step+1,'raw_white_residual_RMS':float(np.sqrt(max(0.,data)/len(signal))),
                             'maximum_cell_mass_mg':float(candidate.max()),'current_total_mass_mg':float(candidate.sum()),
                             'iteration_change_mg':progress})
        if step>22 and progress<max(np.linalg.norm(candidate),1e-9)*2e-6:
            break
    def risk(candidate):
        gradient=unit@candidate-right+weight
        raw=.5*(candidate@(unit@candidate))-right@candidate+weight*candidate.sum()
        scale=characteristic**2
        return raw/scale,gradient/scale
    refined=minimize(risk,previous,jac=True,method='L-BFGS-B',bounds=[(0.,None)]*len(index),
                     options={'maxiter':max(40,options.iterations),'ftol':3e-12,'gtol':2e-9,'maxcor':14})
    recovered=refined.x if np.isfinite(refined.fun) and refined.fun<risk(previous)[0] else previous
    raw_error=(recovered@visible@recovered-2*right@recovered+np.dot(signal,signal))
    iterrows.append({'iteration':int(iterrows[-1]['iteration']+refined.nit),'solver':'bounded coefficient refinement',
                     'raw_white_residual_RMS':float(np.sqrt(max(0.,raw_error)/len(signal))),
                     'maximum_cell_mass_mg':float(recovered.max()),'current_total_mass_mg':float(recovered.sum()),
                     'iteration_change_mg':float(np.linalg.norm(recovered-previous))})
    output=np.zeros(matrix.shape[1])
    output[cut]=recovered
    return InverseRun(output,tuple(iterrows),offered/characteristic,entries,cut,float(weight),float(smoothing))


@dataclass(frozen=True)
class Recovery:
    computed: InverseRun
    kinds: tuple[Material,...]
    grid: PhysicalGrid
    work: tuple[BandModel,...]
    extras: dict

    @property
    def maps(self):
        return self.computed.values.reshape(len(self.kinds),*self.grid.shape)

    @property
    def masks(self):
        return self.computed.coefficients_supported.reshape(len(self.kinds),*self.grid.shape)

    @property
    def reach(self):
        return self.computed.reach.reshape(len(self.kinds),*self.grid.shape)

    def source_images(self):
        mixed=self.maps.sum(axis=0)
        keep=self.masks.any(axis=0)
        border=self.grid.public()
        result={'total_mass_image':border|{'image':mixed.tolist(),'support':keep.tolist(),'unit':'mg per surveyed image cell'},
                'overall_sensitivity':border|{'image':self.reach.max(axis=0).tolist(),'support':keep.tolist(),'unit':'relative source authority'}}
        for i,material in enumerate(self.kinds):
            result[material.id]=border|{'image':self.maps[i].tolist(),'support':self.masks[i].tolist(),'unit':'mg per surveyed image cell'}
        return result

    def physical_peaks(self):
        reports=[]
        for item,quantity,supported in zip(self.kinds,self.maps,self.masks):
            strong=(quantity==maximum_filter(quantity,size=3))&(quantity>max(1e-7,quantity.max()*.036))&supported
            candidates=[(y,x,quantity[y,x]) for y,x in np.argwhere(strong)]
            candidates.sort(key=lambda row:row[2],reverse=True)
            picked=[]
            for y,x,mass in candidates[:16]:
                cropped=quantity[max(0,y-1):y+2,max(0,x-1):x+2]
                picked.append({'survey_mm':[float(self.grid.x[x]),float(self.grid.y[y])],'peak_native_cell_mass_mg':float(mass),
                               'local_three_by_three_mass_mg':float(np.sum(cropped))})
            reports.append({'physical_material':item.public(),'potential_detected_peaks':picked,
                            'recovered_total_mass_mg':float(np.sum(quantity[supported])),
                            'qualified_image_cells':int(supported.sum())})
        return reports

    def public(self):
        kind=self.kinds
        spectra=[]
        for view in self.work:
            held=[one.diagnostics(self.computed.values) for one in view.held]
            training=[one.diagnostics(self.computed.values) for one in view.training]
            spectra.append({'band':view.archive.drives[view.band].public(),'actual_held_readings':held,
                            'measured_training':training,'independent_calibrations':view.independent_calibrations,
                            'qualification':bool(held and all(x['actual_noise_scaled_RMS']<=view.options.holdout_limit for x in held))})
        return self.extras|{'physical_materials':[row.public() for row in kind],'images':self.source_images(),
               'lightweight_fit_steps':self.computed.history,'separately_observed_bands':spectra,
               'inferred_mass_and_features':self.physical_peaks(),'physical_total_mass_mg':float(self.maps.sum()),
               'active_nonzero_cells':self.computed.nonzero,'effective_smoothness':self.computed.smoothness,
               'measurement_l1_penalty':self.computed.nonnegative_l1}


def reconstruct(native,band,raw=None):
    apply=FitOptions.read(raw)
    model=compile_band(native,band,apply)
    matrix,signal=model.design
    result=invert(matrix,signal,model.grid,len(model.materials),apply)
    return Recovery(result,model.materials,model.grid,(model,),
                    {'model':'nonnegative physical induction forward matrix with independent holdout',
                     'settings':apply.public(),'archive_id':native.id,'physical_training_source_count':len(model.training)})
