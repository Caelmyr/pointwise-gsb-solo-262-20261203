"""Visible coordinate witness frames recorded independently of the receive-coil clocks."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label

from .units import Invalid, choice, display_pair, integer, real, sequence, table


@dataclass(frozen=True)
class OpticalAxis:
    axes: tuple
    declared_mm: np.ndarray
    raw: np.ndarray
    mask: np.ndarray
    clock: np.ndarray
    marks_expected: np.ndarray
    std_xy: np.ndarray

    @classmethod
    def open(cls,native):
        arrays=native.parts
        needed=('camera_adc','camera_support','frame_witness_s','field_marks_mm','field_marks_sigma_mm','calibration_site_mm')
        if not all(key in arrays for key in needed):
            raise Invalid('This native input has no separate surveyed camera witness frames.')
        config=table(native.metadata.get('camera_calibration'),'Native camera spatial calibration')
        box=sequence(config.get('pixel_extent_mm'),'Independent camera physical extent',2,2)
        lower,upper=[display_pair(x,'Actual camera sheet coordinates',-1e5,1e5) for x in box]
        if not lower[0]<upper[0] or not lower[1]<upper[1]:
            raise Invalid('The physical camera geometry needs a positive raster extent.')
        orientation=choice(config.get('row_orientation'),'Physical camera y row order',('ascending y','descending y'))
        raw=arrays['camera_adc']
        heights,widths=raw.shape[1:]
        x=np.linspace(lower[0],upper[0],widths)
        y=np.linspace(lower[1],upper[1],heights)
        if orientation=='descending y':
            y=y[::-1]
        places=arrays['field_marks_mm']
        if len(places)!=len(raw):
            raise Invalid('The independent camera frames must identify one surveyed physical zero mark per frame.')
        return cls((x,y),arrays['calibration_site_mm'],raw,arrays['camera_support'],arrays['frame_witness_s'],
                   places,arrays['field_marks_sigma_mm'])

    def frame(self,index):
        i=integer(index,'Native independent survey frame',0,len(self.raw)-1)
        physical=self.raw[i]
        good=self.mask[i]&(physical<np.iinfo(physical.dtype).max)
        return physical,good

    def extent(self):
        return {'x_mm':self.axes[0].tolist(),'y_mm':self.axes[1].tolist(),
                'width':len(self.axes[0]),'height':len(self.axes[1])}


def _aperture(recorder,raw,mask,center,radius):
    xx,yy=np.meshgrid(*recorder.axes)
    breadth=np.hypot(xx-center[0],yy-center[1])
    gate=mask&(breadth<=radius)
    outer=gate&(breadth>=radius*.62)
    if gate.sum()<12 or outer.sum()<6:
        return None
    neutral=float(np.median(raw[outer]))
    sigma=max(1.,1.4826*float(np.median(abs(raw[outer]-neutral))))
    line=np.maximum(raw.astype(float)-neutral,0.)
    return xx,yy,breadth,gate,neutral,sigma,line


def _dominant_mask(core,heat,target,allow_adjacent=False):
    pieces,n=label(core)
    if not n:
        return None,0
    weight=np.bincount(pieces.ravel(),weights=heat.ravel()*core.ravel(),minlength=n+1)
    index=int(np.argmax(weight[1:])+1)
    choices=weight>=weight[index]*.60
    if choices[1:].sum()>1 and not allow_adjacent:
        return None,int(choices[1:].sum())
    take=(pieces==index)
    return take,n


def read_monochrome_mark(recorder,index,radius,snr):
    image,visible=recorder.frame(index)
    at=recorder.marks_expected[index]
    fixed=_aperture(recorder,image,visible,at,radius)
    basic={'frame_index':index,'camera_original_clock_s':float(recorder.clock[index]),
           'measured_nominal_mark_mm':recorder.declared_mm[index].tolist(),'separately_surveyed_center_mm':at.tolist()}
    if fixed is None:
        return basic|{'qualification':'insufficient supported physical aperture'}
    xx,yy,dist,gate,neutral,noise,net=fixed
    core=gate&(net>noise*snr)
    main,candidates=_dominant_mask(core,net,at)
    if main is None or main.sum()<3:
        return basic|{'qualification':'ambiguous or no independently observed camera mark',
                      'actual_bright_mixture_candidates':candidates,'direct_dark_baseline_adc':neutral}
    weights=net[main]
    loc=np.column_stack((xx[main],yy[main]))
    centroid=np.average(loc,weights=weights,axis=0)
    center=loc-centroid
    variance=(center.T*weights)@center/weights.sum()
    error=np.sqrt(np.maximum(np.diag(variance),1e-12)/main.sum())
    outside=np.max(abs(centroid-at)/np.hypot(error,recorder.std_xy[index]))
    major=np.sqrt(np.maximum(np.linalg.eigvalsh(variance),0))
    return basic|{'qualification':'supported mark' if outside<=5 else 'camera disagrees with independent field geometry',
                  'camera_measured_mm':centroid.tolist(),'difference_to_field_mark_mm':(centroid-at).tolist(),
                  'estimated_centroid_precision_mm':error.tolist(),'measured_physical_axis_spread_mm':major.tolist(),
                  'peak_to_dark_noise_ratio':float(net[main].max()/noise),
                  'measured_camera_aperture_supported_cells':int(gate.sum()),
                  'used_camera_core_cells':int(main.sum()),'direct_dark_baseline_adc':neutral}


def inspect_camera(native,index=0,aperture_mm=1.4,minimum_snr=5.0):
    rim=real(aperture_mm,'Independent camera aperture in mm',.05,26.)
    quality=real(minimum_snr,'Minimum camera signal to independent background',2.,45.)
    raw=OpticalAxis.open(native)
    index=integer(index,'Native surveyed camera frame',0,len(raw.raw)-1)
    photo,mask=raw.frame(index)
    frame=raw.extent()|{'image':photo.tolist(),'support':mask.tolist(),'unit':'native camera ADC counts'}
    measured=[read_monochrome_mark(raw,j,rim,quality) for j in range(len(raw.raw))]
    available=[one for one in measured if 'camera_measured_mm' in one]
    agreement=[one for one in available if one['qualification']=='supported mark']
    summary={'camera_qualified_survey_mark_count':len(agreement),'camera_usable_mark_count':len(available),
             'native_camera_physical_frames':len(measured),'physical_aperture_mm':rim,
             'clocked_first_exposure_s':float(raw.clock[0]),'clocked_last_exposure_s':float(raw.clock[-1]),
             'actual_camera_frame':frame,'selected_camera_geometry':measured[index],'each_physical_frame':measured,
             'independent_of_receiver_adc':True,'recorded_survey_basis':native.datum}
    if available:
        diff=np.asarray([one['difference_to_field_mark_mm'] for one in available])
        summary['camera_vs_held_field_standard_RMS_mm']=float(np.sqrt(np.mean(diff*diff)))
    return summary


def _fit_similarity(sites,observed,weights):
    avg=np.average(sites,axis=0,weights=weights)
    out=np.average(observed,axis=0,weights=weights)
    offset=sites-avg
    next_=observed-out
    M=offset.T@(weights[:,None]*next_)
    left,amplitude,right=np.linalg.svd(M)
    sign=np.ones(2)
    sign[-1]=np.linalg.det(left@right)
    R=(left*sign)@right
    scale=np.dot(amplitude,sign)/np.sum(weights*np.sum(offset**2,axis=-1))
    return scale*R,out-avg@(scale*R)


def independent_camera_affine(native):
    info=inspect_camera(native)
    actual=[row for row in info['each_physical_frame'] if 'camera_measured_mm' in row]
    if len(actual)<7:
        raise Invalid('Camera registration needs at least seven independently observed actual survey objects.')
    surveyed=np.asarray([row['separately_surveyed_center_mm'] for row in actual])
    determined=np.asarray([row['camera_measured_mm'] for row in actual])
    uncertainty=np.asarray([row['estimated_centroid_precision_mm'] for row in actual])
    ids=np.asarray([row['frame_index'] for row in actual])
    held=ids%4==1
    if held.sum()<2:
        raise Invalid('The independent camera needs two actually withheld point frames.')
    train=~held
    normal=1./np.maximum(np.mean(np.square(uncertainty),axis=-1),1e-5)
    rotation,shift=_fit_similarity(surveyed[train],determined[train],normal[train])
    pred=surveyed@rotation+shift
    error=np.linalg.norm(pred-determined,axis=-1)
    return {'transform':rotation.tolist(),'translation_mm':shift.tolist(),'native_camera_frame_count':len(actual),
            'held_frame_ids':ids[held].tolist(),'training_frame_ids':ids[train].tolist(),
            'held_native_marker_residual_RMS_mm':float(np.sqrt(np.mean(error[held]**2))),
            'max_independent_error_mm':float(error[held].max()),
            'raw_records':actual,'camera_geometric_agreement':bool(error[held].max()<.20)}
